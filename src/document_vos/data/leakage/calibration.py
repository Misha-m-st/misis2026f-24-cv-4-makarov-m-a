"""Reproducible threshold fitting with transformed positives and reviewed hard negatives."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from document_vos.data import load_manifest
from document_vos.data.leakage.audit import default_protocol
from document_vos.data.leakage.features import SSCD, document_view, phash, sequence_content
from document_vos.io import PipelineError, digest, new_directory, read_json, sha256, write_json


def transformed_copies(image):
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=55)
    stream.seek(0)
    with Image.open(stream) as im:
        jpeg = im.convert("RGB")
    w, h = image.size
    return [
        jpeg,
        image.resize((max(8, w // 2), max(8, h // 2)), Image.Resampling.BILINEAR),
        image.crop((w // 10, h // 10, w - w // 10, h - h // 10)),
        ImageEnhance.Brightness(image).enhance(0.7),
    ]


def calibrate(manifest: Path, labels_path: Path, weights: Path, output: Path, *, device="cpu"):
    labels = read_json(labels_path)
    if labels.get("schema") != "document-vos/leakage-calibration-v1":
        raise PipelineError("Неверная схема ручной калибровки")
    sequences = {s.key: s for s in load_manifest(manifest)}
    records, owned, content = [], {}, {}
    encoder = SSCD(weights, sha256(weights), device)
    for pair in labels["pairs"]:
        partition = pair["partition"]
        if (
            partition not in {"calibration", "verification"}
            or pair.get("label") != "different_instance"
            or not pair.get("reviewer")
            or not pair.get("reason")
        ):
            raise PipelineError(
                "Нужны ручные трудные отрицательные пары с partition/reviewer/reason"
            )
        views = []
        for side in ("left", "right"):
            seq = sequences[pair[side]]
            for token in (seq.key, "document:" + seq.document, "group:" + seq.group):
                if token in owned and owned[token] != partition:
                    raise PipelineError("Источники калибровки и проверки пересекаются")
                owned[token] = partition
            content[seq.key] = sequence_content(seq)[1]
            frame = seq.frames[pair.get(side + "_frame", 0)]
            with Image.open(frame.path) as im:
                rgb = im.convert("RGB")
            doc, _ = document_view(rgb, frame)
            views.append({"full": rgb, **({"document": doc} if doc is not None else {})})
        if sequences[pair["left"]].template != sequences[pair["right"]].template:
            raise PipelineError("Трудная отрицательная пара должна иметь общий template")
        for view in sorted(views[0].keys() & views[1].keys()):
            a, b = views[0][view], views[1][view]
            vectors = encoder.encode([a, b])
            records.append(
                {
                    "partition": partition,
                    "positive": False,
                    "view": view,
                    "phash": (int(phash(a), 16) ^ int(phash(b), 16)).bit_count(),
                    "cosine": float(vectors[0] @ vectors[1]),
                }
            )
            for image in (a, b):
                copies = transformed_copies(image)
                vectors = encoder.encode([image] + copies)
                for i, copy in enumerate(copies, 1):
                    records.append(
                        {
                            "partition": partition,
                            "positive": True,
                            "view": view,
                            "phash": (int(phash(image), 16) ^ int(phash(copy), 16)).bit_count(),
                            "cosine": float(vectors[0] @ vectors[i]),
                        }
                    )
    if any(
        sum(p["partition"] == name for p in labels["pairs"]) < 2
        for name in ("calibration", "verification")
    ):
        raise PipelineError("Нужны минимум две ручные пары в каждой независимой части")

    def metrics(rows, distance, cosine):
        positives = [r for r in rows if r["positive"]]
        negatives = [r for r in rows if not r["positive"]]

        def hit(r):
            return r["phash"] <= distance or r["cosine"] >= cosine

        return {
            "positive_recall": sum(map(hit, positives)) / len(positives),
            "hard_negative_candidate_rate": sum(map(hit, negatives)) / len(negatives),
            "positives": len(positives),
            "hard_negatives": len(negatives),
        }

    training = [r for r in records if r["partition"] == "calibration"]
    choices = []
    for distance in range(0, 13):
        for cosine in np.linspace(0.5, 0.99, 50):
            m = metrics(training, distance, float(cosine))
            if m["positive_recall"] >= 0.95:
                choices.append((m["hard_negative_candidate_rate"], distance, -float(cosine)))
    if not choices:
        raise PipelineError("Калибровка не достигла recall >= .95")
    _, distance, inverse = min(choices)
    cosine = -inverse
    verification = metrics(
        [r for r in records if r["partition"] == "verification"], distance, cosine
    )
    protocol = default_protocol(sha256(weights))
    protocol.update(phash_distance=distance, sscd_cosine=cosine)
    protocol["calibration"] = {
        "status": "CALIBRATED" if verification["positive_recall"] >= 0.9 else "FAILED_VERIFICATION",
        "algorithm": "grid-v1; calibration recall>=.95; minimize negative candidate rate, Hamming radius",
        "labels_sha256": sha256(labels_path),
        "content_identities": content,
        "measurements_sha256": digest(records),
        "calibration": metrics(training, distance, cosine),
        "verification": verification,
        "limitations": "Small corpus-specific sample; negatives may trigger manual review; not an accuracy guarantee",
    }
    output = new_directory(output)
    write_json(output / "protocol.json", protocol)
    write_json(output / "measurements.json", records)
    write_json(output / "labels.json", labels)
    return {
        "status": protocol["calibration"]["status"],
        "output": str(output),
        "phash_distance": distance,
        "sscd_cosine": cosine,
        "verification": verification,
    }

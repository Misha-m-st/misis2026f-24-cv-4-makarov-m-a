"""Run orchestration and report IO. Algorithms live in features/matching/policy."""

import html
import shutil
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from document_vos.data import load_manifest, validate_data
from document_vos.data.leakage import PROTOCOL_VERSION
from document_vos.data.leakage.features import (
    PREPROCESS,
    SSCD,
    FrameFeature,
    content_identity,
    document_view,
    extract_sequence,
    sample_indices,
    sequence_content,
)
from document_vos.data.leakage.matching import (
    embedding_candidates,
    exact_pairs,
    identity_pairs,
    phash_candidates,
    refine_pair,
)
from document_vos.data.leakage.policy import decide
from document_vos.io import (
    PipelineError,
    digest,
    read_json,
    read_jsonl,
    sha256,
    versions,
    write_json,
    write_jsonl,
)
from document_vos.locking import exclusive_lock
from document_vos.parallel import Progress, ordered_map
from document_vos.runs import Run
from document_vos.runtime import Runtime, configure, require_free_space, resolve_device


def default_protocol(sscd_sha256: str | None = None) -> dict:
    return {
        "version": PROTOCOL_VERSION,
        "preprocess": dict(PREPROCESS),
        "preprocess_sha256": digest(PREPROCESS),
        "sscd_sha256": sscd_sha256,
        "phash_distance": 6,
        "sscd_cosine": 0.90,
        "min_temporal_matches": 3,
        "temporal_tolerance_s": 0.6,
        "calibration": {"status": "UNCALIBRATED"},
    }


def validate_protocol(protocol):
    if (
        protocol.get("version") != PROTOCOL_VERSION
        or protocol.get("preprocess") != PREPROCESS
        or protocol.get("preprocess_sha256") != digest(PREPROCESS)
    ):
        raise PipelineError("Неизвестная версия признаков или предобработки")
    if (
        type(protocol.get("phash_distance")) is not int
        or not 0 <= protocol["phash_distance"] <= 12
        or not 0 < protocol.get("sscd_cosine", 0) <= 1
        or type(protocol.get("min_temporal_matches")) is not int
        or protocol["min_temporal_matches"] < 3
        or not 0 < protocol.get("temporal_tolerance_s", 0) <= 10
    ):
        raise PipelineError("Неверные пороги протокола")


def _extract(task):
    seq, output, expected = task
    rows = extract_sequence(seq)
    hashes = [(r.file_sha256, r.mask_sha256) for r in rows]
    if content_identity(seq, hashes) != expected:
        raise PipelineError(f"{seq.key}: входы изменились во время извлечения признаков")
    write_jsonl(output, (asdict(r) for r in rows))
    return seq.key


def _embedding_inputs(task):
    seq, indices = task
    images, positions = [], []
    for i in indices:
        with Image.open(seq.frames[i].path) as im:
            rgb = im.convert("RGB")
        images.append(rgb.resize((320, 320), Image.Resampling.BILINEAR))
        positions.append((i, "full"))
        view, _ = document_view(rgb, seq.frames[i])
        if view is not None:
            images.append(view.resize((320, 320), Image.Resampling.BILINEAR))
            positions.append((i, "document"))
    return seq.key, positions, images


def _write_embeddings(target, selected, encoder, workers, batch_size):
    target.mkdir()
    for key, positions, images in ordered_map(
        _embedding_inputs, ((seq, list(range(len(seq.frames)))) for seq in selected), workers
    ):
        vectors = np.concatenate(
            [
                encoder.encode(images[start : start + batch_size])
                for start in range(0, len(images), batch_size)
            ]
        )
        arrays = {
            view: np.zeros(
                (len(next(s for s in selected if s.key == key).frames), vectors.shape[1]),
                np.float32,
            )
            for view in ("full", "document")
        }
        for (i, view), vector in zip(positions, vectors):
            arrays[view][i] = vector
        np.savez(target / f"{digest(key)}.npz", **arrays)
        print(f"SSCD {key}", flush=True)


def _split_labels(split_dir, sequences):
    if split_dir is None:
        return {}, None
    meta = read_json(split_dir / "split.json")
    expected = {s.key: digest(s.to_dict()) for s in sequences}
    labels = {}
    for label in ("train", "validation"):
        path = split_dir / f"{label}.jsonl"
        if sha256(path) != meta[f"{label}_sha256"]:
            raise PipelineError("Разбиение изменено")
        for seq in load_manifest(path):
            if seq.key in labels or expected.get(seq.key) != digest(seq.to_dict()):
                raise PipelineError("Аудит и разбиение описывают разные входы")
            labels[seq.key] = label
    if set(labels) != set(expected):
        raise PipelineError("Аудит должен покрывать весь корпус разбиения")
    return labels, sha256(split_dir / "split.json")


def _thumbnail(task):
    key, index, frame, directory = task
    name = digest([key, index])[:24] + ".jpg"
    with Image.open(frame.path) as im:
        rgb = im.convert("RGB")
    full = ImageOps.contain(rgb, (320, 240))
    view, _ = document_view(rgb, frame)
    canvas = Image.new("RGB", (640, 240), "#222222")
    canvas.paste(full, (0, 0))
    if view is not None:
        canvas.paste(ImageOps.contain(view, (320, 240)), (320, 0))
    canvas.save(directory / name, quality=85)
    return name


def _report(target, sequences, pairs, summary, decisions, links=(), *, workers=1):
    target.mkdir()
    write_jsonl(target / "pairs.jsonl", pairs)
    summary["pairs_sha256"] = sha256(target / "pairs.jsonl")
    write_json(target / "audit.json", summary)
    write_json(target / "decisions.json", decisions)
    write_json(
        target / "links.json",
        {"schema": "document-vos/leakage-links-v1", "binding": summary["binding"], "links": links},
    )
    by_key = {s.key: s for s in sequences}
    thumbs = target / "frames"
    thumbs.mkdir()

    selected = sorted(
        {
            (key, index)
            for pair in pairs
            for key, index in zip((pair["left"], pair["right"]), pair["frames"])
        }
    )
    require_free_space(target, len(selected) * 160_000)
    progress = Progress("Миниатюры доказательств", len(selected), workers, True)
    for _ in ordered_map(
        _thumbnail, ((key, i, by_key[key].frames[i], thumbs) for key, i in selected), workers
    ):
        progress.advance()

    def thumbnail(key, index):
        return f"frames/{digest([key, index])[:24]}.jpg"

    pages = []
    for start in range(0, len(pairs), 100):
        name = f"pairs-{start // 100 + 1:04}.html"
        pages.append(name)
        parts = [
            '<!doctype html><meta charset="utf-8"><title>Leakage evidence</title>',
            "<style>img{max-width:49%}article{border-bottom:1px solid #aaa;padding:1em}body{font-family:sans-serif}</style>",
            '<a href="index.html">Сводка</a>',
        ]
        for pair in pairs[start : start + 100]:
            a, b = pair["frames"]
            parts += [
                f'<article id="{pair["id"]}"><h2>{html.escape(pair["left"])} ↔ {html.escape(pair["right"])}</h2>',
                f"<p>{html.escape(pair['type'])}; {html.escape(str(pair['split']))}</p>",
                f'<img loading="lazy" src="{thumbnail(pair["left"], a)}">',
                f'<img loading="lazy" src="{thumbnail(pair["right"], b)}">',
                "<pre>"
                + html.escape(
                    str(
                        {
                            k: pair[k]
                            for k in ("scores", "temporal", "identity_reasons", "exact_evidence")
                        }
                    )
                )
                + "</pre></article>",
            ]
        (target / name).write_text("\n".join(parts), encoding="utf-8")
    display = {key: value for key, value in summary.items() if key != "content_identities"}
    display["content_identity_count"] = len(summary["content_identities"])
    (target / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Аудит утечек</title>'
        "<h1>Аудит утечек</h1><p>В каждой паре показаны полный кадр и область документа.</p><pre>"
        + html.escape(__import__("json").dumps(display, ensure_ascii=False, indent=2))
        + "</pre><ul>"
        + "".join(f'<li><a href="{p}">{p}</a></li>' for p in pages)
        + "</ul>",
        encoding="utf-8",
    )


def audit_leakage(
    manifest: Path,
    output: Path | None = None,
    *,
    split_dir: Path | None = None,
    runtime: Runtime | None = None,
    resume: Path | None = None,
    protocol_path: Path | None = None,
    sscd_weights: Path | None = None,
    decisions_path: Path | None = None,
    batch_size: int = 32,
    result_root: Path = Path("results"),
    reuse_features: Path | None = None,
) -> dict:
    runtime = runtime or Runtime(device="cpu")
    configure(runtime)
    if type(batch_size) is not int or batch_size < 1:
        raise PipelineError("batch_size должен быть положительным целым")
    manifest_hash = sha256(manifest)
    sequences = sorted(load_manifest(manifest), key=lambda s: s.key)
    validate_data(sequences, allow_shared_paths=True)
    protocol = (
        read_json(protocol_path)
        if protocol_path
        else default_protocol(sha256(sscd_weights) if sscd_weights else None)
    )
    validate_protocol(protocol)
    if protocol["sscd_sha256"] and sscd_weights is None:
        raise PipelineError("Протокол требует локальные --sscd-weights")
    if sscd_weights and sha256(sscd_weights) != protocol["sscd_sha256"]:
        raise PipelineError("SSCD: контрольная сумма весов не совпадает с протоколом")
    actual_device = resolve_device(runtime.device) if sscd_weights else "cpu"
    labels, split_hash = _split_labels(split_dir, sequences)
    progress = Progress("SHA-256 входов аудита (видео)", len(sequences), runtime.workers, True)
    identities = {}
    for key, value in ordered_map(sequence_content, sequences, runtime.workers):
        identities[key] = value
        progress.advance()
    if sha256(manifest) != manifest_hash:
        raise PipelineError("Манифест изменился во время аудита")
    binding = digest({"content": identities, "protocol": protocol})
    supplied_decisions = read_json(decisions_path) if decisions_path else None
    if supplied_decisions is not None and supplied_decisions.get("binding") != binding:
        raise PipelineError("Решения аудита устарели: другое содержимое входов или протокол")
    inputs = {
        "manifest_sha256": manifest_hash,
        "binding": binding,
        "split_sha256": split_hash,
        "decisions_sha256": sha256(decisions_path) if decisions_path else None,
    }
    feature_source = None
    if reuse_features:
        from document_vos.data.leakage.cache import load_feature_source

        feature_source = load_feature_source(reuse_features, protocol, identities)
        inputs["feature_source"] = feature_source.receipt
    # Resource counts are intentionally not scientific inputs; changing workers on resume is safe.
    feature_versions = {
        key: value
        for key, value in versions().items()
        if key in {"python", "numpy", "Pillow", "scipy", "torch", "opencv-python-headless"}
    }
    cfg = {
        "protocol": protocol,
        "batch_size": batch_size,
        "device": actual_device,
        "feature_versions": feature_versions,
    }
    destination = resume or output
    lock = (
        destination.parent / f".{destination.name}.lock"
        if destination
        else result_root / ".audit.lock"
    )
    with exclusive_lock(lock):
        run = Run(result_root, "audit-leakage", cfg, inputs, output=output, resume=resume)
        feature_paths = {}
        for start in range(0, len(sequences), 128):
            selected = sequences[start : start + 128]

            def extract(target, selected=selected):
                require_free_space(target, sum(len(s.frames) for s in selected) * 1024)
                target.mkdir()
                if feature_source:
                    for seq in selected:
                        shutil.copyfile(
                            feature_source.exact[digest(seq.key)],
                            target / f"{digest(seq.key)}.jsonl",
                        )
                    return
                for key in ordered_map(
                    _extract,
                    ((s, target / f"{digest(s.key)}.jsonl", identities[s.key]) for s in selected),
                    runtime.workers,
                ):
                    print(f"Признаки {key}", flush=True)

            directory = run.stage(f"features-{start // 128:03}", extract, live=True)
            feature_paths.update({s.key: directory / f"{digest(s.key)}.jsonl" for s in selected})
        features = [
            [FrameFeature(**row) for row in read_jsonl(feature_paths[s.key])] for s in sequences
        ]
        embeddings = None
        if sscd_weights:
            device = resolve_device(runtime.device)
            encoder = (
                SSCD(sscd_weights, protocol["sscd_sha256"], device) if not feature_source else None
            )
            embedding_paths = {}
            for start in range(0, len(sequences), 64):
                selected = sequences[start : start + 64]
                require_free_space(run.output, sum(len(s.frames) for s in selected) * 512 * 8)

                def embed(target, selected=selected):
                    if feature_source:
                        target.mkdir()
                        for seq in selected:
                            shutil.copyfile(
                                feature_source.embeddings[digest(seq.key)],
                                target / f"{digest(seq.key)}.npz",
                            )
                    else:
                        _write_embeddings(target, selected, encoder, runtime.workers, batch_size)

                directory = run.stage(
                    f"sscd-{start // 64:03}",
                    embed,
                    live=True,
                )
                embedding_paths.update(
                    {s.key: directory / f"{digest(s.key)}.npz" for s in selected}
                )
            del encoder
            embeddings = []
            for seq in sequences:
                with np.load(embedding_paths[seq.key]) as data:
                    embeddings.append({view: data[view] for view in ("full", "document")})

        def match(target):
            target.mkdir()
            exact, known = exact_pairs(features), identity_pairs(sequences)
            candidates = phash_candidates(sequences, features, protocol["phash_distance"])
            candidates.update(exact)
            candidates.update(known)
            if embeddings is not None:
                for view in ("full", "document"):
                    vectors, owners = [], []
                    for i, seq in enumerate(sequences):
                        for j in sample_indices(seq):
                            vector = embeddings[i][view][j]
                            if np.linalg.norm(vector) > 0:
                                vectors.append(vector)
                                owners.append(i)
                    candidates.update(
                        embedding_candidates(
                            np.asarray(vectors),
                            owners,
                            protocol["sscd_cosine"],
                            device=resolve_device(runtime.device),
                        )
                    )
            pairs = []
            bar = Progress("Уточнение пар", len(candidates), runtime.workers, True)
            for a, b in sorted(candidates):
                evidence = refine_pair(
                    sequences[a],
                    sequences[b],
                    features[a],
                    features[b],
                    protocol,
                    embeddings=(embeddings[a], embeddings[b]) if embeddings else None,
                )
                left, right = sequences[a].key, sequences[b].key
                exact_evidence = [
                    {
                        "method": method,
                        "frames": indices,
                        "sha256": getattr(features[a][indices[0]], method),
                        "frame_ids": [
                            sequences[a].frames[indices[0]].id,
                            sequences[b].frames[indices[1]].id,
                        ],
                    }
                    for method, indices in exact.get((a, b), {}).items()
                ]
                if exact_evidence:
                    evidence["frames"] = exact_evidence[0]["frames"]
                automatic = (a, b) in known or (a, b) in exact
                if (a, b) in known and not evidence["exact"] and not evidence["temporal"]:
                    evidence["type"] = "identity"
                pairs.append(
                    {
                        "id": digest([binding, left, right])[:32],
                        "left": left,
                        "right": right,
                        **evidence,
                        "automatic_link": automatic,
                        "exact_evidence": exact_evidence,
                        "identity_reasons": known.get((a, b), []),
                        "documents": [sequences[a].document, sequences[b].document],
                        "templates": [sequences[a].template, sequences[b].template],
                        "same_template": sequences[a].template == sequences[b].template,
                        "split": [labels.get(left), labels.get(right)],
                    }
                )
                bar.advance()
            write_jsonl(target / "pairs.jsonl", pairs)

        matched = run.stage("matching", match, live=True)
        pairs = read_jsonl(matched / "pairs.jsonl")
        decisions = (
            supplied_decisions
            if supplied_decisions is not None
            else {
                "schema": "document-vos/leakage-decisions-v1",
                "binding": binding,
                "decisions": [
                    {
                        "pair_id": p["id"],
                        "status": "confirmed" if p["automatic_link"] else "unresolved",
                        "relation": ("identity" if p["identity_reasons"] else "exact_frame")
                        if p["automatic_link"]
                        else None,
                        "reason": "Явное происхождение/идентификатор или точная копия"
                        if p["automatic_link"]
                        else "Требуется разбор визуального кандидата",
                    }
                    for p in pairs
                ],
            }
        )

        def check_admission(target):
            target.mkdir()
            if decisions_path and sha256(decisions_path) != inputs["decisions_sha256"]:
                raise PipelineError("Решения изменились во время аудита")
            checked = decide(pairs, decisions, binding)
            if sha256(manifest) != manifest_hash:
                raise PipelineError("Манифест изменился во время аудита")
            if _split_labels(split_dir, sequences) != (labels, split_hash):
                raise PipelineError("Разбиение изменилось во время аудита")
            if dict(ordered_map(sequence_content, sequences, runtime.workers)) != identities:
                raise PipelineError("Корпус изменился во время аудита")
            write_json(target / "decisions.json", decisions)
            write_json(
                target / "links.json",
                {
                    "schema": "document-vos/leakage-links-v1",
                    "binding": binding,
                    "links": checked.links,
                },
            )

        gate = run.stage("admission", check_admission)
        admission = decide(pairs, read_json(gate / "decisions.json"), binding)
        total = sum(len(s.frames) for s in sequences)
        valid_docs = sum(r.document is not None for rows in features for r in rows)
        qualified = bool(
            embeddings is not None and protocol["calibration"].get("status") == "CALIBRATED"
        )
        linked = set(admission.links)
        cross_confirmed = [
            p["id"]
            for p in pairs
            if (p["left"], p["right"]) in linked and labels and p["split"][0] != p["split"][1]
        ]
        summary = {
            "schema": PROTOCOL_VERSION,
            "binding": binding,
            "protocol": protocol,
            "protocol_sha256": digest(protocol),
            "execution_versions": feature_versions,
            "feature_versions": feature_source.receipt["feature_versions"]
            if feature_source
            else feature_versions,
            "feature_source": feature_source.receipt if feature_source else None,
            "content_identities": identities,
            "manifest_sha256": manifest_hash,
            "split_sha256": split_hash,
            "protocol_qualified": qualified,
            "admission": "BLOCKED"
            if admission.unresolved or not qualified
            else "AUDITED_PROTOCOL_PASS",
            "evaluation_status": "LEAKAGE_AFFECTED"
            if cross_confirmed
            else ("NO_CONFIRMED_CROSS_SPLIT_LINKS" if labels else "NOT_CHECKED"),
            "cross_split_confirmed": cross_confirmed,
            "unresolved": len(admission.unresolved),
            "pairs": len(pairs),
            "pair_types": dict(Counter(p["type"] for p in pairs)),
            "coverage": {
                "videos": len(sequences),
                "frames": total,
                "file_sha256": total,
                "rgb_sha256": total,
                "full_phash": total,
                "document_phash": valid_docs,
                "document_problems": dict(
                    Counter(
                        r.document_problem for rows in features for r in rows if r.document_problem
                    )
                ),
                "full_sscd": total if embeddings else 0,
                "document_sscd": valid_docs if embeddings else 0,
                "retrieval_frames": sum(len(sample_indices(s)) for s in sequences),
                "refinement": "all available frames of candidate video pairs",
                "repeated_pixels_within_video": sum(
                    len(rows) - len({r.pixel_sha256 for r in rows}) for rows in features
                ),
            },
            "limitations": [
                "Pass applies only to this protocol, not absolute independence.",
                "Template similarity alone never confirms a document instance.",
                "Candidate retrieval samples 1s timestamps or up to 64 uniform frames.",
                "Temporal alignment uses frame indices when timestamps are unknown.",
                "SSCD pretrained corpus independence is unknown.",
                "Clipped/small/unannotated document views are excluded and counted.",
            ],
        }
        embeddings, features = None, []
        report = run.stage(
            "report",
            lambda target: _report(
                target,
                sequences,
                pairs,
                summary,
                decisions,
                admission.links,
                workers=runtime.workers,
            ),
            live=True,
        )
        result = run.finish(status="BLOCKED" if summary["admission"] == "BLOCKED" else "COMPLETE")
        return {
            **result,
            "audit": str(report),
            "admission": summary["admission"],
            "pairs": len(pairs),
            "unresolved": len(admission.unresolved),
        }

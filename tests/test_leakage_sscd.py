"""Opt-in real SSCD/temporal integration; no download and no training.

DOCUMENT_VOS_SSCD=/path/model.pt DOCUMENT_VOS_CORPUS=/path/manifest.jsonl
DOCUMENT_VOS_AUDIT_DEVICE=cuda pytest -q tests/test_leakage_sscd.py
"""

import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from document_vos.data import load_manifest
from document_vos.data.leakage.audit import default_protocol
from document_vos.data.leakage.features import SSCD, document_view, extract_sequence
from document_vos.data.leakage.matching import embedding_candidates, refine_pair
from document_vos.io import sha256


@pytest.mark.sscd
@pytest.mark.skipif(
    not (os.environ.get("DOCUMENT_VOS_SSCD") and os.environ.get("DOCUMENT_VOS_CORPUS")),
    reason="explicit local SSCD weights and corpus required",
)
def test_real_sscd_reencoded_cropped_subclip_and_speed(tmp_path):
    weights = Path(os.environ["DOCUMENT_VOS_SSCD"])
    corpus = load_manifest(Path(os.environ["DOCUMENT_VOS_CORPUS"]))
    original = deepcopy(next(s for s in corpus if s.key == "midv2020/fin_id/42"))
    original.frames = [
        original.frames[i] for i in np.linspace(0, len(original.frames) - 1, 12, dtype=int)
    ]
    for i, frame in enumerate(original.frames):
        frame.time_s = float(i)
    original.time_source = "integration synthetic clock"
    derivative = deepcopy(original)
    derivative.video += "-integration-copy"
    derivative.frames = derivative.frames[3:9]
    for i, frame in enumerate(derivative.frames):
        with Image.open(frame.path) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        x, y = int(w * 0.04), int(h * 0.04)
        crop = rgb.crop((x, y, w - x, h - y))
        scale = 640 / max(crop.size)
        size = tuple(round(n * scale) for n in crop.size)
        path = tmp_path / f"{i}.jpg"
        crop.resize(size, Image.Resampling.BILINEAR).save(path, quality=70)
        frame.path = str(path)
        frame.polygon = [
            [(px - x) * size[0] / crop.width, (py - y) * size[1] / crop.height]
            for px, py in frame.polygon
        ]
        frame.time_s = i / 2
    encoder = SSCD(weights, sha256(weights), os.environ.get("DOCUMENT_VOS_AUDIT_DEVICE", "cpu"))
    all_vectors = []
    for seq in (original, derivative):
        full, docs = [], []
        for frame in seq.frames:
            with Image.open(frame.path) as im:
                rgb = im.convert("RGB")
            view, problem = document_view(rgb, frame)
            assert problem is None
            full.append(rgb)
            docs.append(view)
        all_vectors.append({"full": encoder.encode(full), "document": encoder.encode(docs)})
    vectors = np.concatenate([e["full"] for e in all_vectors])
    owners = [0] * len(original.frames) + [1] * len(derivative.frames)
    protocol = default_protocol(sha256(weights))
    protocol.update(phash_distance=0, sscd_cosine=0.82)
    assert (0, 1) in embedding_candidates(vectors, owners, 0.82, device=encoder.device)
    evidence = refine_pair(
        original,
        derivative,
        extract_sequence(original),
        extract_sequence(derivative),
        protocol,
        embeddings=all_vectors,
    )
    assert not evidence["exact"]
    assert evidence["temporal"] is not None
    assert evidence["type"] == "shared_interval"
    assert evidence["temporal"]["matches"] >= 3
    assert evidence["temporal"]["speed"] == pytest.approx(0.5, abs=0.15)

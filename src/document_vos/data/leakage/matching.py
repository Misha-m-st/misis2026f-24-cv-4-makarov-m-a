"""Candidate retrieval and temporal evidence, independent of files and model loading."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from document_vos.data import Sequence
from document_vos.data.leakage.features import FrameFeature, sample_indices


def identity_pairs(sequences: list[Sequence]) -> dict[tuple[int, int], list[str]]:
    owners = defaultdict(set)
    for i, seq in enumerate(sequences):
        for field in ("document", "group"):
            owners[(field, getattr(seq, field))].add(i)
        owners[("source_video/parent_video", seq.key)].add(i)
        for field in ("source_video", "parent_video", "document_instance"):
            if seq.provenance.get(field):
                token = "document" if field == "document_instance" else "source_video/parent_video"
                owners[(token, str(seq.provenance[field]))].add(i)
    result = defaultdict(list)
    for (field, value), ids in sorted(owners.items()):
        for pair in combinations(sorted(ids), 2):
            result[pair].append(f"{field}={value}")
    return dict(result)


def exact_pairs(features: list[list[FrameFeature]]) -> dict[tuple[int, int], dict]:
    result = {}
    for field in ("file_sha256", "pixel_sha256"):
        index = defaultdict(dict)
        for s, rows in enumerate(features):
            for row in rows:
                index[getattr(row, field)].setdefault(s, row.index)
        for owners in index.values():
            for a, b in combinations(sorted(owners), 2):
                entry = result.setdefault((a, b), {})
                entry.setdefault(field, [owners[a], owners[b]])
    return result


def phash_candidates(sequences, features, distance: int) -> set[tuple[int, int]]:
    """Exact multi-index Hamming radius search on sampled frames (no top-k truncation)."""
    pairs = set()
    for view in ("full", "document"):
        buckets = defaultdict(list)
        parts = distance + 1
        bounds = np.linspace(0, 64, parts + 1, dtype=int).tolist()
        for seq_index, (seq, rows) in enumerate(zip(sequences, features)):
            seen = set()
            for f in sample_indices(seq):
                value = getattr(rows[f], view)
                if value is None or value in seen:
                    continue
                seen.add(value)
                number = int(value, 16)
                candidates = set()
                tokens = []
                for j, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
                    token = (j, (number >> lo) & ((1 << (hi - lo)) - 1))
                    tokens.append(token)
                    candidates.update(buckets[token])
                for other, other_value in candidates:
                    if other != seq_index and (number ^ other_value).bit_count() <= distance:
                        pairs.add((other, seq_index))
                for token in tokens:
                    buckets[token].append((seq_index, number))
    return pairs


def embedding_candidates(vectors, owners, threshold: float, *, device: str, block: int = 512):
    """Exhaustive blocked cosine search; memory bounded by block × sampled frames."""
    import torch

    result = set()
    if not len(vectors):
        return result
    matrix = torch.from_numpy(np.asarray(vectors, dtype=np.float32)).to(device)
    owners = np.asarray(owners, dtype=np.int64)
    count = int(owners.max()) + 1
    with torch.inference_mode():
        for start in range(0, len(matrix), block):
            score = matrix[start : start + block] @ matrix.T
            left, right = torch.where(score >= threshold)
            a = owners[left.cpu().numpy() + start]
            b = owners[right.cpu().numpy()]
            valid = a < b
            codes = np.unique(a[valid] * count + b[valid])
            result.update((int(c // count), int(c % count)) for c in codes)
    return result


def hamming_matrix(left: list[str | None], right: list[str | None]) -> np.ndarray:
    # Small per-sequence matrices; missing document regions can never match.
    a = np.array([int(v, 16) if v else 0 for v in left], dtype=np.uint64)
    b = np.array([int(v, 16) if v else 0 for v in right], dtype=np.uint64)
    xor = np.ascontiguousarray(a[:, None] ^ b[None, :])
    bits = np.unpackbits(xor.view(np.uint8).reshape(len(a), len(b), 8), axis=2).sum(axis=2)
    bits[np.array([v is None for v in left]), :] = 65
    bits[:, np.array([v is None for v in right])] = 65
    return bits


def temporal_evidence(
    matches: list[tuple[int, int]],
    left: Sequence,
    right: Sequence,
    *,
    min_matches: int = 3,
    tolerance: float = 0.6,
) -> dict | None:
    """Fit positive affine time maps, count distinct inlier frames on both sides.

    Timestamp-free data uses frame indices; speed is then only a frame-rate ratio.
    Deterministic endpoint hypotheses avoid a random RANSAC seed/worker dependence.
    """
    if len(matches) < min_matches:
        return None
    matches = sorted(set(matches))
    real_time = left.frames[0].time_s is not None and right.frames[0].time_s is not None
    x = np.array([left.frames[i].time_s if real_time else i for i, _ in matches], float)
    y = np.array([right.frames[j].time_s if real_time else j for _, j in matches], float)
    eps = tolerance if real_time else max(1.0, tolerance * 2)
    # At most 12 spread anchors; evaluate every available match against every hypothesis.
    anchors = np.linspace(0, len(matches) - 1, min(12, len(matches)), dtype=int)
    best = None
    for a, b in combinations(anchors, 2):
        if x[b] <= x[a] or y[b] <= y[a]:
            continue
        speed = (y[b] - y[a]) / (x[b] - x[a])
        if not 0.1 <= speed <= 10:
            continue
        offset = y[a] - speed * x[a]
        indices = np.flatnonzero(np.abs(y - speed * x - offset) <= eps)
        # Unique coordinates and monotonic chain: repeated/static frames cannot inflate counts.
        chain, last_x, last_y = [], -1.0, -1.0
        for k in indices:
            if x[k] > last_x and y[k] > last_y:
                chain.append(int(k))
                last_x, last_y = x[k], y[k]
        if len(chain) >= min_matches and (best is None or len(chain) > len(best[0])):
            best = (chain, float(speed), float(offset))
    if best is None:
        return None
    chain, speed, offset = best
    selected = [matches[k] for k in chain]
    ai, bi = zip(*selected)
    fraction = min(len(set(ai)) / len(left.frames), len(set(bi)) / len(right.frames))
    return {
        "matches": len(chain),
        "left_frames": [min(ai), max(ai)],
        "right_frames": [min(bi), max(bi)],
        "left_interval": [float(x[chain[0]]), float(x[chain[-1]])],
        "right_interval": [float(y[chain[0]]), float(y[chain[-1]])],
        "unit": "seconds" if real_time else "frame_index",
        "speed": speed,
        "offset": offset,
        "matched_fraction": fraction,
        "kind": "video_copy" if fraction >= 0.8 else "shared_interval",
    }


def refine_pair(left, right, a, b, protocol, *, embeddings=None) -> dict:
    distance = protocol["phash_distance"]
    full = hamming_matrix([r.full for r in a], [r.full for r in b])
    doc = hamming_matrix([r.document for r in a], [r.document for r in b])
    exact = np.array([[x.pixel_sha256 == y.pixel_sha256 for y in b] for x in a])
    full_matches = (full <= distance) | exact
    doc_matches = doc <= distance
    scores = {"full_phash_distance": int(full.min()), "document_phash_distance": int(doc.min())}
    ranking = {"full": full.astype(float) / 64, "document": doc.astype(float) / 64}
    if embeddings is not None:
        for view, target in (("full", full_matches), ("document", doc_matches)):
            va, vb = embeddings[0][view], embeddings[1][view]
            sim = va @ vb.T
            scores[f"{view}_sscd_cosine"] = float(sim.max())
            target |= sim >= protocol["sscd_cosine"]
            ranking[view] = np.minimum(ranking[view], 1 - sim)
    rank = ranking["full"]
    indices = list(zip(*np.where(full_matches)))
    # Reduce ambiguous cartesian matches using mutual best distances, except exact evidence.
    mutual = [
        (int(i), int(j))
        for i, j in indices
        if exact[i, j] or (j == rank[i].argmin() and i == rank[:, j].argmin())
    ]
    temporal = temporal_evidence(
        mutual,
        left,
        right,
        min_matches=protocol["min_temporal_matches"],
        tolerance=protocol["temporal_tolerance_s"],
    )
    if temporal:
        kind = temporal["kind"]
        evidence = [temporal["left_frames"][0], temporal["right_frames"][0]]
    elif doc_matches.any():
        kind = "document_instance_candidate"
        i, j = np.unravel_index(ranking["document"].argmin(), doc.shape)
        evidence = [int(i), int(j)]
    elif exact.any():
        kind = "exact_frame"
        i, j = np.argwhere(exact)[0]
        evidence = [int(i), int(j)]
    else:
        kind = "visual_candidate"
        i, j = np.unravel_index(rank.argmin(), full.shape)
        evidence = [int(i), int(j)]
    return {
        "type": kind,
        "scores": scores,
        "temporal": temporal,
        "frames": evidence,
        "exact": bool(exact.any()),
    }

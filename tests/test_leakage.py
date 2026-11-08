"""Copy/audit admission behaviors on tiny CPU-only data, no downloaded models."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from document_vos.data import Frame, Sequence, load_manifest, save_manifest
from document_vos.data.leakage import POLICY_VERSION
from document_vos.data.leakage.audit import audit_leakage, default_protocol
from document_vos.data.leakage.features import (
    document_view,
    extract_sequence,
    pixel_hash,
    sample_indices,
    sequence_content,
)
from document_vos.data.leakage.matching import exact_pairs, refine_pair, temporal_evidence
from document_vos.data.leakage.policy import assert_boundaries, connected_groups, decide, load_audit
from document_vos.data.split import split_manifest, verify_training_split
from document_vos.io import (
    PipelineError,
    digest,
    read_json,
    read_jsonl,
    sha256,
    write_json,
    write_jsonl,
)
from document_vos.runtime import Runtime


def test_exact_file_and_decoded_pixels(tmp_path, sequences):
    source = sequences[0].frames[0].path
    duplicate = tmp_path / "renamed.png"
    duplicate.write_bytes(Path(source).read_bytes())
    bmp = tmp_path / "another-format.bmp"
    with Image.open(source) as im:
        im.save(bmp)
        assert pixel_hash(im) != pixel_hash(im.resize((24, 16)))
    sequences[1].frames[0].path = str(duplicate)
    sequences[2].frames[0].path = str(bmp)
    result = exact_pairs([extract_sequence(s) for s in sequences])
    assert "file_sha256" in result[0, 1]
    assert "file_sha256" not in result[0, 2]
    assert "pixel_sha256" in result[0, 2]


def test_sampling_endpoints_and_one_second(sequences):
    s = sequences[0]
    s.frames = [Frame(str(i), "unused", time_s=i / 10) for i in range(100)]
    assert sample_indices(s) == [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]
    for f in s.frames:
        f.time_s = None
    selected = sample_indices(s)
    assert len(selected) == 64 and selected[0] == 0 and selected[-1] == 99


def test_same_document_different_background_and_identifiers(tmp_path):
    doc = Image.new("RGB", (80, 60), "white")
    draw = ImageDraw.Draw(doc)
    draw.rectangle((8, 8, 30, 50), fill="red")
    draw.text((34, 10), "123456", fill="black")
    sequences = []
    for i, (color, x, y) in enumerate([("green", 5, 5), ("blue", 25, 20)]):
        image = Image.new("RGB", (150, 100), color)
        image.paste(doc, (x, y))
        path = tmp_path / f"{i}.png"
        image.save(path)
        frame = Frame("0", str(path), polygon=[[x, y], [x + 79, y], [x + 79, y + 59], [x, y + 59]])
        sequences.append(Sequence("midv2020", str(i), str(i), "same-template", str(i), [frame]))
    a, b = map(extract_sequence, sequences)
    result = refine_pair(*sequences, a, b, default_protocol())
    assert result["type"] == "document_instance_candidate" and not result["exact"]
    assert result["scores"]["document_phash_distance"] == 0
    # Without a confirmed decision similar layout cannot merge instances.
    assert len(connected_groups(sequences, POLICY_VERSION)) == 2
    assert_boundaries(sequences[:1], sequences[1:], POLICY_VERSION)


def test_clipped_and_mask_document_coverage(tmp_path):
    image = Image.new("RGB", (40, 30), "white")
    assert (
        document_view(image, Frame("0", "x", polygon=[[-50, 0], [30, 0], [30, 20], [-50, 20]]))[1]
        == "clipped"
    )
    mask = np.zeros((30, 40), np.uint8)
    mask[5:20, 10:30] = 1
    path = tmp_path / "mask.png"
    Image.fromarray(mask).save(path)
    view, problem = document_view(image, Frame("0", "x", mask=str(path)))
    assert problem is None and view.size == (20, 15)


def test_temporal_crop_speed_and_repeated_frames(sequences):
    a, b = deepcopy(sequences[:2])
    a.frames = [Frame(str(i), "unused", time_s=float(i)) for i in range(20)]
    b.frames = [Frame(str(i), "unused", time_s=float(i) / 2) for i in range(20)]
    evidence = temporal_evidence([(i, i - 4) for i in range(4, 16)], a, b)
    assert evidence["kind"] == "shared_interval"
    assert evidence["speed"] == 0.5 and evidence["offset"] == -2
    assert evidence["left_interval"] == [4.0, 15.0]
    assert temporal_evidence([(0, i) for i in range(10)], a, b) is None


def test_transitive_links_and_legacy_template_policy(sequences):
    a, b, c = sequences[:3]
    a.template = b.template
    with pytest.raises(PipelineError, match="Утечка"):
        assert_boundaries([a], [b])
    assert_boundaries([a], [b], POLICY_VERSION)
    with pytest.raises(PipelineError, match="Утечка"):
        assert_boundaries([a], [c], POLICY_VERSION, [(a.key, "absent"), ("absent", c.key)])


def test_unresolved_and_stale_decisions():
    pairs = [
        {"id": "id", "left": "a", "right": "b", "type": "visual_candidate", "automatic_link": False}
    ]
    decisions = {
        "schema": "document-vos/leakage-decisions-v1",
        "binding": "content",
        "decisions": [{"pair_id": "id", "status": "unresolved", "reason": "inspect"}],
    }
    assert decide(pairs, decisions, "content").unresolved == ("id",)
    with pytest.raises(PipelineError, match="устарели"):
        decide(pairs, decisions, "changed")
    decisions["decisions"][0].update(status="rejected", reason="same template, different portraits")
    assert not decide(pairs, decisions, "content").links
    decisions["decisions"][0].update(status="confirmed", relation="template_similarity")
    with pytest.raises(PipelineError, match="шаблона"):
        decide(pairs, decisions, "content")

    decisions["decisions"][0].update(status="confirmed", relation="exact_frame")
    with pytest.raises(PipelineError, match="RGB"):
        decide(pairs, decisions, "content")


def test_audit_reproducible_workers_resume_and_stale_inputs(tmp_path, manifest):
    a = audit_leakage(
        manifest,
        tmp_path / "a",
        runtime=Runtime(workers=1, device="cpu"),
        result_root=tmp_path / "runs",
    )
    b = audit_leakage(
        manifest,
        tmp_path / "b",
        runtime=Runtime(workers=2, device="cpu"),
        result_root=tmp_path / "runs",
    )
    assert read_json(Path(a["audit"]) / "audit.json") == read_json(Path(b["audit"]) / "audit.json")
    assert a["admission"] == "BLOCKED"  # no model/calibration cannot masquerade as a full pass
    resumed = audit_leakage(
        manifest,
        resume=tmp_path / "a",
        runtime=Runtime(workers=2, device="cpu"),
        result_root=tmp_path / "runs",
    )
    assert resumed["audit"] == a["audit"]
    with pytest.raises(PipelineError, match="калибровку"):
        load_audit(Path(a["audit"]))
    seq = load_manifest(manifest)[0]
    Image.new("RGB", (48, 32), "black").save(seq.frames[0].path)
    with pytest.raises(PipelineError, match="устарел"):
        load_audit(Path(a["audit"]), sequences=load_manifest(manifest), require_resolved=False)
    with pytest.raises(PipelineError, match="изменились"):
        audit_leakage(
            manifest,
            resume=tmp_path / "a",
            runtime=Runtime(workers=1, device="cpu"),
            result_root=tmp_path / "runs",
        )


def admitted_fixture(tmp_path, manifest, pairs=()):
    """Construct a measured-artifact stand-in to test policy IO without neural weights."""
    audit = tmp_path / "admitted"
    audit.mkdir()
    write_jsonl(audit / "pairs.jsonl", pairs)
    identities = dict(sequence_content(s) for s in load_manifest(manifest))
    protocol = default_protocol("0" * 64)
    protocol["calibration"] = {"status": "CALIBRATED"}
    binding = digest({"content": identities, "protocol": protocol})
    frames = sum(len(s.frames) for s in load_manifest(manifest))
    write_json(
        audit / "audit.json",
        {
            "schema": "document-vos/leakage-v1",
            "binding": binding,
            "protocol": protocol,
            "protocol_sha256": digest(protocol),
            "coverage": {
                "frames": frames,
                "file_sha256": frames,
                "rgb_sha256": frames,
                "full_phash": frames,
                "full_sscd": frames,
                "document_phash": frames,
                "document_sscd": frames,
            },
            "protocol_qualified": True,
            "content_identities": identities,
            "pairs_sha256": sha256(audit / "pairs.jsonl"),
        },
    )
    write_json(
        audit / "decisions.json",
        {
            "schema": "document-vos/leakage-decisions-v1",
            "binding": binding,
            "decisions": [
                {
                    "pair_id": p["id"],
                    "status": "confirmed",
                    "relation": "document_instance",
                    "reason": "reviewed",
                }
                for p in pairs
            ],
        },
    )
    return audit


def test_new_split_pins_audit_and_blocks_changed_decisions(tmp_path, manifest):
    audit = admitted_fixture(tmp_path, manifest)
    split = tmp_path / "split"
    meta = split_manifest(manifest, split, policy=POLICY_VERSION, audit=audit)
    assert meta["leakage_audit"]["decisions_sha256"] == sha256(audit / "decisions.json")
    assert verify_training_split(split / "train.jsonl", split)["status"] == "AUDITED_PROTOCOL_PASS"
    (audit / "decisions.json").write_text("{}")
    with pytest.raises(PipelineError, match="изменились"):
        verify_training_split(split / "train.jsonl", split)


def test_audit_link_conflicts_with_old_assignment(tmp_path, manifest):
    old = tmp_path / "old"
    split_manifest(manifest, old, policy="strict-template-v1")
    a, b = load_manifest(old / "train.jsonl")[0], load_manifest(old / "validation.jsonl")[0]
    pairs = [
        {
            "id": "linked",
            "left": a.key,
            "right": b.key,
            "automatic_link": False,
            "type": "document_instance_candidate",
        }
    ]
    audit = admitted_fixture(tmp_path, manifest, pairs)
    with pytest.raises(PipelineError, match="объединила"):
        split_manifest(manifest, tmp_path / "new", previous=old, policy=POLICY_VERSION, audit=audit)


def test_exact_audit_covers_same_split_and_new_ids(tmp_path, sequences):
    sequences[1].frames[0].path = sequences[0].frames[0].path
    path = tmp_path / "same-path.jsonl"
    save_manifest(path, sequences)
    result = audit_leakage(
        path,
        tmp_path / "run",
        runtime=Runtime(workers=1, device="cpu"),
        result_root=tmp_path / "runs",
    )
    pairs = read_jsonl(Path(result["audit"]) / "pairs.jsonl")
    assert len(pairs) == 1 and pairs[0]["automatic_link"]
    assert pairs[0]["exact_evidence"][0]["method"] == "file_sha256"
    assert pairs[0]["exact_evidence"][0]["sha256"] == sha256(Path(sequences[0].frames[0].path))
    assert pairs[0]["frames"] == [0, 0]
    assert read_json(Path(result["audit"]) / "audit.json")["coverage"]["rgb_sha256"] == 24


def test_reencoding_scaling_and_common_video_fragment(tmp_path):
    from PIL import ImageFilter

    originals, copies = [], []
    for i in range(12):
        # Structured low frequencies survive JPEG/resizing, with unique content per frame.
        pixels = np.random.default_rng(i).integers(0, 255, (12, 16, 3), dtype=np.uint8)
        image = (
            Image.fromarray(pixels)
            .resize((128, 96), Image.Resampling.BICUBIC)
            .filter(ImageFilter.GaussianBlur(1))
        )
        path = tmp_path / f"original-{i}.png"
        image.save(path)
        originals.append(Frame(str(i), str(path)))
        if 3 <= i < 9:
            path = tmp_path / f"reencoded-{i}.jpg"
            image.resize((192, 144), Image.Resampling.BILINEAR).save(path, quality=75)
            copies.append(Frame(str(i), str(path)))
    a = Sequence("midv2020", "original", "d0", "t0", "g0", originals)
    b = Sequence("midv2019", "derivative", "d1", "t1", "g1", copies)
    evidence = refine_pair(a, b, extract_sequence(a), extract_sequence(b), default_protocol())
    assert not evidence["exact"]
    assert evidence["type"] == "shared_interval"
    assert evidence["temporal"]["matches"] == 6
    assert evidence["temporal"]["left_frames"] == [3, 8]


def test_sscd_only_crop_matches_contribute_to_temporal_evidence(sequences):
    a, b = sequences[:2]
    rows = list(map(extract_sequence, (a, b)))
    vectors = np.eye(4, dtype=np.float32)
    embeddings = ({"full": vectors, "document": vectors}, {"full": vectors, "document": vectors})
    protocol = default_protocol()
    protocol["phash_distance"] = 0
    result = refine_pair(a, b, *rows, protocol, embeddings=embeddings)
    assert not result["exact"] and result["type"] == "video_copy"
    assert result["scores"]["full_sscd_cosine"] == 1.0


@pytest.fixture
def trained_fixture(tmp_path, manifest):
    from document_vos.data.export import export_training

    split = tmp_path / "split"
    split_manifest(manifest, split, policy="strict-template-v1")
    exported = tmp_path / "export"
    export_training(split / "train.jsonl", split, exported, workers=1)
    run = tmp_path / "training"
    run.mkdir()
    weights = run / "final.pth"
    weights.write_bytes(b"synthetic checkpoint; never loaded")
    plan = {
        "config": {"data": {"vos_datasets": {"base": str(exported)}}},
        "export_sha256": sha256(exported / "export.json"),
        "manifest_sha256": sha256(split / "train.jsonl"),
        "split_sha256": sha256(split / "split.json"),
        "weights_sha256": "baseline",
    }
    write_json(run / "plan.json", plan)
    write_json(
        run / "result.json",
        {
            "status": "COMPLETE",
            "plan_sha256": sha256(run / "plan.json"),
            "saved_weights": {str(weights): sha256(weights)},
        },
    )
    return run, weights, split, exported


def test_weight_provenance_requires_run_and_checks_every_evaluation_scope(trained_fixture):
    from document_vos.provenance import weight_origin

    run, weights, split, _ = trained_fixture
    validation = load_manifest(split / "validation.jsonl")
    with pytest.raises(PipelineError, match="training-run"):
        weight_origin(weights, validation)
    result = weight_origin(weights, validation, training_run=run)
    assert result["leakage_audit"]["status"] == "HISTORICAL_PROTOCOL"
    # Same original split is never a reason to skip disjointness.
    trained = load_manifest(split / "train.jsonl")
    with pytest.raises(PipelineError, match="Утечка"):
        weight_origin(weights, trained, training_run=run)
    independent = deepcopy(trained[:1])
    independent[0].dataset = "custom"
    independent[0].video = "renamed-independent"
    with pytest.raises(PipelineError, match="Утечка"):
        weight_origin(weights, independent, training_run=run)
    weights.write_bytes(b"modified")
    with pytest.raises(PipelineError, match="завершённым"):
        weight_origin(weights, validation, training_run=run)


def test_provenance_rejects_mutated_export_and_incomplete_run(trained_fixture):
    from document_vos.provenance import weight_origin

    run, weights, split, exported = trained_fixture
    validation = load_manifest(split / "validation.jsonl")
    result = read_json(run / "result.json")
    result["status"] = "PLANNED"
    (run / "result.json").unlink()
    write_json(run / "result.json", result)
    with pytest.raises(PipelineError, match="завершённым"):
        weight_origin(weights, validation, training_run=run)
    result["status"] = "COMPLETE"
    (run / "result.json").unlink()
    write_json(run / "result.json", result)
    image = next((exported / "images").rglob("*.jpg"))
    Image.new("RGB", (48, 32), "black").save(image)
    with pytest.raises(
        PipelineError,
        match="SHA|хеш|измен|checksum",
    ):
        weight_origin(weights, validation, training_run=run)


def test_new_split_cannot_default_to_unaudited_policy(tmp_path, manifest):
    with pytest.raises(PipelineError, match="--audit"):
        split_manifest(manifest, tmp_path / "split")


def test_protocol_changes_invalidate_previous_decisions(tmp_path, manifest):
    from document_vos.io import write_json

    a = audit_leakage(
        manifest,
        tmp_path / "first",
        runtime=Runtime(workers=1, device="cpu"),
        result_root=tmp_path / "runs",
    )
    protocol = default_protocol()
    protocol["phash_distance"] = 4
    protocol_path = tmp_path / "protocol.json"
    write_json(protocol_path, protocol)
    b = audit_leakage(
        manifest,
        tmp_path / "second",
        runtime=Runtime(workers=1, device="cpu"),
        protocol_path=protocol_path,
        result_root=tmp_path / "runs",
    )
    assert (
        read_json(Path(a["audit"]) / "audit.json")["binding"]
        != read_json(Path(b["audit"]) / "audit.json")["binding"]
    )
    with pytest.raises(PipelineError, match="устарели"):
        load_audit(Path(b["audit"]), Path(a["audit"]) / "decisions.json", require_resolved=False)


def test_qualified_audit_still_blocks_unresolved_pairs(tmp_path, manifest):
    seqs = load_manifest(manifest)
    pair = {
        "id": "p",
        "left": seqs[0].key,
        "right": seqs[1].key,
        "automatic_link": False,
        "type": "document_instance_candidate",
    }
    audit = admitted_fixture(tmp_path, manifest, [pair])
    decisions = read_json(audit / "decisions.json")
    decisions["decisions"][0]["status"] = "unresolved"
    (audit / "decisions.json").unlink()
    write_json(audit / "decisions.json", decisions)
    with pytest.raises(PipelineError, match="неразобранные"):
        load_audit(audit)


def test_protocol_summary_cannot_reuse_old_binding(tmp_path, manifest):
    audit = admitted_fixture(tmp_path, manifest)
    summary = read_json(audit / "audit.json")
    summary["protocol"]["phash_distance"] = 1
    (audit / "audit.json").unlink()
    write_json(audit / "audit.json", summary)
    with pytest.raises(PipelineError, match="Привязка"):
        load_audit(audit)


def test_evaluation_can_use_union_audit_and_checks_confirmed_links(tmp_path, trained_fixture):
    from document_vos.provenance import weight_origin

    run, weights, split, _ = trained_fixture
    validation = load_manifest(split / "validation.jsonl")
    corpus = tmp_path / "union.jsonl"
    save_manifest(corpus, load_manifest(split / "train.jsonl") + validation)
    audit = admitted_fixture(tmp_path, corpus)
    origin = weight_origin(weights, validation, training_run=run, audit=audit)
    assert origin["leakage_audit"]["status"] == "AUDITED_PROTOCOL_PASS"
    assert origin["training_leakage_audit"]["status"] == "HISTORICAL_PROTOCOL"
    # A discovered document-instance link overrides different identifiers.
    pair = {
        "id": "copy",
        "left": load_manifest(split / "train.jsonl")[0].key,
        "right": validation[0].key,
        "automatic_link": False,
        "type": "document_instance_candidate",
    }
    second = tmp_path / "second"
    second.mkdir()
    audit = admitted_fixture(second, corpus, [pair])
    with pytest.raises(PipelineError, match="Утечка"):
        weight_origin(weights, validation, training_run=run, audit=audit)


def test_review_publishes_separate_immutable_decisions_and_marks_leak(tmp_path, manifest):
    from document_vos.data.leakage.review import review_audit

    seqs = load_manifest(manifest)
    pair = {
        "id": "p",
        "left": seqs[0].key,
        "right": seqs[1].key,
        "automatic_link": False,
        "type": "document_instance_candidate",
        "split": ["train", "validation"],
    }
    audit = admitted_fixture(tmp_path, manifest, [pair])
    original_hash = sha256(audit / "audit.json")
    result = review_audit(
        audit, audit / "decisions.json", tmp_path / "reviewed", result_root=tmp_path / "runs"
    )
    reviewed = Path(result["audit"])
    assert result["evaluation_status"] == "LEAKAGE_AFFECTED"
    assert read_json(reviewed / "audit.json")["cross_split_confirmed"] == ["p"]
    assert sha256(audit / "audit.json") == original_hash
    assert load_audit(reviewed, sequences=seqs)[1].links == ((seqs[0].key, seqs[1].key),)


def test_wrong_model_and_stale_decisions_fail_before_feature_extraction(tmp_path, manifest):
    weights = tmp_path / "wrong.pt"
    weights.write_bytes(b"wrong model")
    protocol = tmp_path / "protocol.json"
    write_json(protocol, default_protocol("0" * 64))
    with pytest.raises(PipelineError, match="контрольная сумма"):
        audit_leakage(
            manifest,
            tmp_path / "bad-model",
            runtime=Runtime(workers=1, device="cpu"),
            sscd_weights=weights,
            protocol_path=protocol,
            result_root=tmp_path / "runs",
        )
    assert not (tmp_path / "bad-model").exists()
    decisions = tmp_path / "decisions.json"
    write_json(decisions, {"binding": "stale"})
    with pytest.raises(PipelineError, match="устарели"):
        audit_leakage(
            manifest,
            tmp_path / "bad-decisions",
            runtime=Runtime(workers=1, device="cpu"),
            decisions_path=decisions,
            result_root=tmp_path / "runs",
        )
    assert not (tmp_path / "bad-decisions").exists()


def test_manifest_changed_during_audit_fails_recorded_admission_stage(
    tmp_path, manifest, monkeypatch
):
    import document_vos.data.leakage.audit as module

    original = module._extract
    mutated = False

    def extracting(task):
        nonlocal mutated
        result = original(task)
        if not mutated:
            with manifest.open("a") as stream:
                stream.write("\n")
            mutated = True
        return result

    monkeypatch.setattr(module, "_extract", extracting)
    with pytest.raises(PipelineError, match="Манифест изменился"):
        audit_leakage(
            manifest,
            tmp_path / "changing",
            runtime=Runtime(workers=1, device="cpu"),
            result_root=tmp_path / "runs",
        )
    state = read_json(tmp_path / "changing/status.json")
    assert state["status"] == "FAILED"
    assert state["stages"]["admission"]["status"] == "FAILED"


def test_declared_source_and_parent_join_original_and_sibling_derivatives(sequences):
    from document_vos.data.leakage.matching import identity_pairs

    a, b, c = sequences[:3]
    b.provenance["source_video"] = a.key
    c.provenance["parent_video"] = a.key
    links = identity_pairs([a, b, c])
    assert set(links) == {(0, 1), (0, 2), (1, 2)}
    assert "source_video/parent_video=" in links[0, 1][0]
    assert (0, 1) in identity_pairs([b, c])  # Original may be outside the selected corpus.
    b.provenance.clear()
    b.provenance["document_instance"] = a.document
    assert (0, 1) in identity_pairs([a, b])


def test_reuse_verified_features_rematches_new_protocol_without_decoding(
    tmp_path, manifest, monkeypatch
):
    import document_vos.data.leakage.audit as module

    original = audit_leakage(
        manifest,
        tmp_path / "source",
        runtime=Runtime(workers=1, device="cpu"),
        result_root=tmp_path / "runs",
    )
    protocol = default_protocol()
    protocol["phash_distance"] = 4
    path = tmp_path / "protocol.json"
    write_json(path, protocol)

    def forbidden(task):
        raise AssertionError("Cached features must not decode images again")

    monkeypatch.setattr(module, "_extract", forbidden)
    cached = audit_leakage(
        manifest,
        tmp_path / "cached",
        runtime=Runtime(workers=2, device="cpu"),
        result_root=tmp_path / "runs",
        protocol_path=path,
        reuse_features=tmp_path / "source",
    )
    summary = read_json(Path(cached["audit"]) / "audit.json")
    assert summary["binding"] != read_json(Path(original["audit"]) / "audit.json")["binding"]
    assert summary["feature_source"]["run"] == str(tmp_path / "source")
    source_files = {p.name: sha256(p) for p in (tmp_path / "source").glob("features-*/*.jsonl")}
    target_files = {p.name: sha256(p) for p in (tmp_path / "cached").glob("features-*/*.jsonl")}
    assert source_files == target_files
    seq = load_manifest(manifest)[0]
    Image.new("RGB", (48, 32), "black").save(seq.frames[0].path)
    with pytest.raises(PipelineError, match="устарел"):
        audit_leakage(
            manifest,
            tmp_path / "stale-cache",
            runtime=Runtime(workers=1, device="cpu"),
            result_root=tmp_path / "runs",
            reuse_features=tmp_path / "source",
        )


def test_tampered_cached_features_are_rejected(tmp_path, manifest):
    audit_leakage(
        manifest,
        tmp_path / "source",
        runtime=Runtime(workers=1, device="cpu"),
        result_root=tmp_path / "runs",
    )
    feature = next((tmp_path / "source").glob("features-*/*.jsonl"))
    with feature.open("a") as stream:
        stream.write("\n")
    with pytest.raises(PipelineError, match="Артефакт"):
        audit_leakage(
            manifest,
            tmp_path / "tampered",
            runtime=Runtime(workers=1, device="cpu"),
            result_root=tmp_path / "runs",
            reuse_features=tmp_path / "source",
        )
    assert not (tmp_path / "tampered").exists()


def test_parallel_evidence_thumbnails_match_serial_images(tmp_path, sequences):
    sequences[1].frames[0].path = sequences[0].frames[0].path
    manifest = tmp_path / "manifest.jsonl"
    save_manifest(manifest, sequences)
    a = audit_leakage(
        manifest,
        tmp_path / "serial",
        runtime=Runtime(workers=1, device="cpu"),
        result_root=tmp_path / "runs",
    )
    b = audit_leakage(
        manifest,
        tmp_path / "parallel",
        runtime=Runtime(workers=2, device="cpu"),
        result_root=tmp_path / "runs",
        reuse_features=tmp_path / "serial",
    )
    original = {p.name: sha256(p) for p in (Path(a["audit"]) / "frames").glob("*.jpg")}
    parallel = {p.name: sha256(p) for p in (Path(b["audit"]) / "frames").glob("*.jpg")}
    assert len(original) == 2 and original == parallel


def test_audit_cli_stdout_is_json_and_progress_goes_to_stderr(tmp_path, manifest):
    import json
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "document_vos",
            "tools",
            "audit-leakage",
            "--manifest",
            str(manifest),
            "--workers",
            "1",
            "--output",
            str(tmp_path / "cli"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    assert summary["admission"] == "BLOCKED"
    assert "[features-000] start" in result.stderr


def test_reused_features_keep_producer_environment_across_runs(tmp_path, manifest):
    from document_vos.data.leakage.cache import load_feature_source

    source = tmp_path / "source"
    audit_leakage(
        manifest, source, runtime=Runtime(workers=1, device="cpu"), result_root=tmp_path / "runs"
    )
    state = read_json(source / "status.json")
    state["signature"]["config"]["feature_versions"] = {"python": "producer-environment"}
    (source / "status.json").unlink()
    write_json(source / "status.json", state)
    copied = audit_leakage(
        manifest,
        tmp_path / "copied",
        runtime=Runtime(workers=1, device="cpu"),
        result_root=tmp_path / "runs",
        reuse_features=source,
    )
    summary = read_json(Path(copied["audit"]) / "audit.json")
    assert summary["feature_versions"] == {"python": "producer-environment"}
    assert summary["execution_versions"]["python"] != "producer-environment"
    identities = dict(sequence_content(s) for s in load_manifest(manifest))
    reused = load_feature_source(tmp_path / "copied", default_protocol(), identities)
    assert reused.receipt["feature_versions"] == {"python": "producer-environment"}
    assert reused.receipt["producer_sha256"] == state["signature"]["source_sha256"]


def test_allow_training_overlap_allows_overlap_without_export(trained_fixture):
    from document_vos.provenance import weight_origin

    run, weights, split, exported = trained_fixture
    trained = load_manifest(split / "train.jsonl")
    (exported / "export.json").unlink()
    origin = weight_origin(weights, trained, training_run=run, allow_training_overlap=True)
    assert origin["export_verified"] is False
    assert origin["leakage_audit"]["status"] == "TRAINING_OVERLAP_ALLOWED"
    with pytest.raises(PipelineError, match="training-run"):
        weight_origin(weights, trained, allow_training_overlap=True)
    with pytest.raises(PipelineError, match="несовместим"):
        weight_origin(weights, trained, training_run=run, allow_training_overlap=True, audit=split)
    weights.write_bytes(b"modified")
    with pytest.raises(PipelineError, match="завершённым"):
        weight_origin(weights, trained, training_run=run, allow_training_overlap=True)



def test_overlap_permission_still_verifies_available_export(trained_fixture):
    from document_vos.provenance import weight_origin

    run, weights, split, exported = trained_fixture
    trained = load_manifest(split / "train.jsonl")
    origin = weight_origin(weights, trained, training_run=run, allow_training_overlap=True)
    assert origin["export_verified"] is True
    assert origin["leakage_audit"]["status"] == "TRAINING_OVERLAP_ALLOWED"
    (exported / "export.json").write_text("{}")
    with pytest.raises(PipelineError, match="изменён"):
        weight_origin(weights, trained, training_run=run, allow_training_overlap=True)


@pytest.mark.parametrize("diagnostic", [False, True])
def test_infer_cli_accepts_overlap_flag(diagnostic):
    from document_vos.cli import parser
    from document_vos.diagnostics import parser as diagnostics_parser

    make_parser = diagnostics_parser if diagnostic else parser
    args = make_parser().parse_args([
        "infer", "--allow-training-overlap",
        "--training-run", "/tmp/v2-run",
    ])
    assert args.allow_training_overlap

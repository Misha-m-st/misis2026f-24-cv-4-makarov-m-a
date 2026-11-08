"""One weight-origin gate for inference, reproduction and model evaluation callers."""

from pathlib import Path

from document_vos.data import Sequence, load_manifest
from document_vos.data.export import validate_export, verify_export_admission
from document_vos.data.leakage import LEGACY_POLICY, POLICY_VERSION
from document_vos.data.leakage.policy import assert_boundaries, load_audit
from document_vos.io import PipelineError, digest, read_json, sha256


def training_origin(
    weights: Path,
    evaluation: list[Sequence],
    training_run: Path,
    *,
    audit: Path | None = None,
    decisions: Path | None = None,
    allow_training_overlap: bool = False,
) -> dict:
    """Verify weights and record explicit evaluation exceptions."""
    if allow_training_overlap and (audit or decisions):
        raise PipelineError("--allow-training-overlap несовместим с --audit/--decisions")
    result, plan = read_json(training_run / "result.json"), read_json(training_run / "plan.json")
    if (
        result.get("status") != "COMPLETE"
        or result.get("plan_sha256") != sha256(training_run / "plan.json")
        or sha256(weights) not in result.get("saved_weights", {}).values()
    ):
        raise PipelineError("Finetuned weights не подтверждены завершённым training-run")
    export = Path(plan["config"]["data"]["vos_datasets"]["base"])
    if allow_training_overlap and not (export / "export.json").exists():
        return {
            "origin": "training_run",
            "training_run": str(training_run.resolve()),
            "plan_sha256": result["plan_sha256"],
            "result_sha256": sha256(training_run / "result.json"),
            "weights_sha256": sha256(weights),
            "initial_weights_sha256": plan["weights_sha256"],
            "split_sha256": plan["split_sha256"],
            "allow_training_overlap": True,
            "export_verified": False,
            "training_independence": "NOT_VERIFIED_OVERLAP_ALLOWED",
            "pretraining_independence": "UNKNOWN",
            "leakage_audit": {"status": "TRAINING_OVERLAP_ALLOWED"},
        }
    if sha256(export / "export.json") != plan["export_sha256"]:
        raise PipelineError("Экспорт training-run изменён")
    exported = read_json(export / "export.json")
    trained, split_dir = Path(exported["train_manifest"]), Path(exported["split_dir"])
    receipt = verify_export_admission(export, plan)
    validate_export(export, workers=1)
    meta = read_json(split_dir / "split.json")
    links = ()
    boundary_policy = meta.get("policy_version", LEGACY_POLICY)
    evaluation_receipt = None
    audit_dir = audit or (
        Path(receipt["audit_dir"]) if receipt["status"] != "HISTORICAL_PROTOCOL" else None
    )
    if decisions and audit is None:
        raise PipelineError("Решения оценки требуют явный --audit")
    trained_sequences = load_manifest(trained)
    if audit_dir is not None:
        decision_file = decisions if audit else Path(receipt["decisions"])
        evaluation_receipt, admission = load_audit(audit_dir, decision_file)
        summary = read_json(audit_dir / "audit.json")
        from document_vos.data.leakage.features import sequence_content

        if any(
            summary["content_identities"].get(seq.key) != sequence_content(seq)[1]
            for seq in trained_sequences + evaluation
        ):
            raise PipelineError(
                "Train или оценочные данные не покрыты аудитом; нужен объединённый аудит"
            )
        links = admission.links
        boundary_policy = POLICY_VERSION
    if not allow_training_overlap:
        assert_boundaries(trained_sequences, evaluation, boundary_policy, links)
    return {
        "origin": "training_run",
        "training_run": str(training_run.resolve()),
        "plan_sha256": result["plan_sha256"],
        "result_sha256": sha256(training_run / "result.json"),
        "initial_weights_sha256": plan["weights_sha256"],
        "split_sha256": plan["split_sha256"],
        "allow_training_overlap": allow_training_overlap,
        "export_verified": True,
        "leakage_audit": (
            {"status": "TRAINING_OVERLAP_ALLOWED"}
            if allow_training_overlap else evaluation_receipt or receipt
        ),
        "training_leakage_audit": receipt,
        "pretraining_independence": "UNKNOWN",
    }


def weight_origin(
    weights: Path,
    evaluation: list[Sequence],
    *,
    training_run: Path | None = None,
    model: str | None = None,
    audit: Path | None = None,
    decisions: Path | None = None,
    allow_training_overlap: bool = False,
) -> dict:
    if training_run:
        return training_origin(
            weights, evaluation, training_run, audit=audit, decisions=decisions,
            allow_training_overlap=allow_training_overlap,
        )
    if allow_training_overlap:
        raise PipelineError("--allow-training-overlap требует --training-run")
    if audit or decisions:
        raise PipelineError("Аудит новой оценки требует локальный --training-run")
    from document_vos.setup import models

    checksum = sha256(weights)
    catalog = models()["models"]
    name = next((key for key, row in catalog.items() if row["sha256"] == checksum), None)
    if name == "baseline":
        return {
            "origin": "catalog_baseline",
            "weights_sha256": checksum,
            "pretraining_independence": "UNKNOWN",
            "leakage_audit": {"status": "HISTORICAL_PROTOCOL"},
        }
    if name == "finetuned":
        entry = catalog[name]
        origin = entry.get("training")
        if not origin:
            raise PipelineError("В каталоге отсутствует закреплённое происхождение finetuned")
        from document_vos.data.recipe import identity, published, source_identity

        recipe = published()
        if digest(recipe) != origin["recipe_sha256"]:
            raise PipelineError("Рецепт опубликованных весов изменился")
        records = {r["key"]: r for r in recipe["sequences"]}
        # The portable catalog admits only pinned validation or official samples.
        for seq in evaluation:
            row = records.get(seq.key)
            sample = seq.provenance.get("validation_sample")
            if (
                row is None
                or row["split"] != "validation"
                or (
                    not sample
                    and (
                        identity(seq) != row["sha256"]
                        or source_identity(seq) != row["source_sha256"]
                    )
                )
            ):
                raise PipelineError(
                    "Оценка вне закреплённой validation требует --training-run исходных весов"
                )
        return {
            "origin": "catalog_finetuned",
            **origin,
            "pretraining_independence": "UNKNOWN",
            "leakage_audit": {"status": "HISTORICAL_PROTOCOL"},
        }
    if model and model not in {"baseline", "finetuned", "cutie"}:
        return {
            "origin": "external_model",
            "model": model,
            "weights_sha256": checksum,
            "pretraining_independence": "UNKNOWN",
        }
    raise PipelineError(
        "Пользовательские веса требуют явный --training-run с завершённым обучением"
    )

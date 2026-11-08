"""Reuse content-verified immutable feature stages when only audit decisions change."""

from dataclasses import dataclass
from pathlib import Path

from document_vos.io import PipelineError, digest, read_json
from document_vos.runs import verify_inventory


@dataclass(frozen=True)
class FeatureSource:
    receipt: dict
    exact: dict[str, Path]
    embeddings: dict[str, Path]


def load_feature_source(root: Path, protocol: dict, identities: dict) -> FeatureSource:
    state = read_json(root / "status.json")
    if state.get("task") != "audit-leakage":
        raise PipelineError("Источник признаков должен быть Run audit-leakage")
    config = state["signature"]["config"]
    source_protocol = config["protocol"]
    if any(
        source_protocol.get(field) != protocol.get(field)
        for field in ("version", "preprocess", "preprocess_sha256", "sscd_sha256")
    ):
        raise PipelineError("Источник признаков: другая версия, предобработка или SSCD")
    if state["signature"]["inputs"]["binding"] != digest(
        {"content": identities, "protocol": source_protocol}
    ):
        raise PipelineError("Источник признаков устарел: изменились кадры, маски или манифест")
    exact, embeddings, stages = {}, {}, {}
    for name, stage in state["stages"].items():
        if not name.startswith(("features-", "sscd-")):
            continue
        if stage["status"] != "COMPLETE":
            raise PipelineError(f"Источник признаков: этап {name} не завершён")
        directory = root / stage["directory"]
        verify_inventory(directory, stage["outputs"])
        stages[name] = stage["outputs"]
        collection, suffix = (
            (exact, ".jsonl") if name.startswith("features-") else (embeddings, ".npz")
        )
        for filename in stage["outputs"]:
            path = directory / filename
            if path.suffix == suffix:
                if path.stem in collection:
                    raise PipelineError("Повтор артефакта признаков")
                collection[path.stem] = path
    expected = {digest(key) for key in identities}
    if set(exact) != expected or (protocol["sscd_sha256"] and set(embeddings) != expected):
        raise PipelineError("Источник признаков не покрывает весь корпус")
    upstream = state["signature"]["inputs"].get("feature_source")
    producer_versions = (
        upstream["feature_versions"] if upstream else config.get("feature_versions", "NOT_RECORDED")
    )
    producer_sha256 = (
        upstream.get("producer_sha256", upstream["source_sha256"])
        if upstream
        else state["signature"]["source_sha256"]
    )
    receipt = {
        "run": str(root.resolve()),
        "source_sha256": state["signature"]["source_sha256"],
        "content_binding": state["signature"]["inputs"]["binding"],
        "stages_sha256": digest(stages),
        "preprocess_sha256": source_protocol["preprocess_sha256"],
        "sscd_sha256": source_protocol["sscd_sha256"],
        "feature_versions": producer_versions,
        "producer_sha256": producer_sha256,
    }
    return FeatureSource(receipt, exact, embeddings)

"""Admission policy: pure decisions and connected components, with IO verification at edges."""

from dataclasses import dataclass
from pathlib import Path

from document_vos.data import Sequence
from document_vos.data.leakage import LEGACY_POLICY, POLICY_VERSION, PROTOCOL_VERSION
from document_vos.data.leakage.features import sequence_content
from document_vos.io import PipelineError, digest, read_json, read_jsonl, sha256
from document_vos.parallel import ordered_map


@dataclass(frozen=True)
class Admission:
    links: tuple[tuple[str, str], ...]
    unresolved: tuple[str, ...]


def decide(pairs: list[dict], decisions: dict, binding: str) -> Admission:
    if (
        decisions.get("schema") != "document-vos/leakage-decisions-v1"
        or decisions.get("binding") != binding
    ):
        raise PipelineError("Решения аудита устарели: другое содержимое входов или протокол")
    rows = decisions.get("decisions", [])
    by_id = {r["pair_id"]: r for r in rows}
    expected = {p["id"] for p in pairs}
    if len(by_id) != len(rows) or set(by_id) != expected:
        raise PipelineError("Решения должны покрывать все пары ровно один раз")
    links, unresolved = [], []
    for pair in pairs:
        row = by_id[pair["id"]]
        status = row.get("status")
        if (
            status not in {"confirmed", "rejected", "unresolved"}
            or not str(row.get("reason", "")).strip()
        ):
            raise PipelineError("Каждое решение требует status и непустую причину")
        if pair["automatic_link"] and status != "confirmed":
            raise PipelineError(
                "Точная копия или явная связь происхождения не может быть отклонена"
            )
        if status == "confirmed":
            relation = row.get("relation", pair["type"])
            if relation not in {
                "video_copy",
                "shared_interval",
                "document_instance",
                "identity",
                "exact_frame",
            }:
                raise PipelineError(
                    "Подтвердите копию/экземпляр документа; одного шаблона недостаточно"
                )
            if relation == "exact_frame" and not pair.get("exact"):
                raise PipelineError("Точное совпадение требует доказательства равных RGB-пикселей")
            links.append((pair["left"], pair["right"]))
        elif status == "unresolved":
            unresolved.append(pair["id"])
    return Admission(tuple(sorted(set(links))), tuple(sorted(unresolved)))


def connected_groups(
    sequences: list[Sequence], policy: str = LEGACY_POLICY, links=()
) -> list[list[Sequence]]:
    if policy not in {LEGACY_POLICY, POLICY_VERSION}:
        raise PipelineError(f"Неизвестная политика разбиения: {policy}")
    parent = {s.key: s.key for s in sequences}
    if len(parent) != len(sequences):
        raise PipelineError("Повтор ключей видео при проверке границ")

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        parent[find(a)] = find(b)

    owners = {}
    for seq in sequences:
        for field in (
            ("document", "template", "group") if policy == LEGACY_POLICY else ("document", "group")
        ):
            token = field, getattr(seq, field)
            if token in owners:
                union(seq.key, owners[token])
            owners[token] = seq.key
    # Keep intermediate nodes of audit links: transitive paths may pass through videos
    # outside the train/evaluation subset (e.g. skipped short sequences).
    for a, b in links:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        union(a, b)
    groups = {}
    for seq in sequences:
        groups.setdefault(find(seq.key), []).append(seq)
    return sorted(groups.values(), key=lambda group: min(s.key for s in group))


def assert_boundaries(
    train: list[Sequence], evaluation: list[Sequence], policy: str = LEGACY_POLICY, links=()
) -> None:
    a, b = {s.key for s in train}, {s.key for s in evaluation}
    if a & b:
        raise PipelineError(f"Утечка train/validation по key: {sorted(a & b)[:5]}")
    for group in connected_groups(train + evaluation, policy, links):
        keys = {s.key for s in group}
        if keys & a and keys & b:
            raise PipelineError(
                f"Утечка train/validation по связанным document/group/template: {sorted(keys)[:5]}"
            )
    paths = {str(Path(f.path).resolve()) for s in train for f in s.frames}
    if paths & {str(Path(f.path).resolve()) for s in evaluation for f in s.frames}:
        raise PipelineError("Утечка файлов кадров train/validation")


def load_audit(
    audit: Path,
    decisions_path: Path | None = None,
    *,
    sequences=None,
    workers: int = 1,
    require_resolved: bool = True,
) -> tuple[dict, Admission]:
    summary_path = audit / "audit.json"
    summary = read_json(summary_path)
    if summary.get("schema") != PROTOCOL_VERSION:
        raise PipelineError("Неизвестный протокол аудита")
    protocol = summary.get("protocol", {})
    if (
        summary.get("protocol_sha256") != digest(protocol)
        or protocol.get("version") != PROTOCOL_VERSION
        or summary.get("binding")
        != digest({"content": summary.get("content_identities"), "protocol": protocol})
    ):
        raise PipelineError("Привязка аудита к содержимому или протоколу повреждена")
    coverage = summary.get("coverage", {})
    frames = coverage.get("frames", 0)
    complete = (
        frames > 0
        and all(
            coverage.get(field) == frames
            for field in ("file_sha256", "rgb_sha256", "full_phash", "full_sscd")
        )
        and coverage.get("document_sscd") == coverage.get("document_phash")
        and bool(protocol.get("sscd_sha256"))
        and protocol.get("calibration", {}).get("status") == "CALIBRATED"
    )
    if summary.get("protocol_qualified") and not complete:
        raise PipelineError("Неполное покрытие не может давать допуск аудита")
    if sha256(audit / "pairs.jsonl") != summary["pairs_sha256"]:
        raise PipelineError("Пары аудита изменились")
    pairs = read_jsonl(audit / "pairs.jsonl")
    decisions_path = decisions_path or audit / "decisions.json"
    admission = decide(pairs, read_json(decisions_path), summary["binding"])
    if require_resolved:
        if not summary["protocol_qualified"]:
            raise PipelineError("Аудит не завершил SSCD/калибровку/визуальное покрытие")
        if admission.unresolved:
            raise PipelineError(
                f"Аудит содержит неразобранные кандидаты: {len(admission.unresolved)}"
            )
    if sequences is not None:
        actual = dict(
            ordered_map(sequence_content, sorted(sequences, key=lambda s: s.key), workers)
        )
        if actual != summary["content_identities"]:
            raise PipelineError("Аудит устарел: изменилось содержимое корпуса или состав видео")
    receipt = {
        "audit_dir": str(audit.resolve()),
        "audit_sha256": sha256(summary_path),
        "decisions": str(decisions_path.resolve()),
        "decisions_sha256": sha256(decisions_path),
        "binding": summary["binding"],
        "links_sha256": digest(admission.links),
        "status": "AUDITED_PROTOCOL_PASS"
        if not admission.unresolved and summary["protocol_qualified"]
        else "BLOCKED",
    }
    return receipt, admission


def verify_receipt(receipt: dict, sequences: list[Sequence], *, workers: int = 1):
    audit, decisions = Path(receipt["audit_dir"]), Path(receipt["decisions"])
    if (
        sha256(audit / "audit.json") != receipt["audit_sha256"]
        or sha256(decisions) != receipt["decisions_sha256"]
    ):
        raise PipelineError("Аудит или решения изменились после назначения выборок")
    checked, admission = load_audit(audit, decisions, sequences=sequences, workers=workers)
    if checked != receipt:
        raise PipelineError("Контрольные суммы допуска аудита не совпадают")
    return admission

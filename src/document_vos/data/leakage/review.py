"""Publish reviewed decisions against immutable audit evidence without rescanning images."""

import html
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from document_vos.data.leakage.policy import load_audit
from document_vos.io import PipelineError, read_json, read_jsonl, sha256, write_json
from document_vos.locking import exclusive_lock
from document_vos.runs import Run


def review_audit(audit: Path, decisions: Path, output: Path, *, result_root=Path("results")):
    _, admission = load_audit(audit, decisions, require_resolved=False)
    summary = read_json(audit / "audit.json")
    pairs = read_jsonl(audit / "pairs.jsonl")
    linked = set(admission.links)
    cross = [
        p["id"]
        for p in pairs
        if (p["left"], p["right"]) in linked
        and p.get("split", [None, None])[0] is not None
        and p["split"][0] != p["split"][1]
    ]
    summary.update(
        cross_split_confirmed=cross,
        unresolved=len(admission.unresolved),
        admission="BLOCKED"
        if admission.unresolved or not summary["protocol_qualified"]
        else "AUDITED_PROTOCOL_PASS",
        evaluation_status="LEAKAGE_AFFECTED"
        if cross
        else ("NO_CONFIRMED_CROSS_SPLIT_LINKS" if summary.get("split_sha256") else "NOT_CHECKED"),
        source_audit_sha256=sha256(audit / "audit.json"),
        review_decisions_sha256=sha256(decisions),
    )
    inputs = {"audit_sha256": sha256(audit / "audit.json"), "decisions_sha256": sha256(decisions)}
    with exclusive_lock(output.parent / f".{output.name}.lock"):
        run = Run(result_root, "review-leakage", {}, inputs, output=output)

        def publish(target):
            target.mkdir()
            shutil.copyfile(audit / "pairs.jsonl", target / "pairs.jsonl")
            shutil.copyfile(decisions, target / "decisions.json")
            if (
                sha256(target / "decisions.json") != inputs["decisions_sha256"]
                or sha256(audit / "audit.json") != inputs["audit_sha256"]
                or sha256(target / "pairs.jsonl") != summary["pairs_sha256"]
            ):
                raise PipelineError("Входы разбора изменились во время публикации")
            write_json(target / "audit.json", summary)
            write_json(
                target / "links.json",
                {
                    "schema": "document-vos/leakage-links-v1",
                    "binding": summary["binding"],
                    "links": admission.links,
                },
            )
            displayed = {k: v for k, v in summary.items() if k != "content_identities"}
            counts = Counter(row["status"] for row in read_json(decisions)["decisions"])
            evidence = os.path.relpath(audit / "index.html", target)
            (target / "index.html").write_text(
                '<!doctype html><meta charset="utf-8"><title>Разбор аудита</title>'
                '<h1>Разбор аудита</h1><p><a href="'
                + html.escape(evidence, quote=True)
                + '">Исходные сопоставленные кадры</a></p>'
                "<p>"
                + html.escape(str(dict(counts)))
                + "</p><pre>"
                + html.escape(json.dumps(displayed, ensure_ascii=False, indent=2))
                + "</pre>",
                encoding="utf-8",
            )

        report = run.stage("report", publish)
        result = run.finish(status="BLOCKED" if summary["admission"] == "BLOCKED" else "COMPLETE")
        return {
            **result,
            "audit": str(report),
            "admission": summary["admission"],
            "evaluation_status": summary["evaluation_status"],
            "unresolved": len(admission.unresolved),
        }

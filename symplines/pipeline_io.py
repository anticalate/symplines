"""Shared JSONL / sharding helpers for census, screen, and invariants CLIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Iterator


def parse_shard(text: str) -> tuple[int, int]:
    residue, modulus = parse_pair(text, "shard")
    if modulus <= 0 or not 0 <= residue < modulus:
        raise argparse.ArgumentTypeError("need 0 <= RES < MOD")
    return residue, modulus


def parse_pair(text: str, name: str) -> tuple[int, int]:
    try:
        left, right = text.split("/", 1)
        return int(left), int(right)
    except (ValueError, AttributeError) as exc:
        raise argparse.ArgumentTypeError(f"{name} must have form A/B") from exc


def incidence_in_shard(
    incidence_id: str, shard: tuple[int, int] | None
) -> bool:
    if shard is None:
        return True
    residue, modulus = shard
    return sum(ord(ch) for ch in incidence_id) % modulus == residue


def load_jsonl(path: Path) -> Iterator[dict]:
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_jsonl_row(stream, row: dict) -> None:
    stream.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    stream.flush()


def census_record(
    *,
    n: int,
    incidence_id: str,
    blocks: Iterable[Iterable[int]],
    oriented_matroids: Iterable[str],
    passage_components,
    labelled_reorientation_classes: int | None,
    complete: bool,
    sat_split: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Thin combinatorial census record (no edges / realizability / wirings)."""
    words = sorted(oriented_matroids)
    components = []
    for component in passage_components:
        if hasattr(component, "component_id"):
            cid = component.component_id
            members = list(component.members)
            size = len(members)
        else:
            cid = component["component_id"]
            members = list(component["members"])
            size = component.get("size", len(members))
        components.append(
            {"component_id": cid, "members": members, "size": size}
        )
    sat: dict[str, Any] = {
        "labelled_reorientation_classes": labelled_reorientation_classes,
        "complete": complete,
    }
    if sat_split is not None:
        sat["split"] = list(sat_split)
    return {
        "incidence": {
            "n": n,
            "incidence_id": incidence_id,
            "blocks": [list(block) for block in blocks],
        },
        "oriented_matroids": words,
        "oriented_matroid_count": len(words),
        "passage_components": components,
        "sat": sat,
    }


def normalize_census_record(rec: dict) -> dict:
    """Normalize a census-shaped dict to the thin record layout."""
    incidence = rec.get("incidence", {})
    return census_record(
        n=incidence.get("n"),
        incidence_id=incidence.get("incidence_id"),
        blocks=incidence.get("blocks") or (),
        oriented_matroids=rec.get("oriented_matroids") or (),
        passage_components=rec.get("passage_components") or (),
        labelled_reorientation_classes=(rec.get("sat") or {}).get(
            "labelled_reorientation_classes"
        ),
        complete=bool((rec.get("sat") or {}).get("complete")),
        sat_split=(
            tuple((rec.get("sat") or {})["split"])
            if (rec.get("sat") or {}).get("split") is not None
            else None
        ),
    )


def load_census_records(
    paths: list[Path],
    *,
    shard: tuple[int, int] | None = None,
    require_oms: bool = False,
) -> list[dict]:
    records = []
    seen: set[str] = set()
    for path in paths:
        for rec in load_jsonl(path):
            iid = rec["incidence"]["incidence_id"]
            if iid in seen:
                continue
            if not incidence_in_shard(iid, shard):
                continue
            rec = normalize_census_record(rec)
            if require_oms and not rec.get("oriented_matroid_count"):
                continue
            seen.add(iid)
            records.append(rec)
    return records

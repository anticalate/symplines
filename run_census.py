#!/usr/bin/env python
"""Combinatorial pseudoline census: incidences, OMs, passage components.

Run inside the Sage environment, for example:

    python run_census.py 9

Each JSONL row is a thin ``symplines.census.v1`` record (no realizability,
passage edges, or wirings). Realizability belongs in
``run_realizability_screen.py``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from symplines.incidence_enum import (  # noqa: E402
    IncidenceRecord,
    generate_incidence_cores,
    make_incidence_record,
)
from symplines.oriented_matroids import (  # noqa: E402
    Chirotope,
    OMEnumerationResult,
    enumerate_oriented_matroids,
    passage_components,
)
from symplines.pipeline_io import (  # noqa: E402
    census_record,
    load_jsonl,
    normalize_census_record,
    parse_pair,
    write_jsonl_row,
)


def completed_keys(path: Path) -> set[tuple[str, tuple[int, int] | None]]:
    keys: set[tuple[str, tuple[int, int] | None]] = set()
    if not path.exists():
        return keys
    for record in load_jsonl(path):
        split = record.get("sat", {}).get("split")
        keys.add(
            (
                record["incidence"]["incidence_id"],
                tuple(split) if split is not None else None,
            )
        )
    return keys


def build_census_record(
    incidence: IncidenceRecord,
    enumeration: OMEnumerationResult,
    *,
    max_local_support: int | None = None,
    sat_split: tuple[int, int] | None = None,
) -> dict:
    complete = enumeration.complete and sat_split is None
    components = (
        passage_components(
            incidence,
            enumeration.representatives,
            max_support_size=max_local_support,
        )
        if complete
        else ()
    )
    return census_record(
        n=incidence.n,
        incidence_id=incidence.incidence_id,
        blocks=incidence.blocks,
        oriented_matroids=enumeration.representatives,
        passage_components=components,
        labelled_reorientation_classes=(
            enumeration.labelled_reorientation_classes
        ),
        complete=complete,
        sat_split=sat_split,
    )


def summarize_file(path: Path) -> dict:
    incidences = 0
    oms = 0
    components = 0
    complete = 0
    for record in load_jsonl(path):
        incidences += 1
        oms += int(record.get("oriented_matroid_count") or 0)
        components += len(record.get("passage_components") or ())
        if (record.get("sat") or {}).get("complete"):
            complete += 1
    return {
        "incidences": incidences,
        "complete_incidences": complete,
        "oriented_matroids": oms,
        "passage_components": components,
    }


def merge_shards(paths: list[Path], *, max_local_support: int | None) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for path in paths:
        for record in load_jsonl(path):
            grouped[record["incidence"]["incidence_id"]].append(record)

    output = []
    for incidence_id in sorted(grouped):
        records = grouped[incidence_id]
        first = records[0]
        incidence = make_incidence_record(
            first["incidence"]["blocks"], first["incidence"]["n"]
        )
        complete_record = next(
            (record for record in records if record["sat"].get("complete")),
            None,
        )
        if complete_record is not None:
            output.append(normalize_census_record(complete_record))
            continue

        splits = [tuple(record["sat"]["split"]) for record in records]
        bit_counts = {bits for _, bits in splits}
        if len(bit_counts) != 1:
            raise ValueError(f"inconsistent SAT split sizes for {incidence_id}")
        bits = bit_counts.pop()
        parts = {part for part, _ in splits}
        if parts != set(range(1 << bits)):
            missing = sorted(set(range(1 << bits)) - parts)
            raise ValueError(f"missing SAT parts for {incidence_id}: {missing}")
        words = {
            word for record in records for word in record["oriented_matroids"]
        }
        representatives = {word: Chirotope.from_word(word) for word in words}
        enumeration = OMEnumerationResult(
            incidence_id=incidence_id,
            labelled_reorientation_classes=sum(
                record["sat"]["labelled_reorientation_classes"] or 0
                for record in records
            ),
            automorphism_count=0,
            representatives=representatives,
            complete=True,
        )
        output.append(
            build_census_record(
                incidence,
                enumeration,
                max_local_support=max_local_support,
            )
        )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, nargs="?", help="number of lines")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-points", type=int, default=3)
    parser.add_argument("--max-points", type=int)
    parser.add_argument("--incidence-shard")
    parser.add_argument("--sat-split")
    parser.add_argument("--include-melchior-failures", action="store_true")
    parser.add_argument(
        "--max-local-support",
        type=int,
        help="largest support contracted to one local wall (default: n-1)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge-shards", type=Path, nargs="+")
    parser.add_argument("--summarize", type=Path)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.max_local_support is not None and args.max_local_support < 3:
        parser.error("--max-local-support must be at least 3")
    if args.summarize:
        print(json.dumps(summarize_file(args.summarize), sort_keys=True))
        return 0
    if args.merge_shards:
        if args.output is None:
            parser.error("--merge-shards requires --output")
        records = merge_shards(
            args.merge_shards, max_local_support=args.max_local_support
        )
        with args.output.open("w") as stream:
            for record in records:
                write_jsonl_row(stream, record)
        print(f"merged {len(records)} incidences into {args.output}")
        return 0
    if args.n is None:
        parser.error("n is required unless --merge-shards or --summarize is used")

    incidence_shard = (
        parse_pair(args.incidence_shard, "incidence shard")
        if args.incidence_shard
        else None
    )
    sat_split = (
        parse_pair(args.sat_split, "SAT split") if args.sat_split else None
    )
    output = args.output or ROOT / f"census_n{args.n}.jsonl"
    done = completed_keys(output) if args.resume else set()
    mode = "a" if args.resume else "w"
    started = time.time()
    written = 0
    with output.open(mode) as stream:
        for incidence in generate_incidence_cores(
            args.n,
            min_points=args.min_points,
            max_points=args.max_points,
            shard=incidence_shard,
            require_melchior=not args.include_melchior_failures,
        ):
            key = (incidence.incidence_id, sat_split)
            if key in done:
                continue
            enumeration = enumerate_oriented_matroids(
                incidence, split=sat_split
            )
            record = build_census_record(
                incidence,
                enumeration,
                max_local_support=args.max_local_support,
                sat_split=sat_split,
            )
            write_jsonl_row(stream, record)
            written += 1
            print(
                f"[{written}] {incidence.incidence_id}: "
                f"{len(enumeration.representatives)} OM classes "
                f"({time.time() - started:.1f}s)",
                flush=True,
            )
    print(f"wrote {written} records to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

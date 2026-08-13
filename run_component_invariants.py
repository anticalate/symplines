#!/usr/bin/env python
"""Compute one topological invariant per passage component on desired hits.

For each incidence in ``desired_n*.json`` (or potential-desired), look up the
census record, recover a wiring for one representative OM in every passage
component, build its braid monodromy, compute a selected invariant, and report
incidences whose components disagree.

Every invariant callback always receives ``braids`` (and ``events``, ``n``).
Invariants that need projective ``pi_1`` build it via ``projective_pi1``.

Default invariant is LCS torsion (GAP NQ). Switch with ``--invariant``.
To add a new one, register it in ``INVARIANTS`` with
``fn(*, braids=, events=, n=, ...)``.

Examples:

    python run_component_invariants.py \\
      --desired output/desired_n9.json \\
      --census output/census_n9.jsonl \\
      --record-shard 0/64 \\
      --output shards/compinv/n9-lcs-0.jsonl \\
      --resume

    python run_component_invariants.py \\
      --merge-shards shards/compinv/n9-lcs-*.jsonl \\
      --output output/component_invariants_n9_lcs.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_N = os.environ.get("N", "11")
OUT_DIR = Path(os.environ.get("OUT_DIR", str(REPO_ROOT / "output")))

from sage.schemes.curves.zariski_vankampen import (
    fundamental_group_from_braid_mon,
)

from symplines.core_wiring import wiring_from_chirotope
from symplines.invariants import (
    SMALL_NONABELIAN,
    alexander_invariants_meridian,
    alexander_polynomial,
    braid_monodromy_images,
    fingerprint,
    lcs_quotients,
    nonabelian_quotients,
)
from symplines.oriented_matroids import Chirotope
from symplines.pipeline_io import (
    incidence_in_shard,
    load_jsonl,
    parse_shard,
)
from symplines.wiring import braid_monodromy_wiring


def json_ready(obj: Any):
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [json_ready(v) for v in obj]
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return obj




def load_done(path: Path) -> dict[str, dict]:
    done = {}
    if not path.exists():
        return done
    for record in load_jsonl(path):
        done[record["incidence_id"]] = record
    return done




def select_hits(desired: dict, which: str) -> list[dict]:
    if which == "desired":
        return list(desired.get("desired_hits") or [])
    if which == "potential":
        return list(desired.get("potential_desired_hits") or [])
    if which == "potential-only":
        return list(desired.get("potential_desired_only_hits") or [])
    if which == "both":
        seen = set()
        out = []
        for hit in list(desired.get("desired_hits") or []) + list(
            desired.get("potential_desired_hits") or []
        ):
            iid = hit["incidence_id"]
            if iid in seen:
                continue
            seen.add(iid)
            out.append(hit)
        return out
    raise ValueError(f"unknown hits selector {which!r}")


def index_census(path: Path, wanted: set[str]) -> dict[str, dict]:
    found = {}
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            iid = rec["incidence"]["incidence_id"]
            if iid in wanted and iid not in found:
                found[iid] = rec
                if len(found) == len(wanted):
                    break
    missing = wanted - set(found)
    if missing:
        sample = sorted(missing)[:5]
        raise FileNotFoundError(
            f"census missing {len(missing)} desired incidences; "
            f"examples: {sample}"
        )
    return found


def recover_wiring(word: str):
    got = wiring_from_chirotope(Chirotope.from_word(word))
    if got is None:
        return None
    return got[0]


def projective_pi1(braids, n: int, *, simplified: bool = True):
    """Projective fundamental group from an already-computed braid monodromy."""
    return fundamental_group_from_braid_mon(
        braids,
        degree=n,
        simplified=simplified,
        projective=True,
        puiseux=True,
    )


# ---------------------------------------------------------------------------
# Pluggable invariants. Each returns (fingerprint, details).
#
# Every callback always receives:
#   braids=   braid monodromy list in B_n
#   events=   wiring diagram events
#   n=        number of lines
# plus CLI options (nq_class, quotient_names, burau_specs, simplified, ...).
#
# If you need projective pi_1, call ``projective_pi1(braids, n, simplified=...)``.
# fingerprint must be JSON-serializable and equality-comparable.
# ---------------------------------------------------------------------------

InvariantFn = Callable[..., tuple[Any, dict]]


def inv_lcs(*, braids, n: int, nq_class: int, simplified: bool = True, **_kwargs):
    group = projective_pi1(braids, n, simplified=simplified)
    lcs = lcs_quotients(group, nilpotency_class=nq_class)
    details = {
        "nilpotency_class": lcs["nilpotency_class"],
        "factors": [list(fac) for fac in lcs["factors"]],
        "free_ranks": [int(r) for r in lcs["free_ranks"]],
        "torsion": [list(t) for t in lcs["torsion"]],
        "has_torsion": bool(lcs["has_torsion"]),
        "projective_group": {
            "generators": int(group.ngens()),
            "relations": len(group.relations()),
            "simplified": bool(simplified),
            "projective": True,
        },
    }
    fingerprint_key = {
        "free_ranks": details["free_ranks"],
        "torsion": details["torsion"],
    }
    return fingerprint_key, details


def inv_lcs_torsion(
    *, braids, n: int, nq_class: int, simplified: bool = True, **_kwargs
):
    key, details = inv_lcs(
        braids=braids, n=n, nq_class=nq_class, simplified=simplified
    )
    return {"torsion": key["torsion"]}, details


def inv_abelian(*, braids, n: int, simplified: bool = True, **_kwargs):
    group = projective_pi1(braids, n, simplified=simplified)
    ab = [int(x) for x in group.abelian_invariants()]
    return ab, {
        "abelian_invariants": ab,
        "projective_group": {
            "generators": int(group.ngens()),
            "relations": len(group.relations()),
            "simplified": bool(simplified),
            "projective": True,
        },
    }


def inv_quotients(
    *,
    braids,
    n: int,
    quotient_names: tuple[str, ...],
    simplified: bool = True,
    **_kwargs,
):
    group = projective_pi1(braids, n, simplified=simplified)
    quo = nonabelian_quotients(group, names=quotient_names, counts=True)
    details = {str(k): int(v) for k, v in quo.items()}
    return details, {
        "quotients": details,
        "projective_group": {
            "generators": int(group.ngens()),
            "relations": len(group.relations()),
            "simplified": bool(simplified),
            "projective": True,
        },
    }


def inv_fingerprint(
    *,
    braids,
    n: int,
    quotient_names: tuple[str, ...],
    simplified: bool = True,
    **_kwargs,
):
    group = projective_pi1(braids, n, simplified=simplified)
    fp = fingerprint(group, quotient_names=quotient_names)
    details = {
        "abelian_invariants": list(fp["abelian_invariants"]),
        "quotients": {str(k): int(v) for k, v in fp["quotients"]},
        "projective_group": {
            "generators": int(group.ngens()),
            "relations": len(group.relations()),
            "simplified": bool(simplified),
            "projective": True,
        },
    }
    return details, details


def inv_alexander(*, braids, n: int, simplified: bool = True, **_kwargs):
    group = projective_pi1(braids, n, simplified=simplified)
    poly = alexander_polynomial(group, normalize=True)
    text = str(poly)
    return text, {
        "alexander_polynomial": text,
        "projective_group": {
            "generators": int(group.ngens()),
            "relations": len(group.relations()),
            "simplified": bool(simplified),
            "projective": True,
        },
    }


def inv_alexander_meridian(
    *, braids, n: int, simplified: bool = False, **_kwargs
):
    group = projective_pi1(braids, n, simplified=simplified)
    factors = alexander_invariants_meridian(group, normalize=True)
    text = [str(f) for f in factors]
    return text, {
        "alexander_invariants_meridian": text,
        "projective_group": {
            "generators": int(group.ngens()),
            "relations": len(group.relations()),
            "simplified": bool(simplified),
            "projective": True,
        },
    }


def _burau_fingerprint(burau_rows: list[dict]) -> list[dict]:
    """Stable comparison key for braid-monodromy Burau specializations."""
    rows = []
    for entry in burau_rows:
        rows.append(
            {
                "p": entry.get("p"),
                "t": entry.get("t"),
                "status": entry.get("status"),
                "order": entry.get("order"),
                "generator_orders": list(entry.get("generator_orders") or []),
                "det_image_order": entry.get("det_image_order"),
                "algebra_dim": entry.get("algebra_dim"),
            }
        )
    rows.sort(key=lambda row: (row["p"] is None, row["p"], row["t"], row["status"]))
    return rows


def inv_burau(*, events, n: int, burau_specs, braids=None, **_kwargs):
    # braid_monodromy_images rebuilds braids from events; braids is accepted
    # so the common callback signature stays uniform.
    del braids
    images = braid_monodromy_images(
        events,
        n,
        check=False,
        burau_specs=burau_specs,
        skip_group_bfs=True,
        profile=True,
    )
    details = json_ready(images)
    fingerprint_key = {
        "num_braids": details.get("num_braids"),
        "artin_order": (details.get("artin_symmetric") or {}).get("order"),
        "burau": _burau_fingerprint(details.get("burau") or []),
    }
    return fingerprint_key, details


def inv_wiring_events(*, events, braids=None, **_kwargs):
    """Identity fingerprint on the wiring diagram itself (debug / baseline)."""
    del braids
    key = [list(event) for event in events]
    return key, {"events": key}


INVARIANTS: dict[str, dict[str, Any]] = {
    "lcs": {
        "fn": inv_lcs,
        "simplified": True,
        "needs_nq": True,
        "help": "projective pi_1 LCS free ranks + torsion (default)",
    },
    "lcs-torsion": {
        "fn": inv_lcs_torsion,
        "simplified": True,
        "needs_nq": True,
        "help": "projective pi_1 LCS torsion lists only",
    },
    "abelian": {
        "fn": inv_abelian,
        "simplified": True,
        "needs_nq": False,
        "help": "projective pi_1 H_1 abelian invariants",
    },
    "quotients": {
        "fn": inv_quotients,
        "simplified": True,
        "needs_nq": False,
        "help": "epimorphism counts onto small nonabelian groups",
    },
    "fingerprint": {
        "fn": inv_fingerprint,
        "simplified": True,
        "needs_nq": False,
        "help": "abelian invariants + small quotient counts",
    },
    "alexander": {
        "fn": inv_alexander,
        "simplified": True,
        "needs_nq": False,
        "help": "one-variable Alexander polynomial of simplified group",
    },
    "alexander-meridian": {
        "fn": inv_alexander_meridian,
        "simplified": False,
        "needs_nq": False,
        "help": "meridian Alexander invariant factors (unsimplified group)",
    },
    "burau": {
        "fn": inv_burau,
        "simplified": True,
        "needs_nq": False,
        "help": "braid-monodromy Burau specializations",
    },
    "wiring-events": {
        "fn": inv_wiring_events,
        "simplified": True,
        "needs_nq": False,
        "help": "raw wiring event list (baseline / debug)",
    },
}


def compute_component(
    *,
    word: str,
    n: int,
    component_id: int,
    members: list[str],
    invariant_name: str,
    nq_class: int,
    quotient_names: tuple[str, ...],
    burau_specs,
) -> dict:
    started = time.time()
    out = {
        "component_id": component_id,
        "size": len(members),
        "representative": word,
        "members": list(members),
    }
    spec = INVARIANTS[invariant_name]
    try:
        t0 = time.time()
        events = recover_wiring(word)
        out["elapsed_wiring_seconds"] = time.time() - t0
        if events is None:
            out["status"] = "wiring_missing"
            out["elapsed_seconds"] = time.time() - started
            return out
        out["events"] = [list(event) for event in events]

        t0 = time.time()
        braids = braid_monodromy_wiring(events, n, check=True)
        out["elapsed_braid_monodromy_seconds"] = time.time() - t0
        out["num_braids"] = len(braids)

        t0 = time.time()
        fingerprint_key, details = spec["fn"](
            braids=braids,
            events=events,
            n=n,
            nq_class=nq_class,
            quotient_names=quotient_names,
            burau_specs=burau_specs,
            simplified=spec.get("simplified", True),
        )
        out["elapsed_invariant_seconds"] = time.time() - t0
        out["invariant"] = invariant_name
        out["fingerprint"] = fingerprint_key
        out["details"] = details
        out["status"] = "computed"
    except Exception as error:
        out["status"] = "error"
        out["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
    out["elapsed_seconds"] = time.time() - started
    return out


def distinction_from_components(components: list[dict]) -> dict:
    computed = [c for c in components if c.get("status") == "computed"]
    by_fp: dict[str, list[int]] = defaultdict(list)
    for comp in computed:
        key = json.dumps(comp.get("fingerprint"), sort_keys=True)
        by_fp[key].append(comp["component_id"])
    fingerprints = sorted(by_fp)
    return {
        "distinguished": len(fingerprints) > 1,
        "n_computed": len(computed),
        "n_fingerprints": len(fingerprints),
        "fingerprint_groups": [
            {
                "fingerprint": json.loads(key),
                "component_ids": by_fp[key],
            }
            for key in fingerprints
        ],
        "incomplete": any(
            c.get("status") != "computed" for c in components
        ),
    }


def process_incidence(
    hit: dict,
    census_rec: dict,
    args,
) -> dict:
    started = time.time()
    iid = hit["incidence_id"]
    incidence = census_rec["incidence"]
    n = int(incidence["n"])
    blocks = [list(block) for block in incidence["blocks"]]
    components = []
    for comp in census_rec.get("passage_components") or []:
        members = list(comp.get("members") or [])
        if not members:
            components.append(
                {
                    "component_id": comp.get("component_id"),
                    "size": 0,
                    "status": "empty",
                }
            )
            continue
        components.append(
            compute_component(
                word=members[0],
                n=n,
                component_id=int(comp["component_id"]),
                members=members,
                invariant_name=args.invariant,
                nq_class=args.nq_class,
                quotient_names=tuple(args.quotients),
                burau_specs=args.burau_specs_parsed,
            )
        )
    distinction = distinction_from_components(components)
    return {
        "incidence_id": iid,
        "n": n,
        "blocks": blocks,
        "hit": {
            "realizable_components": hit.get("realizable_components"),
            "nonrealizable_components": hit.get("nonrealizable_components"),
            "nr_kind": hit.get("nr_kind"),
            "oriented_matroid_count": hit.get("oriented_matroid_count"),
        },
        "invariant": args.invariant,
        "nq_class": args.nq_class if INVARIANTS[args.invariant]["needs_nq"] else None,
        "components": components,
        "distinction": distinction,
        "status": (
            "distinguished"
            if distinction["distinguished"]
            else ("partial" if distinction["incomplete"] else "uniform")
        ),
        "elapsed_seconds": time.time() - started,
    }


def merge_shards(paths: list[Path], output: Path) -> list[dict]:
    best: dict[str, dict] = {}
    for path in paths:
        for record in load_jsonl(path):
            iid = record["incidence_id"]
            prior = best.get(iid)
            if prior is None:
                best[iid] = record
                continue
            # Prefer a complete/distinguished record over a partial one.
            rank = {
                "distinguished": 3,
                "uniform": 2,
                "partial": 1,
                "error": 0,
            }
            if rank.get(record.get("status"), 0) >= rank.get(prior.get("status"), 0):
                best[iid] = record
    records = [best[k] for k in sorted(best)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        for record in records:
            stream.write(json.dumps(json_ready(record), sort_keys=True) + "\n")
    return records


def summarize(records: list[dict]) -> dict:
    status = Counter(r.get("status") for r in records)
    invariant = Counter(r.get("invariant") for r in records)
    distinguished = [r for r in records if (r.get("distinction") or {}).get("distinguished")]
    summary = {
        "records": len(records),
        "status_counts": dict(status),
        "invariant_counts": dict(invariant),
        "distinguished_count": len(distinguished),
        "distinguished": [
            {
                "incidence_id": r["incidence_id"],
                "n_fingerprints": r["distinction"]["n_fingerprints"],
                "fingerprint_groups": r["distinction"]["fingerprint_groups"],
                "hit": r.get("hit"),
            }
            for r in distinguished
        ],
    }
    print(
        f"records={len(records)} status={dict(status)} "
        f"distinguished={len(distinguished)} invariants={dict(invariant)}",
        flush=True,
    )
    for item in summary["distinguished"]:
        print(
            f"  DISTINGUISHED {item['incidence_id']} "
            f"fingerprints={item['n_fingerprints']} "
            f"groups={item['fingerprint_groups']}",
            flush=True,
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--desired",
        type=Path,
        default=OUT_DIR / f"desired_n{DEFAULT_N}.json",
    )
    parser.add_argument(
        "--census",
        type=Path,
        default=OUT_DIR / f"census_n{DEFAULT_N}.jsonl",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--hits",
        choices=("desired", "potential", "potential-only", "both"),
        default="desired",
        help="which hit list from desired_n{DEFAULT_N}.json to process",
    )
    parser.add_argument(
        "--invariant",
        choices=sorted(INVARIANTS),
        default="lcs",
        help="invariant to compute once per passage component",
    )
    parser.add_argument("--nq-class", type=int, default=4)
    parser.add_argument(
        "--quotients",
        nargs="*",
        default=["S3", "D4", "Q8", "A4", "S4"],
        choices=[name for name, _ in SMALL_NONABELIAN],
    )
    parser.add_argument(
        "--burau-specs",
        nargs="*",
        default=None,
        help="for --invariant burau: list of p:t specializations, e.g. 5:2 7:3",
    )
    parser.add_argument("--record-shard", type=parse_shard, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--merge-shards",
        type=Path,
        nargs="+",
        help="merge incidence JSONL shards into --output and summarize",
    )
    parser.add_argument(
        "--summarize",
        type=Path,
        help="summarize an existing merged JSONL and exit",
    )
    parser.add_argument(
        "--list-invariants",
        action="store_true",
        help="print available --invariant choices and exit",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_invariants:
        for name, spec in sorted(INVARIANTS.items()):
            flags = []
            if spec.get("needs_nq"):
                flags.append("nq")
            if spec.get("simplified") is False:
                flags.append("unsimplified")
            tag = f"[{','.join(flags)}]" if flags else ""
            print(f"{name:20s} {tag:16s} {spec['help']}")
        return 0

    if args.summarize:
        records = list(load_jsonl(args.summarize))
        summary = summarize(records)
        summary_path = Path(str(args.summarize) + ".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(f"wrote {summary_path}", flush=True)
        return 0

    if args.merge_shards:
        if args.output is None:
            parser.error("--output is required with --merge-shards")
        records = merge_shards(args.merge_shards, args.output)
        summary = summarize(records)
        summary_path = Path(str(args.output) + ".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.output} and {summary_path}", flush=True)
        return 0

    if args.output is None:
        parser.error("--output is required")

    burau_specs = None
    if args.burau_specs:
        burau_specs = []
        for item in args.burau_specs:
            try:
                p_text, t_text = item.split(":", 1)
                burau_specs.append((int(p_text), int(t_text)))
            except ValueError:
                parser.error(f"bad --burau-specs entry {item!r}; expected p:t")
    args.burau_specs_parsed = burau_specs

    desired = json.loads(args.desired.read_text())
    hits = select_hits(desired, args.hits)
    hits = [
        hit
        for hit in hits
        if incidence_in_shard(hit["incidence_id"], args.record_shard)
    ]
    hits.sort(key=lambda hit: hit["incidence_id"])
    if args.limit is not None:
        hits = hits[: args.limit]

    wanted = {hit["incidence_id"] for hit in hits}
    print(
        f"hits={len(hits)} invariant={args.invariant} "
        f"shard={args.record_shard} census={args.census}",
        flush=True,
    )
    census = index_census(args.census, wanted) if wanted else {}

    spec = INVARIANTS[args.invariant]
    if spec["needs_nq"]:
        from sage.all import libgap

        loaded = libgap.LoadPackage("nq")
        if loaded is False or str(loaded) == "fail":
            raise RuntimeError("GAP package nq is required for LCS invariants")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.output) if args.resume else {}
    mode = "a" if args.resume else "w"
    with args.output.open(mode) as stream:
        for index, hit in enumerate(hits):
            iid = hit["incidence_id"]
            if iid in done:
                print(f"[{index+1}/{len(hits)}] SKIP {iid}", flush=True)
                continue
            print(f"[{index+1}/{len(hits)}] {iid} ...", flush=True)
            record = process_incidence(hit, census[iid], args)
            stream.write(json.dumps(json_ready(record), sort_keys=True) + "\n")
            stream.flush()
            dist = record.get("distinction") or {}
            print(
                f"  status={record.get('status')} "
                f"components={len(record.get('components') or [])} "
                f"fingerprints={dist.get('n_fingerprints')} "
                f"[{record.get('elapsed_seconds'):.1f}s]",
                flush=True,
            )
            if dist.get("distinguished"):
                print(
                    f"  DISTINGUISHED groups={dist.get('fingerprint_groups')}",
                    flush=True,
                )
            done[iid] = record

    summarize(list(done.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

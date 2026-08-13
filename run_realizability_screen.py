#!/usr/bin/env python
"""Realizability screen for combinatorial census JSONL.

Modes (``--mode``):

- ``exact`` (default): BFP, then certified exact search via
  ``classify_realizability`` (FMM / Gröbner / numerical lift). Statuses are
  ``realizable``, ``nonrealizable``, or ``unknown``.
- ``bfp``: BFP only; non-hits stay ``unknown`` (cheap first pass).
- ``fp``: floating-point candidates (``fp_realizable``); fast triage.

Scope (``--scope``, for exact/fp):

- ``all`` (default): every OM on every incidence.
- ``bfp-sibling``: only incidences that already have a BFP-nonrealizable OM;
  once a passage component has one R witness, skip the rest.

Recommended two-pass exact path:

    python run_realizability_screen.py census.jsonl --mode bfp -o bfp.jsonl
    python run_realizability_screen.py census.jsonl --mode exact \\
        --prior bfp.jsonl -o screen.jsonl --summary desired.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from symplines.oriented_matroids import Chirotope, triples  # noqa: E402
from symplines.pipeline_io import (  # noqa: E402
    load_census_records,
    load_jsonl,
    parse_shard,
    write_jsonl_row,
)
from symplines.realizability import (  # noqa: E402
    _det3,
    _numerical_realization_candidates,
    classify_realizability,
    find_bfp_certificate,
    verify_bfp_certificate,
)


def hamm(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def score_rows(chi: Chirotope, rows, tol: float = 1e-8):
    ts = list(triples(chi.n))
    dets = [_det3(rows, t) for t in ts]
    zmax = max((abs(d) for d, t in zip(dets, chi.values) if t == 0), default=0.0)
    viol = sum(1 for d, t in zip(dets, chi.values) if t and t * d <= tol)
    pmin = min((t * d for d, t in zip(dets, chi.values) if t), default=0.0)
    return {"zero_max_abs": zmax, "sign_violations": viol, "signed_det_min": pmin}


def exp_model_fp(chi: Chirotope, *, attempts: int, seed: int, tol: float):
    for rows in _numerical_realization_candidates(
        chi, attempts=attempts, seed=seed, tolerance=tol
    ):
        quality = score_rows(chi, rows, tol=tol)
        if quality["sign_violations"] == 0 and quality["zero_max_abs"] <= tol:
            return rows, quality
    return None, None


def fit_exp_rows(chi: Chirotope, *, attempts: int = 40, seed: int = 0):
    for rows in _numerical_realization_candidates(
        chi, attempts=attempts, seed=seed, tolerance=1e-8
    ):
        return np.asarray(rows, dtype=float)
    return None


def free_vector_from_seed(chi: Chirotope, seed_rows: np.ndarray, tol: float = 1e-8):
    ts = list(triples(chi.n))
    pos_bases = [t for t, v in zip(ts, chi.values) if v > 0]
    if not pos_bases:
        return None, None
    basis = pos_bases[0]
    others = [i for i in range(chi.n) if i not in basis]
    try:
        gauge = np.linalg.inv(seed_rows[list(basis)].T)
    except np.linalg.LinAlgError:
        return None, None
    v0 = (gauge @ seed_rows.T).T
    norms = np.linalg.norm(v0, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    v0 = v0 / norms

    def inflate(x):
        full = np.zeros((chi.n, 3))
        for j, i in enumerate(basis):
            full[i] = np.eye(3)[j]
        full[others] = x.reshape(len(others), 3)
        return full

    def soft_obj(x, w_zero=1e4, soft=0.02):
        V = inflate(x)
        loss = 0.0
        for triple, tgt in zip(ts, chi.values):
            det = float(np.linalg.det(V[list(triple)]))
            if tgt == 0:
                loss += w_zero * det * det
            else:
                z = -(tgt * det - soft) / max(soft, 1e-6)
                pen = z if z > 40 else math.log1p(math.exp(z))
                loss += pen * pen
        return loss

    def resid(x, margin=0.01, zscale=1e3):
        V = inflate(x)
        vals = []
        for triple, tgt in zip(ts, chi.values):
            det = float(np.linalg.det(V[list(triple)]))
            if tgt == 0:
                vals.append(zscale * det)
            else:
                vals.append(max(0.0, margin - tgt * det) * 10)
        return np.asarray(vals)

    x = v0[others].ravel().copy()
    for w_zero, soft in ((1e2, 0.05), (1e3, 0.02), (1e4, 0.01), (1e6, 0.002)):
        res = minimize(
            lambda xx, w=w_zero, s=soft: soft_obj(xx, w_zero=w, soft=s),
            x,
            method="L-BFGS-B",
            options={"maxfun": 20000, "ftol": 1e-14},
        )
        x = res.x
    for zscale, margin in ((1e3, 0.01), (1e5, 0.005), (1e7, 0.001)):
        res = least_squares(
            lambda xx, zs=zscale, m=margin: resid(xx, margin=m, zscale=zs),
            x,
            max_nfev=15000,
            ftol=1e-14,
            xtol=1e-14,
            gtol=1e-14,
        )
        x = res.x
        quality = score_rows(chi, inflate(x), tol=tol)
        if quality["sign_violations"] == 0 and quality["zero_max_abs"] <= tol:
            return inflate(x), quality
    quality = score_rows(chi, inflate(x), tol=tol)
    if quality["sign_violations"] == 0 and quality["zero_max_abs"] <= tol:
        return inflate(x), quality
    return None, quality


def sibling_seeded_fp(
    chi: Chirotope,
    sibling_words: list[str],
    *,
    known_fp_rows: dict[str, list],
    tol: float,
):
    candidates = []
    for word in sibling_words:
        if word in known_fp_rows:
            candidates.append((hamm(chi.word, word), word, known_fp_rows[word]))
    if not candidates:
        dists = sorted((hamm(chi.word, w), w) for w in sibling_words)
        for _, word in dists[:6]:
            rows = fit_exp_rows(Chirotope.from_word(word), attempts=40, seed=1)
            if rows is not None:
                candidates.append((hamm(chi.word, word), word, rows.tolist()))
                known_fp_rows[word] = rows.tolist()
                break
    candidates.sort()
    best_fail = None
    for _, word, rows in candidates[:4]:
        hit, quality = free_vector_from_seed(
            chi, np.asarray(rows, dtype=float), tol=tol
        )
        if hit is not None:
            return hit, quality, word
        if quality is not None and (
            best_fail is None
            or (quality["sign_violations"], quality["zero_max_abs"])
            < (best_fail["sign_violations"], best_fail["zero_max_abs"])
        ):
            best_fail = quality
    return None, best_fail, None


def classify_bfp(word: str) -> dict:
    chi = Chirotope.from_word(word)
    t0 = time.time()
    bfp = find_bfp_certificate(chi)
    if bfp is not None:
        if not verify_bfp_certificate(chi, bfp):
            raise AssertionError("BFP failed verification")
        return {
            "status": "nonrealizable",
            "method": "biquadratic_final_polynomial",
            "elapsed_seconds": time.time() - t0,
        }
    return {
        "status": "unknown",
        "method": "bfp_only_pass",
        "elapsed_seconds": time.time() - t0,
    }


def classify_exact(word: str, *, attempts: int, seed: int, **exact_kwargs) -> dict:
    chi = Chirotope.from_word(word)
    t0 = time.time()
    result = classify_realizability(
        chi, attempts=attempts, seed=seed, **exact_kwargs
    )
    return {
        "status": result.status,
        "method": result.method,
        "elapsed_seconds": time.time() - t0,
    }


def classify_fp(
    word: str,
    sibling_words: list[str],
    *,
    known_fp_rows: dict[str, list],
    attempts: int,
    seed: int,
    tol: float,
    try_sibling: bool,
) -> dict:
    chi = Chirotope.from_word(word)
    t0 = time.time()
    bfp = find_bfp_certificate(chi)
    if bfp is not None:
        if not verify_bfp_certificate(chi, bfp):
            raise AssertionError("BFP failed verification")
        return {
            "status": "nonrealizable",
            "method": "biquadratic_final_polynomial",
            "elapsed_seconds": time.time() - t0,
        }

    rows, quality = exp_model_fp(chi, attempts=attempts, seed=seed, tol=tol)
    if rows is not None:
        known_fp_rows[word] = [[float(x) for x in row] for row in rows]
        return {
            "status": "fp_realizable",
            "method": "exp_model_least_squares",
            "elapsed_seconds": time.time() - t0,
            "quality": quality,
        }

    if try_sibling and sibling_words:
        hit, quality, _seed_word = sibling_seeded_fp(
            chi,
            sibling_words,
            known_fp_rows=known_fp_rows,
            tol=tol,
        )
        if hit is not None:
            known_fp_rows[word] = hit.tolist()
            return {
                "status": "fp_realizable",
                "method": "free_vector_from_sibling",
                "elapsed_seconds": time.time() - t0,
                "quality": quality,
            }

    return {
        "status": "unknown",
        "method": "no_bfp_or_fp_candidate",
        "elapsed_seconds": time.time() - t0,
    }


def thin_screen_row(row: dict) -> dict:
    out = {
        "incidence_id": row["incidence_id"],
        "chirotope": row["chirotope"],
        "status": row["status"],
        "method": row["method"],
    }
    if "component_id" in row:
        out["component_id"] = row["component_id"]
    if "elapsed_seconds" in row:
        out["elapsed_seconds"] = float(row["elapsed_seconds"])
    if row.get("status") == "fp_realizable" and isinstance(row.get("quality"), dict):
        quality = row["quality"]
        out["quality"] = {
            "zero_max_abs": float(f"{float(quality.get('zero_max_abs', 0.0)):.3e}"),
            "signed_det_min": float(f"{float(quality.get('signed_det_min', 0.0)):.6g}"),
        }
    return out


def merge_screen_files(paths: list[Path], output: Path) -> int:
    rank = {
        "nonrealizable": 3,
        "realizable": 3,
        "fp_realizable": 3,
        "unknown": 1,
    }
    best: dict[tuple[str, str], dict] = {}
    for path in paths:
        for row in load_jsonl(path):
            key = (row["incidence_id"], row["chirotope"])
            prior = best.get(key)
            if prior is None or rank.get(row.get("status"), 0) >= rank.get(
                prior.get("status"), 0
            ):
                if (
                    prior is not None
                    and prior.get("status") == row.get("status") == "unknown"
                    and prior.get("method") != "bfp_only_pass"
                    and row.get("method") == "bfp_only_pass"
                ):
                    continue
                if (
                    prior is not None
                    and prior.get("status") in {"realizable", "fp_realizable"}
                    and row.get("status") not in {"realizable", "fp_realizable"}
                ):
                    continue
                best[key] = thin_screen_row(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        for key in sorted(best):
            write_jsonl_row(handle, best[key])
    return len(best)


def is_fp_nonrealizable(row: dict) -> bool:
    status = row.get("status")
    method = row.get("method")
    if status == "nonrealizable":
        return True
    if status == "unknown" and method == "no_bfp_or_fp_candidate":
        return True
    return False


def find_desired(records, statuses_by_incidence, *, mode: str):
    """Return certified and potential R+NR passage-component hits."""
    r_status = "fp_realizable" if mode == "fp" else "realizable"
    certified = []
    potential = []
    for rec in records:
        iid = rec["incidence"]["incidence_id"]
        statuses = statuses_by_incidence.get(iid, {})
        if not statuses:
            continue
        has_R = []
        bfp_NR = []
        potential_NR = []
        heurs = []
        for comp in rec.get("passage_components", []):
            members = list(comp["members"])
            if not members or any(w not in statuses for w in members):
                continue
            rows = [statuses[w] for w in members]
            counts = Counter(row["status"] for row in rows)
            method_counts = Counter(row.get("method") for row in rows)
            heurs.append(
                {
                    "component_id": comp["component_id"],
                    "size": comp["size"],
                    "status_counts": dict(counts),
                    "method_counts": dict(method_counts),
                }
            )
            if counts.get(r_status, 0) > 0:
                has_R.append(comp["component_id"])
            if all(row.get("status") == "nonrealizable" for row in rows):
                bfp_NR.append(comp["component_id"])
            if mode == "fp":
                if all(is_fp_nonrealizable(row) for row in rows):
                    potential_NR.append(comp["component_id"])
            else:
                # Exact: potential NR = entire component still unknown.
                if all(row.get("status") == "unknown" for row in rows):
                    potential_NR.append(comp["component_id"])
        if not has_R:
            continue
        base = {
            "incidence_id": iid,
            "realizable_components": has_R,
            "component_statuses": heurs,
            "n": rec["incidence"]["n"],
            "oriented_matroid_count": rec["oriented_matroid_count"],
        }
        if bfp_NR:
            certified.append(
                {
                    **base,
                    "nonrealizable_components": bfp_NR,
                    "nr_kind": "bfp",
                }
            )
        if potential_NR:
            potential.append(
                {
                    **base,
                    "nonrealizable_components": potential_NR,
                    "nr_kind": "fp" if mode == "fp" else "unknown",
                }
            )
    return certified, potential


def summarize_hits(records, statuses_by_incidence, *, mode: str) -> dict:
    certified, potential = find_desired(
        records, statuses_by_incidence, mode=mode
    )
    certified_ids = {hit["incidence_id"] for hit in certified}
    potential_only = [
        hit for hit in potential if hit["incidence_id"] not in certified_ids
    ]
    return {
        "desired_hit_count": len(certified),
        "desired_hits": certified,
        "potential_desired_hit_count": len(potential),
        "potential_desired_hits": potential,
        "potential_desired_only_count": len(potential_only),
        "potential_desired_only_hits": potential_only,
    }


def component_id_for(rec: dict, word: str) -> int | None:
    for comp in rec.get("passage_components", []):
        if word in comp["members"]:
            return comp["component_id"]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--output", "-o", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument(
        "--mode",
        choices=("exact", "fp", "bfp"),
        default="exact",
        help="exact (default), fp (fast), or bfp-only first pass",
    )
    parser.add_argument(
        "--scope",
        choices=("all", "bfp-sibling"),
        default="all",
        help=(
            "for exact/fp: screen all OMs, or only incidences that already "
            "have a BFP-nonrealizable OM (and stop a component once one R hit)"
        ),
    )
    parser.add_argument("--attempts", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--no-sibling-rescue", action="store_true")
    parser.add_argument("--fmm-branch-cost", type=int, default=4)
    parser.add_argument("--fmm-random-specializations", type=int, default=1000)
    parser.add_argument("--max-algebraic-degree", type=int, default=6)
    parser.add_argument("--no-groebner", action="store_true")
    parser.add_argument("--groebner-max-solutions", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--prior",
        type=Path,
        help="seed prior OM statuses (e.g. merged BFP pass)",
    )
    parser.add_argument("--record-shard", type=parse_shard)
    parser.add_argument("--merge-shards", type=Path, nargs="+")
    args = parser.parse_args()

    if args.merge_shards:
        count = merge_screen_files(args.merge_shards, args.output)
        print(f"merged {count} OM rows into {args.output}", flush=True)
        return 0
    if not args.inputs:
        parser.error("inputs are required unless --merge-shards is used")

    all_records = load_census_records(
        args.inputs, shard=args.record_shard, require_oms=True
    )
    print(
        f"loaded {len(all_records)} incidences with OMs"
        + (
            f" (shard {args.record_shard[0]}/{args.record_shard[1]})"
            if args.record_shard
            else ""
        ),
        flush=True,
    )

    done: dict[tuple[str, str], dict] = {}
    for prior_path in filter(None, [args.prior, args.output if args.resume else None]):
        if not prior_path.exists():
            continue
        for row in load_jsonl(prior_path):
            key = (row["incidence_id"], row["chirotope"])
            if prior_path == args.output or key not in done:
                done[key] = thin_screen_row(row)
        print(f"loaded statuses from {prior_path}: {len(done)} rows", flush=True)

    bfp_incidences = {
        iid
        for (iid, _word), row in done.items()
        if row.get("status") == "nonrealizable"
    }
    if args.mode in {"exact", "fp"} and args.scope == "bfp-sibling":
        records = [
            rec
            for rec in all_records
            if rec["incidence"]["incidence_id"] in bfp_incidences
        ]
        print(
            f"{args.mode} restricted to {len(records)} incidences with BFP-NR "
            f"(scope=bfp-sibling)",
            flush=True,
        )
    else:
        records = all_records
        if args.mode in {"exact", "fp"}:
            print(
                f"{args.mode} screening every OM on {len(records)} incidences "
                f"(scope=all)",
                flush=True,
            )

    exact_kwargs = {
        "max_algebraic_degree": args.max_algebraic_degree,
        "max_fmm_branch_cost": args.fmm_branch_cost,
        "fmm_random_specializations": args.fmm_random_specializations,
        "use_groebner": not args.no_groebner,
        "groebner_max_solutions": args.groebner_max_solutions,
    }

    mode_flag = "a" if args.resume and args.output.exists() else "w"
    status_counts: Counter = Counter()
    statuses_by_incidence: dict[str, dict] = defaultdict(dict)
    known_fp_rows: dict[str, list] = {}
    total_oms = sum(len(rec.get("oriented_matroids", [])) for rec in records)
    done_count = 0
    t_all = time.time()

    with args.output.open(mode_flag) as out:
        for rec in records:
            iid = rec["incidence"]["incidence_id"]
            words = list(rec.get("oriented_matroids", []))
            members_of: dict[str, tuple[str, ...]] = {}
            for comp in rec.get("passage_components", []):
                members = tuple(comp["members"])
                for word in members:
                    members_of[word] = members

            def component_has_status(word: str, status: str) -> bool:
                for member in members_of.get(word, (word,)):
                    prior_row = done.get((iid, member))
                    if prior_row and prior_row.get("status") == status:
                        return True
                return False

            for index, word in enumerate(words):
                key = (iid, word)
                prior = done.get(key)
                wrote = False
                # Exact/bfp: reuse already-nonrealizable from prior BFP.
                if (
                    prior is not None
                    and prior.get("status") == "nonrealizable"
                    and args.mode in {"exact", "bfp"}
                ):
                    row = thin_screen_row(
                        {
                            **prior,
                            "component_id": component_id_for(rec, word),
                        }
                    )
                elif (
                    prior is not None
                    and args.mode == "exact"
                    and prior.get("status") in {"realizable", "unknown"}
                    and prior.get("method") != "bfp_only_pass"
                ):
                    row = thin_screen_row(prior)
                elif (
                    args.mode in {"exact", "fp"}
                    and args.scope == "bfp-sibling"
                    and component_has_status(
                        word,
                        "fp_realizable" if args.mode == "fp" else "realizable",
                    )
                ):
                    skip_status = (
                        "fp_realizable" if args.mode == "fp" else "realizable"
                    )
                    row = thin_screen_row(
                        {
                            "incidence_id": iid,
                            "chirotope": word,
                            "component_id": component_id_for(rec, word),
                            "status": "unknown",
                            "method": f"skipped_component_has_{skip_status}",
                        }
                    )
                    write_jsonl_row(out, row)
                    wrote = True
                    done[key] = row
                elif prior is not None and args.mode == "fp" and prior.get(
                    "status"
                ) in {"nonrealizable", "fp_realizable"}:
                    row = thin_screen_row(prior)
                else:
                    if args.mode == "bfp":
                        result = classify_bfp(word)
                    elif args.mode == "exact":
                        result = classify_exact(
                            word,
                            attempts=args.attempts,
                            seed=args.seed + index,
                            **exact_kwargs,
                        )
                    else:
                        result = classify_fp(
                            word,
                            [w for w in words if w != word],
                            known_fp_rows=known_fp_rows,
                            attempts=args.attempts,
                            seed=args.seed + index,
                            tol=args.tol,
                            try_sibling=not args.no_sibling_rescue,
                        )
                    row = thin_screen_row(
                        {
                            "incidence_id": iid,
                            "chirotope": word,
                            "component_id": component_id_for(rec, word),
                            **result,
                        }
                    )
                    write_jsonl_row(out, row)
                    wrote = True
                    done[key] = row
                if not wrote:
                    # Include prior rows so one screen file is self-contained.
                    write_jsonl_row(out, row)
                    done[key] = row
                statuses_by_incidence[iid][word] = row
                status_counts[row["status"]] += 1
                done_count += 1
                if done_count % 25 == 0 or row["status"] == "nonrealizable":
                    print(
                        f"[{done_count}/{total_oms}] {iid} -> {row['status']} "
                        f"({row.get('method')}) counts={dict(status_counts)}",
                        flush=True,
                    )

    full_statuses: dict[str, dict] = defaultdict(dict)
    for (iid, word), row in done.items():
        full_statuses[iid][word] = row
    hit_summary = summarize_hits(all_records, full_statuses, mode=args.mode)
    summary = {
        "mode": args.mode,
        "scope": args.scope if args.mode in {"exact", "fp"} else None,
        "incidences": len(all_records),
        "oriented_matroids": sum(
            len(r.get("oriented_matroids", [])) for r in all_records
        ),
        "screened_this_run": total_oms,
        "status_counts": dict(status_counts),
        **hit_summary,
        "elapsed_seconds": time.time() - t_all,
    }
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.summary:
        args.summary.write_text(text)
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

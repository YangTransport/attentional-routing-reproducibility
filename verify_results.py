# SPDX-License-Identifier: MIT
"""Compare plot-relevant columns with the archived manuscript results."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
GENERATED = ROOT / "Results" / "manuscript_data"
REFERENCE = ROOT / "reference_results"

FILES = {
    "tett_lambda_pc_data.csv": (["lambda", "p_c"], ["TETT"]),
    "tett_lambda_pc_data_sorted_case2.csv": (["lambda", "p_c"], ["TETT"]),
    "tett_lambda_pc_data_sorted_siouxfalls.csv": (
        ["lambda", "p_c"],
        ["TETT", "total_mbar"],
    ),
    "siouxfalls_ue_badprob_sweep.csv": (
        ["prob_bad", "lambda"],
        ["TETT", "total_attentional_cost"],
    ),
    "siouxfalls_ue_badprob_sweep_fine.csv": (
        ["prob_bad", "lambda"],
        ["TETT", "total_attentional_cost"],
    ),
    "siouxfalls_min_rev_toll_lambda_pc_grid.csv": (
        ["lambda", "p_c"],
        ["toll_revenue", "info_amount", "SO_TETT"],
    ),
    "siouxfalls_min_rev_toll_lambda_pc_grid_wide.csv": (
        ["lambda"],
        ["p0", "p02", "p04", "p06", "p08", "p1"],
    ),
    "siouxfalls_min_rev_attention_by_p.csv": (
        ["lambda", "p_c"],
        ["info_amount"],
    ),
    "siouxfalls_approx_v_toll_revenue_ue_p02_wide.csv": (
        ["vstar_relaxation"],
        ["rev_lam1", "rev_lam6", "tett_lam1", "tett_lam6"],
    ),
    "siouxfalls_approx_v_toll_revenue_ue_p08_wide.csv": (
        ["vstar_relaxation"],
        ["rev_lam1", "rev_lam6", "tett_lam1", "tett_lam6"],
    ),
}


def read_indexed(path: Path, keys: list[str]) -> dict[tuple[float, ...], dict[str, str]]:
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    return {tuple(float(row[key]) for key in keys): row for row in rows}


def compare_file(
    name: str,
    keys: list[str],
    values: list[str],
    relative_tolerance: float,
    absolute_tolerance: float,
) -> list[str]:
    generated = read_indexed(GENERATED / name, keys)
    reference = read_indexed(REFERENCE / name, keys)
    problems: list[str] = []
    if set(generated) != set(reference):
        missing = sorted(set(reference) - set(generated))
        extra = sorted(set(generated) - set(reference))
        problems.append(f"row keys differ; missing={missing[:3]}, extra={extra[:3]}")
    for key in sorted(set(generated) & set(reference)):
        for column in values:
            observed = float(generated[key][column])
            expected = float(reference[key][column])
            if not math.isclose(
                observed,
                expected,
                rel_tol=relative_tolerance,
                abs_tol=absolute_tolerance,
            ):
                problems.append(
                    f"key={key}, {column}: generated={observed:.12g}, "
                    f"reference={expected:.12g}"
                )
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtol", type=float, default=5e-3)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    failures = 0
    for name, (keys, values) in FILES.items():
        generated_path = GENERATED / name
        reference_path = REFERENCE / name
        if not generated_path.exists() or not reference_path.exists():
            message = f"MISSING {name}"
            if args.allow_missing:
                print(message)
                continue
            print(message)
            failures += 1
            continue
        problems = compare_file(name, keys, values, args.rtol, args.atol)
        if problems:
            failures += 1
            print(f"FAIL {name}")
            for problem in problems[:10]:
                print(f"  {problem}")
        else:
            print(f"PASS {name}")

    if failures:
        raise SystemExit(f"{failures} result file(s) failed verification")
    print("All available result files passed verification.")


if __name__ == "__main__":
    main()

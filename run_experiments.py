# SPDX-License-Identifier: MIT
"""Run the numerical experiments reported in the manuscript.

Examples
--------
python run_experiments.py smoke
python run_experiments.py braess siouxfalls-equilibrium --prepare
python run_experiments.py all --lp-solver gurobi --prepare
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
RESULTS = ROOT / "Results"
REFERENCE = ROOT / "reference_results"

LAMBDA_GRID = "0,1,2,3,4,5,6,7,8,9,10,11,12,13"
PC_GRID = "0,0.2,0.4,0.8,1"
MIN_TOLL_LAMBDAS = "0,2,4,6,8,10"
MIN_TOLL_PC = "0,0.2,0.4,0.6,0.8,1"
RELAXATIONS = "1e-8,1e-6,1e-5,1e-4,1e-3,1e-2,5e-2"


def run(script: str, *arguments: str) -> None:
    command = [sys.executable, str(CODE / script), *arguments]
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def run_braess() -> None:
    for case in ("1", "2"):
        run(
            "TETT_Braess.py",
            "--case",
            case,
            "--lambdas",
            LAMBDA_GRID,
            "--p-c",
            PC_GRID,
        )
    run(
        "BraessSOTollCase1.py",
        "--output",
        "Results/braess_case1_so_toll.csv",
    )
    run(
        "BraessSOTollCase2.py",
        "--output",
        "Results/braess_case2_so_toll.csv",
    )


def run_siouxfalls_equilibrium() -> None:
    run(
        "TETT_SiouxFalls.py",
        "--lambdas",
        LAMBDA_GRID,
        "--p-c",
        PC_GRID,
    )


def run_siouxfalls_probability() -> None:
    common = (
        "--p-c",
        "0.2",
        "--lambdas",
        "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14",
    )
    run(
        "Sweep_SiouxFalls_UE_BadProb.py",
        *common,
        "--bad-probs",
        "0.1,0.2,0.3,0.4,0.5",
        "--output",
        "Results/siouxfalls_ue_badprob_sweep.csv",
    )
    run(
        "Sweep_SiouxFalls_UE_BadProb.py",
        *common,
        "--bad-probs",
        "0.1,0.12,0.14,0.16,0.18",
        "--output",
        "Results/siouxfalls_ue_badprob_sweep_fine.csv",
    )


def run_siouxfalls_minimal_toll(lp_solver: str) -> None:
    run(
        "SiouxFallsMinRevToll.py",
        "--lambdas",
        MIN_TOLL_LAMBDAS,
        "--p-c-values",
        MIN_TOLL_PC,
        "--so-cache",
        str(REFERENCE / "siouxfalls_so_bfw_tol1e-7.csv"),
        "--so-tolerance",
        "1e-7",
        "--lp-solver",
        lp_solver,
        "--output",
        "Results/siouxfalls_min_rev_toll_lambda_pc_grid.csv",
    )


def run_siouxfalls_relaxed_toll(lp_solver: str) -> None:
    # These slopes are the information-minimizing SO decomposition values
    # reported in the archived minimal-toll output.
    information_amounts = {"0.2": "365314.4775754232", "0.8": "66879.77238667198"}
    for pc, information_amount in information_amounts.items():
        pc_tag = pc.replace(".", "")
        for lambda_value in ("1", "6"):
            run(
                "SiouxFallsApproxVToll.py",
                "--lambda-value",
                lambda_value,
                "--p-c",
                pc,
                "--vstar-relaxations",
                RELAXATIONS,
                "--so-cache",
                str(REFERENCE / "siouxfalls_so_bfw_tol1e-7.csv"),
                "--fixed-info-amount",
                information_amount,
                "--lp-solver",
                lp_solver,
                "--output",
                f"Results/siouxfalls_relaxed_p{pc_tag}_lambda{lambda_value}.csv",
            )


def run_smoke() -> None:
    run(
        "BraessCase1.py",
        "--lambdas",
        "0",
        "--p-c",
        "0.2",
        "--max-iter",
        "20",
        "--tolerance",
        "1e-5",
        "--output",
        "Results/smoke_braess.csv",
    )
    run(
        "SiouxFalls.py",
        "--lambdas",
        "0",
        "--p-c",
        "0.2",
        "--max-iter",
        "2",
        "--tolerance",
        "1e-2",
        "--output",
        "Results/smoke_siouxfalls.csv",
    )


EXPERIMENTS = {
    "braess": run_braess,
    "siouxfalls-equilibrium": run_siouxfalls_equilibrium,
    "siouxfalls-probability": run_siouxfalls_probability,
}
FULL_EXPERIMENTS = [
    "braess",
    "siouxfalls-equilibrium",
    "siouxfalls-probability",
    "siouxfalls-minimal-toll",
    "siouxfalls-relaxed-toll",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiments",
        nargs="+",
        choices=["all", "smoke", *FULL_EXPERIMENTS],
        help="One or more experiment groups to run.",
    )
    parser.add_argument(
        "--lp-solver",
        choices=["gurobi", "highs", "auto", "legacy-ipm"],
        default="gurobi",
        help="LP backend for the two toll experiments (manuscript: gurobi).",
    )
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Create plot-ready CSV files after the requested runs.",
    )
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    selected = FULL_EXPERIMENTS if "all" in args.experiments else args.experiments
    for experiment in selected:
        if experiment == "smoke":
            run_smoke()
        elif experiment == "siouxfalls-minimal-toll":
            run_siouxfalls_minimal_toll(args.lp_solver)
        elif experiment == "siouxfalls-relaxed-toll":
            run_siouxfalls_relaxed_toll(args.lp_solver)
        else:
            EXPERIMENTS[experiment]()

    if args.prepare:
        command = [sys.executable, str(ROOT / "prepare_manuscript_data.py")]
        print("\n$ " + " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

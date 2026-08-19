# SPDX-License-Identifier: MIT
"""Approximate-V minimal-revenue toll experiments for Sioux Falls.

This script tests the effect of relaxing the second-stage inducibility constraint

    d^T rho - x_so^T tau >= Vstar

to

    d^T rho - x_so^T tau >= (1 - delta) Vstar,

where delta is provided by --vstar-relaxations.  The underlying solver function
in SiouxFallsMinRevToll.py uses the argument name objective_tol for this row;
here we expose it with the paper-facing name vstar_relaxation.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import SiouxFallsMinRevToll as base
from bfw_solver import solve_bfw_mtdosp
from braess_common import (
    build_all_links_two_state,
    read_tntp_net,
    read_tntp_trips,
    resolve_network_dir,
)
from mtdosp_solver import StochasticNetwork


NETWORK_NAME = "SiouxFalls"
DEFAULT_GUROBI_LICENSE = Path.home() / "gurobi.lic"


def read_cached_vstar(
    path: Path,
    lambda_value: float,
    p_c: float,
    *,
    so_result,
    prob_good: float,
    bad_capacity_multiplier: float,
    reference_lambda: float,
    vstar_variable_upper_bound: float,
) -> tuple[float, float] | None:
    """Return (Vstar, info_amount) from an existing result CSV when available."""
    if not path.exists():
        return None
    with path.open() as file:
        reader = csv.DictReader(file)
        for row in reader:
            required_metadata = (
                "prob_good",
                "bad_capacity_multiplier",
                "SO_TETT",
                "SO_relative_gap",
                "SO_iterations",
                "vstar_reference_lambda",
                "vstar_variable_upper_bound",
            )
            if any(not row.get(name) for name in required_metadata):
                continue
            if (
                abs(float(row["lambda"]) - lambda_value) <= 1e-12
                and abs(float(row["p_c"]) - p_c) <= 1e-12
                and str(row.get("success", "True")).lower() == "true"
                and abs(float(row["prob_good"]) - prob_good) <= 1e-12
                and abs(
                    float(row["bad_capacity_multiplier"])
                    - bad_capacity_multiplier
                ) <= 1e-12
                and abs(float(row["SO_TETT"]) - so_result.tett) <= 1e-5
                and abs(
                    float(row["SO_relative_gap"]) - so_result.relative_gap
                ) <= 1e-12
                and int(float(row["SO_iterations"])) == so_result.iterations
                and abs(
                    float(row["vstar_reference_lambda"]) - reference_lambda
                ) <= 1e-12
                and abs(
                    float(row["vstar_variable_upper_bound"])
                    - vstar_variable_upper_bound
                ) <= max(1e-6, 1e-12 * vstar_variable_upper_bound)
            ):
                return float(row["V_star"]), float(row.get("info_amount", "nan"))
    return None


def compute_vstar(
    *,
    state_links,
    od_pairs,
    so_result,
    lambda_value: float,
    p_c: float,
    reference_lambda: float,
    cg_max_iter: int,
    vstar_violation_tols: list[float],
    lp_feasibility_tol: float,
    lp_solver: str,
    mtdosp_tolerance: float,
    variable_upper_bound: float,
) -> tuple[float, float, base._DualCGState | None]:
    """Compute Vstar(lambda) by solving one first-stage Vstar problem."""
    if lambda_value == 0.0 or p_c >= 1.0 - 1e-12:
        t_so = base.link_times_at_flows(state_links, so_result.link_flows)
        so_tett = float(t_so @ so_result.link_flows)
        return so_tett, 0.0, None

    if reference_lambda <= 0.0:
        reference_lambda = lambda_value

    t_so = base.link_times_at_flows(state_links, so_result.link_flows)
    so_tett = float(t_so @ so_result.link_flows)
    last_message = ""
    for tol in vstar_violation_tols:
        print(f"Computing Vstar at reference lambda={reference_lambda:g}, tol={tol:g}", flush=True)
        first_stage = base._solve_first_stage_dual_objective(
            state_links,
            od_pairs,
            so_result.link_flows,
            lambda_value=reference_lambda,
            p_c=p_c,
            max_rounds=cg_max_iter,
            violation_tol=tol,
            lp_feasibility_tol=lp_feasibility_tol,
            lp_solver=lp_solver,
            mtdosp_tolerance=mtdosp_tolerance,
            variable_upper_bound=variable_upper_bound,
        )
        if first_stage.success:
            info_amount = max(0.0, (first_stage.dual_objective - so_tett) / reference_lambda)
            return (
                so_tett + lambda_value * info_amount,
                info_amount,
                first_stage.constraint_state,
            )
        last_message = first_stage.message
        print(f"  Vstar failed at tol={tol:g}: {last_message}", flush=True)

    raise RuntimeError(f"Failed to compute Vstar: {last_message}")


def write_rows(path: Path, rows: list[dict[str, float | str | bool | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "lambda",
        "p_c",
        "vstar_relaxation",
        "V_star",
        "V_required",
        "info_amount",
        "toll_revenue",
        "ue_TETT",
        "ue_relative_gap",
        "ue_iterations",
        "ue_objective",
        "success",
        "message",
        "n_constraints",
        "n_iterations",
        "runtime_sec",
        "prob_good",
        "bad_capacity_multiplier",
        "SO_TETT",
        "SO_relative_gap",
        "SO_iterations",
        "vstar_reference_lambda",
        "vstar_variable_upper_bound",
        "revenue_variable_upper_bound",
    ]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test minimal toll revenue under relaxed second-stage Vstar constraints."
    )
    parser.add_argument("--network-dir", default=None)
    parser.add_argument("--prob-good", type=float, default=0.9)
    parser.add_argument("--bad-capacity-multiplier", type=float, default=0.5)
    parser.add_argument("--lambda-value", type=float, default=1.0)
    parser.add_argument("--p-c", type=float, default=0.5)
    parser.add_argument(
        "--vstar-relaxations",
        default="1e-10,1e-8,1e-6,1e-5,1e-4,1e-3,1e-2,5e-2",
        help="Comma-separated relative relaxations delta for V_required=(1-delta)Vstar.",
    )
    parser.add_argument("--so-cache", default="Results/siouxfalls_so_bfw_tol1e-7.csv")
    parser.add_argument("--so-tolerance", type=float, default=1e-7)
    parser.add_argument(
        "--vstar-csv",
        default="",
        help=(
            "Optional compatible CSV used to read Vstar/info_amount. The default "
            "is empty so stale Vstar values are never reused implicitly."
        ),
    )
    parser.add_argument("--force-compute-vstar", action="store_true")
    parser.add_argument(
        "--fixed-info-amount",
        type=float,
        default=None,
        help=(
            "Reuse a previously validated SO information amount instead of "
            "re-solving the reference-lambda Vstar problem."
        ),
    )
    parser.add_argument("--vstar-reference-lambda", type=float, default=None)
    parser.add_argument("--vstar-violation-tols", default="1e-10,1e-9,1e-8,1e-7,1e-6")
    parser.add_argument("--cg-max-iter", type=int, default=200)
    parser.add_argument("--violation-tol", type=float, default=1e-8)
    parser.add_argument("--ue-max-iter", type=int, default=500)
    parser.add_argument("--ue-tolerance", type=float, default=1e-8)
    parser.add_argument("--lp-feasibility-tol", type=float, default=1e-10)
    parser.add_argument(
        "--lp-solver",
        choices=["auto", "gurobi", "highs", "legacy-ipm"],
        default="gurobi",
    )
    parser.add_argument("--mtdosp-tolerance", type=float, default=1e-12)
    parser.add_argument("--dual-variable-upper-bound", type=float, default=1e6)
    parser.add_argument(
        "--vstar-dual-variable-upper-bound",
        type=float,
        default=None,
        help="Optional separate box bound for the reference-lambda Vstar solve.",
    )
    parser.add_argument("--gurobi-license", default=str(DEFAULT_GUROBI_LICENSE))
    parser.add_argument(
        "--output",
        default="Results/siouxfalls_approx_v_toll_lambda1_pc05.csv",
    )
    args = parser.parse_args()

    gurobi_license_path = Path(args.gurobi_license).expanduser()
    if "GRB_LICENSE_FILE" not in os.environ and gurobi_license_path.exists():
        os.environ["GRB_LICENSE_FILE"] = str(gurobi_license_path)

    network_dir = resolve_network_dir(args.network_dir, NETWORK_NAME)
    raw_links, _ = read_tntp_net(network_dir / "SiouxFalls_net.tntp")
    od_pairs = read_tntp_trips(network_dir / "SiouxFalls_trips.tntp")
    state_links = build_all_links_two_state(
        raw_links,
        prob_good=args.prob_good,
        bad_capacity_multiplier=args.bad_capacity_multiplier,
    )
    network = StochasticNetwork(state_links)

    so_cache = Path(args.so_cache)
    so_result = base.read_so_cache(
        so_cache,
        state_links,
        expected_prob_good=args.prob_good,
        expected_bad_capacity_multiplier=args.bad_capacity_multiplier,
        max_relative_gap=args.so_tolerance,
    )
    if so_result is None:
        raise RuntimeError(f"SO cache not found or incompatible: {so_cache}")

    relaxations = base.parse_float_grid(args.vstar_relaxations)
    vstar_reference_lambda = (
        args.vstar_reference_lambda
        if args.vstar_reference_lambda is not None
        else 1.0
    )
    if args.dual_variable_upper_bound <= 0.0:
        raise ValueError("--dual-variable-upper-bound must be positive.")
    vstar_variable_upper_bound = (
        args.vstar_dual_variable_upper_bound
        if args.vstar_dual_variable_upper_bound is not None
        else args.dual_variable_upper_bound
        * max(1.0, abs(vstar_reference_lambda))
    )
    if vstar_variable_upper_bound <= 0.0:
        raise ValueError("--vstar-dual-variable-upper-bound must be positive.")

    cached = None
    if not args.force_compute_vstar and args.vstar_csv.strip():
        cached = read_cached_vstar(
            Path(args.vstar_csv),
            args.lambda_value,
            args.p_c,
            so_result=so_result,
            prob_good=args.prob_good,
            bad_capacity_multiplier=args.bad_capacity_multiplier,
            reference_lambda=vstar_reference_lambda,
            vstar_variable_upper_bound=vstar_variable_upper_bound,
        )

    if args.fixed_info_amount is not None:
        if args.fixed_info_amount < 0.0:
            raise ValueError("--fixed-info-amount must be nonnegative.")
        t_so = base.link_times_at_flows(state_links, so_result.link_flows)
        so_tett = float(t_so @ so_result.link_flows)
        info_amount = float(args.fixed_info_amount)
        vstar = so_tett + args.lambda_value * info_amount
        constraint_pool = None
        print(
            f"Reusing validated info_amount={info_amount:.10g}",
            flush=True,
        )
    elif cached is not None:
        vstar, info_amount = cached
        constraint_pool = None
        print(
            f"Read Vstar={vstar:.10g}, info_amount={info_amount:.10g} "
            f"from {Path(args.vstar_csv).resolve()}",
            flush=True,
        )
    else:
        vstar, info_amount, constraint_pool = compute_vstar(
            state_links=state_links,
            od_pairs=od_pairs,
            so_result=so_result,
            lambda_value=args.lambda_value,
            p_c=args.p_c,
            reference_lambda=vstar_reference_lambda,
            cg_max_iter=args.cg_max_iter,
            vstar_violation_tols=base.parse_float_grid(args.vstar_violation_tols),
            lp_feasibility_tol=args.lp_feasibility_tol,
            lp_solver=args.lp_solver,
            mtdosp_tolerance=args.mtdosp_tolerance,
            variable_upper_bound=vstar_variable_upper_bound,
        )

    print(
        f"Network={NETWORK_NAME}, lambda={args.lambda_value:g}, p_c={args.p_c:g}, "
        f"Vstar={vstar:.10g}, info_amount={info_amount:.10g}",
        flush=True,
    )

    rows: list[dict[str, float | str | bool | int]] = []
    output_path = Path(args.output)
    relaxation_constraint_pool = constraint_pool
    relaxation_constraint_lambda = (
        vstar_reference_lambda if constraint_pool is not None else None
    )
    for delta in relaxations:
        if delta < 0.0:
            raise ValueError("Vstar relaxation must be nonnegative.")
        t0 = time.perf_counter()
        print(
            f"\nSolving delta={delta:g}: "
            f"reference Vstar estimate={vstar:.10g}",
            flush=True,
        )
        result = base.solve_minimal_revenue_toll(
            state_links,
            od_pairs,
            so_result,
            lambda_value=args.lambda_value,
            p_c=args.p_c,
            network=network,
            max_iter=args.cg_max_iter,
            violation_tol=args.violation_tol,
            objective_tol=delta,
            lp_feasibility_tol=args.lp_feasibility_tol,
            lp_solver=args.lp_solver,
            mtdosp_tolerance=args.mtdosp_tolerance,
            fixed_dual_objective=None,
            solve_dual_before_fixed=True,
            initial_constraint_state=relaxation_constraint_pool,
            initial_constraint_lambda=relaxation_constraint_lambda,
            info_amount=info_amount,
            variable_upper_bound=(
                args.dual_variable_upper_bound * max(1.0, abs(args.lambda_value))
            ),
        )
        same_lambda_vstar = result.V_star
        if result.success and result.constraint_state is not None:
            relaxation_constraint_pool = result.constraint_state
            relaxation_constraint_lambda = args.lambda_value
        v_required = (
            same_lambda_vstar
            - delta * max(1.0, abs(same_lambda_vstar))
        )
        if result.success:
            ue_result = solve_bfw_mtdosp(
                state_links,
                od_pairs,
                lambda_value=args.lambda_value,
                p_c=args.p_c,
                tolls=result.tolls,
                max_iter=args.ue_max_iter,
                tolerance=args.ue_tolerance,
            )
            ue_tett = base._compute_tett(state_links, ue_result.x)
        else:
            ue_result = None
            ue_tett = float("nan")
        elapsed = time.perf_counter() - t0
        rows.append(
            {
                "lambda": args.lambda_value,
                "p_c": args.p_c,
                "vstar_relaxation": delta,
                "V_star": same_lambda_vstar,
                "V_required": v_required,
                "info_amount": info_amount,
                "toll_revenue": result.toll_revenue,
                "ue_TETT": ue_tett,
                "ue_relative_gap": (
                    ue_result.relative_gap if ue_result is not None else float("nan")
                ),
                "ue_iterations": ue_result.iterations if ue_result is not None else 0,
                "ue_objective": (
                    ue_result.objective if ue_result is not None else float("nan")
                ),
                "success": result.success,
                "message": result.message,
                "n_constraints": result.n_constraints,
                "n_iterations": result.n_iterations,
                "runtime_sec": elapsed,
                "prob_good": args.prob_good,
                "bad_capacity_multiplier": args.bad_capacity_multiplier,
                "SO_TETT": so_result.tett,
                "SO_relative_gap": so_result.relative_gap,
                "SO_iterations": so_result.iterations,
                "vstar_reference_lambda": vstar_reference_lambda,
                "vstar_variable_upper_bound": vstar_variable_upper_bound,
                "revenue_variable_upper_bound": (
                    args.dual_variable_upper_bound
                    * max(1.0, abs(args.lambda_value))
                ),
            }
        )
        write_rows(output_path, rows)
        print(
            f"delta={delta:g}  rev={result.toll_revenue:.10g}  "
            f"UE_TETT={ue_tett:.10g}  "
            f"UE_gap={ue_result.relative_gap if ue_result is not None else float('nan'):.2e}  "
            f"ok={result.success}  iters={result.n_iterations}  "
            f"constrs={result.n_constraints}  ({elapsed:.1f}s)",
            flush=True,
        )

    print(f"\nResults written to: {output_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT
"""Minimal-revenue anonymous toll solver for SiouxFalls (constraint generation).

Algorithm outline (Section 4, Algorithm 3 in the paper):

For each OD pair k and user type (AV / RV), let π*_k be the SO-consistent routing
policy (found via MTD-OSP at marginal social costs MSC(x^SO)).  The minimal-revenue
anonymous toll LP (variables: τ ≥ 0) is:

    Minimize   τ^T x^SO

    Subject to (AV, ∀ k, ∀ candidate policy π for AV):
        (flow_{π*_k,AV} - flow_{π,AV})^T τ  ≤  cost_{π,AV} − cost_{π*_k,AV}

    Subject to (RV, ∀ k, ∀ candidate policy π for RV):
        (flow_{π*_k,RV} - flow_{π,RV})^T τ  ≤  (cost_{π,RV}+λ·mbar_{π}) − (cost_{π*_k,RV}+λ·mbar_{π*_k})

    τ ≥ 0

where flow_{π,k} is the unit-demand link-flow vector for OD k under policy π,
costs are evaluated at SO link times t^SO, and π*_k is initialised from the
MSC-optimal routes (so that π*_k produces x^SO when followed by all users).

Constraints are generated lazily (Algorithm 3):
  – Initialise with SO-consistent policies (MTD-OSP at MSC(x^SO)).
  – Each CG iteration: solve restricted LP, find violated constraints by running
    MTD-OSP at (t^SO + τ̄) for each destination, add violated rows.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize_scalar

from braess_common import (
    ODPair,
    StateLink,
    build_all_links_two_state,
    read_tntp_net,
    read_tntp_trips,
    resolve_network_dir,
)
from mtdosp_solver import (
    MTDPolicy,
    StochasticNetwork,
    batch_load_policy_demands,
    load_policy_node_demands,
    solve_mtd_osp,
)
NETWORK_NAME = "SiouxFalls"
DEFAULT_GUROBI_LICENSE = Path.home() / "gurobi.lic"


# ---------------------------------------------------------------------------
# SO solver (inlined from SiouxFallsToll.py)
# ---------------------------------------------------------------------------

@dataclass
class SiouxFallsSOResult:
    link_flows: np.ndarray
    tett: float
    success: bool
    message: str
    relative_gap: float
    iterations: int


def _compute_tett(state_links: list[StateLink], link_flows: np.ndarray) -> float:
    return float(
        sum(flow * link.time(flow) for link, flow in zip(state_links, link_flows))
    )


def marginal_social_costs(
    state_links: list[StateLink],
    link_flows: np.ndarray,
) -> np.ndarray:
    return np.array(
        [
            link.time(flow) + flow * link.derivative(flow)
            for link, flow in zip(state_links, link_flows)
        ],
        dtype=float,
    )


def solve_siouxfalls_so(
    state_links: list[StateLink],
    od_pairs: list[ODPair],
    max_iter: int,
    tolerance: float,
    network: StochasticNetwork | None = None,
    progress_every: int = 0,
) -> SiouxFallsSOResult:
    from mtdosp_solver import mtdosp_assignment  # local import to avoid circular
    from bfw_solver import bfw_auxiliary
    if network is None:
        network = StochasticNetwork(state_links)
    n = len(state_links)

    free_flow_time = np.array([link.free_flow_time for link in state_links], dtype=float)
    b = np.array([link.b for link in state_links], dtype=float)
    power = np.array([link.power for link in state_links], dtype=float)
    capacity = np.array([link.capacity for link in state_links], dtype=float)
    positive_capacity = capacity > 0.0

    def fw_direction(social_costs: np.ndarray) -> np.ndarray:
        grad = np.r_[social_costs, np.zeros(n, dtype=float)]
        q_fw, _, _ = mtdosp_assignment(
            state_links, od_pairs, grad,
            lambda_value=0.0, p_c=1.0, network=network,
        )
        return q_fw[:n]

    def social_hessian_diag(x: np.ndarray) -> np.ndarray:
        hdiag = np.zeros(n, dtype=float)
        valid = positive_capacity & ((x > 0.0) | (power >= 1.0))
        if np.any(valid):
            hdiag[valid] = (
                free_flow_time[valid]
                * b[valid]
                * power[valid]
                * (power[valid] + 1.0)
                * np.power(x[valid] / capacity[valid], power[valid] - 1.0)
                / capacity[valid]
            )
        return hdiag

    zero_costs = marginal_social_costs(state_links, np.zeros(n, dtype=float))
    x = fw_direction(zero_costs)
    current_obj = _compute_tett(state_links, x)
    relative_gap = float("inf")
    x_bfw_prev = x.copy()
    x_bfw_prev2 = x.copy()
    d_bfw_prev = np.zeros_like(x)
    d_bfw_prev2 = np.zeros_like(x)
    alpha_prev = 0.0
    best_lower_bound = -np.inf

    for iteration in range(1, max_iter + 1):
        social_costs = marginal_social_costs(state_links, x)
        x_fw = fw_direction(social_costs)
        best_lower_bound = max(
            best_lower_bound,
            current_obj + float(np.dot(social_costs, x_fw - x)),
        )
        if np.isfinite(best_lower_bound) and abs(best_lower_bound) > 1e-12:
            relative_gap = max(0.0, (current_obj - best_lower_bound) / abs(best_lower_bound))
        else:
            fw_gap = float(np.dot(social_costs, x - x_fw))
            relative_gap = fw_gap / max(1.0, abs(current_obj))
        if progress_every > 0 and (
            iteration == 1 or iteration % progress_every == 0
        ):
            print(
                f"  [SO {iteration}] TETT={current_obj:.10g}  "
                f"gap={relative_gap:.3e}",
                flush=True,
            )
        if relative_gap <= tolerance:
            return SiouxFallsSOResult(
                link_flows=x, tett=current_obj, success=True,
                message="BFW SO solved with marginal social costs",
                relative_gap=relative_gap, iterations=iteration,
            )

        hdiag = social_hessian_diag(x)
        x_bfw, direction, _, _ = bfw_auxiliary(
            x,
            x_fw,
            x_bfw_prev,
            x_bfw_prev2,
            d_bfw_prev,
            d_bfw_prev2,
            alpha_prev,
            hdiag,
            iteration,
        )
        ls = minimize_scalar(
            lambda alpha: _compute_tett(state_links, x + alpha * direction),
            bounds=(0.0, 1.0), method="bounded",
            options={"xatol": 1e-12, "maxiter": 200},
        )
        alpha = float(ls.x)
        x = x + alpha * direction
        x[x < 1e-12] = 0.0
        current_obj = _compute_tett(state_links, x)
        x_bfw_prev2 = x_bfw_prev
        x_bfw_prev = x_bfw
        d_bfw_prev2 = d_bfw_prev
        d_bfw_prev = direction
        alpha_prev = alpha

    return SiouxFallsSOResult(
        link_flows=x, tett=current_obj, success=False,
        message="BFW SO reached max_iter before tolerance",
        relative_gap=relative_gap, iterations=max_iter,
    )


def read_so_cache(
    path: Path,
    state_links: list[StateLink],
    *,
    expected_prob_good: float | None = None,
    expected_bad_capacity_multiplier: float | None = None,
    max_relative_gap: float | None = None,
) -> SiouxFallsSOResult | None:
    if not path.exists():
        return None
    with path.open() as file:
        reader = csv.DictReader(file)
        try:
            row = next(reader)
        except StopIteration:
            return None

    flow_columns = [f"x_{link.key}" for link in state_links]
    if not all(column in row for column in flow_columns):
        return None

    if expected_prob_good is not None:
        cached = row.get("prob_good")
        if cached is None or not np.isclose(
            float(cached), expected_prob_good, rtol=0.0, atol=1e-12
        ):
            return None
    if expected_bad_capacity_multiplier is not None:
        cached = row.get("bad_capacity_multiplier")
        if cached is None or not np.isclose(
            float(cached), expected_bad_capacity_multiplier, rtol=0.0, atol=1e-12
        ):
            return None

    link_flows = np.array([float(row[column]) for column in flow_columns], dtype=float)
    if not np.all(np.isfinite(link_flows)) or np.any(link_flows < -1e-10):
        return None
    recomputed_tett = _compute_tett(state_links, link_flows)
    cached_tett = float(row.get("TETT") or recomputed_tett)
    if not np.isclose(cached_tett, recomputed_tett, rtol=1e-10, atol=1e-5):
        return None
    tett = recomputed_tett
    success = str(row.get("success", "True")).lower() == "true"
    message = row.get("message", "Read from SO cache")
    relative_gap = float(row.get("relative_gap") or 0.0)
    if not np.isfinite(relative_gap):
        return None
    if max_relative_gap is not None and relative_gap > max_relative_gap:
        return None
    iterations = int(float(row.get("iterations") or 0))
    return SiouxFallsSOResult(
        link_flows=link_flows,
        tett=tett,
        success=success,
        message=message,
        relative_gap=relative_gap,
        iterations=iterations,
    )


def write_so_cache(
    path: Path,
    state_links: list[StateLink],
    result: SiouxFallsSOResult,
    prob_good: float,
    bad_capacity_multiplier: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        header = [
            "prob_good",
            "bad_capacity_multiplier",
            "TETT",
            "success",
            "message",
            "relative_gap",
            "iterations",
        ]
        header += [f"x_{link.key}" for link in state_links]
        writer.writerow(header)
        row: list[float | str | bool | int] = [
            prob_good,
            bad_capacity_multiplier,
            result.tett,
            result.success,
            result.message,
            result.relative_gap,
            result.iterations,
        ]
        row += list(result.link_flows)
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class MinRevTollResult:
    lambda_value: float
    p_c: float
    toll_revenue: float
    tolls: np.ndarray          # shape (n_links,)
    V_star: float
    info_amount: float
    n_constraints: int
    n_iterations: int
    success: bool
    message: str
    constraint_state: _DualCGState | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def link_times_at_flows(
    state_links: list[StateLink],
    link_flows: np.ndarray,
) -> np.ndarray:
    return np.array(
        [link.time(flow) for link, flow in zip(state_links, link_flows)],
        dtype=float,
    )


def _od_by_destination(
    od_pairs: list[ODPair],
) -> dict[int, list[tuple[int, ODPair]]]:
    """Group (od_index, od) by destination."""
    result: dict[int, list[tuple[int, ODPair]]] = defaultdict(list)
    for k, od in enumerate(od_pairs):
        result[od.destination].append((k, od))
    return result


def _load_unit_flow(
    network: StochasticNetwork,
    policy: MTDPolicy,
    origin: int,
    include_mbar: bool,
) -> tuple[np.ndarray, float]:
    """Load 1 unit of demand from origin under policy; return (flow_vec, mbar_sum)."""
    node_demands = np.zeros(len(network.nodes), dtype=float)
    node_demands[network.node_to_pos[origin]] = 1.0
    flow_vec, mbar = load_policy_node_demands(
        network, policy, node_demands, include_information_flow=include_mbar
    )
    return flow_vec, float(mbar.sum())


# ---------------------------------------------------------------------------
# Old-code-style dual LP with constraint generation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Commodity:
    origin: int
    destination: int
    user_type: str
    demand: float


@dataclass
class _DualCGState:
    a_ub: np.ndarray
    b_ub: np.ndarray
    generated_active: set[tuple[int, bytes]] = field(default_factory=set)
    row_keys: list[tuple[int, bytes]] = field(default_factory=list)


@dataclass
class _DualMinRevResult:
    tolls: np.ndarray
    revenue: float
    dual_objective: float
    success: bool
    message: str
    dual_rounds: int
    revenue_rounds: int
    constraints: int
    constraint_state: _DualCGState | None = None


@dataclass
class _FirstStageDualResult:
    dual_objective: float
    success: bool
    message: str
    dual_rounds: int
    constraints: int
    constraint_state: _DualCGState | None = None


def _build_commodities(od_pairs: list[ODPair], p_c: float) -> list[_Commodity]:
    commodities: list[_Commodity] = []
    for od in od_pairs:
        av_demand = p_c * od.demand
        rv_demand = (1.0 - p_c) * od.demand
        if av_demand > 1e-10:
            commodities.append(_Commodity(od.origin, od.destination, "AV", av_demand))
        if rv_demand > 1e-10:
            commodities.append(_Commodity(od.origin, od.destination, "RV", rv_demand))
    return commodities


def _policy_signature(flow_vec: np.ndarray, mbar_sum: float) -> bytes:
    active = np.flatnonzero(flow_vec > 1e-12)
    return (
        active.astype(np.int32).tobytes()
        + np.round(flow_vec[active], 12).astype(np.float64).tobytes()
        + np.array([round(mbar_sum, 12)], dtype=np.float64).tobytes()
    )


def _append_rows(
    state: _DualCGState,
    rows: list[np.ndarray],
    rhs: list[float],
    keys: list[tuple[int, bytes]],
) -> None:
    if not rows:
        return
    new_a = np.vstack(rows)
    new_b = np.array(rhs, dtype=float)
    state.row_keys.extend(keys)
    state.generated_active.update(keys)
    if state.a_ub.size == 0:
        state.a_ub = new_a
        state.b_ub = new_b
    else:
        state.a_ub = np.vstack([state.a_ub, new_a])
        state.b_ub = np.r_[state.b_ub, new_b]


def _prune_active_constraints(
    state: _DualCGState,
    candidate: np.ndarray,
    slack_tol: float,
    keep_recent: int,
) -> int:
    """Drop inactive constraints to reduce LP size.

    Keep constraints that are tight (small slack) and keep the most recent rows.
    Dropped rows are allowed to be generated again in future rounds.
    """
    m = state.a_ub.shape[0]
    if m == 0:
        return 0

    lhs = state.a_ub @ candidate
    slack = state.b_ub - lhs
    tight = slack <= slack_tol

    recent = np.zeros(m, dtype=bool)
    if keep_recent > 0:
        recent[max(0, m - keep_recent):] = True

    keep = tight | recent
    if keep.all():
        return 0

    drop_idx = np.flatnonzero(~keep)
    for idx in drop_idx:
        state.generated_active.discard(state.row_keys[int(idx)])

    state.a_ub = state.a_ub[keep]
    state.b_ub = state.b_ub[keep]
    state.row_keys = [key for key, flag in zip(state.row_keys, keep) if flag]
    return int(drop_idx.size)


def _solve_lp_with_fallback(
    *,
    c: np.ndarray,
    A_ub: np.ndarray | None,
    b_ub: np.ndarray | None,
    bounds: list[tuple[float | None, float | None]],
    feasibility_tol: float = 1e-10,
    lp_solver: str = "auto",
) -> "linprog":  # type: ignore[return]
    """Solve LP robustly by retrying HiGHS variants and tolerances.

    Some large CG instances can trigger HiGHS status 15 (Unknown) due to
    numerical issues. Constraint rows are rescaled before they are passed to
    HiGHS, and both presolved and non-presolved HiGHS variants are retried
    before returning failure.
    """
    # HiGHS can return status 4 (``Not Set``) on the revenue master when its
    # objective coefficients are several orders of magnitude larger than the
    # row-scaled constraint coefficients.  Its objective has a distinctive
    # nonnegative, partly zero vector: zero on commodity utilities and x^SO on
    # tolls.  Scale only that objective.  Scaling the signed first-stage dual
    # objective would make HiGHS' absolute dual tolerance too loose in the
    # original units and can perturb V*.
    is_revenue_objective = bool(
        np.all(c >= 0.0) and np.any(c == 0.0) and np.any(c > 0.0)
    )
    max_objective_scale = max(1.0, float(np.max(np.abs(c))))
    objective_scale = max_objective_scale if is_revenue_objective else 1.0
    solver_c = c / objective_scale

    scaled_a_ub = A_ub
    scaled_b_ub = b_ub
    if A_ub is not None and b_ub is not None and A_ub.size > 0:
        row_scale = np.maximum.reduce(
            [
                np.max(np.abs(A_ub), axis=1),
                np.abs(b_ub),
                np.ones_like(b_ub),
            ]
        )
        scaled_a_ub = A_ub / row_scale[:, None]
        scaled_b_ub = b_ub / row_scale

    solver_a_ub = (
        sparse.csr_matrix(scaled_a_ub)
        if scaled_a_ub is not None
        else None
    )

    if lp_solver in {"auto", "gurobi"}:
        gurobi_result = _solve_lp_with_gurobi(
            c=solver_c,
            A_ub=solver_a_ub,
            b_ub=scaled_b_ub,
            bounds=bounds,
            feasibility_tol=feasibility_tol,
        )
        if gurobi_result.success:
            gurobi_result.fun = float(gurobi_result.fun * objective_scale)
            return gurobi_result
        if lp_solver == "gurobi":
            return gurobi_result

    methods = ["highs", "highs-ds", "highs-ipm"]
    strict_tol = max(feasibility_tol, 1e-10)
    medium_tol = max(strict_tol, 1e-9)
    loose_tol = max(strict_tol, 1e-8)
    option_candidates = [
        {
            "presolve": True,
            "primal_feasibility_tolerance": strict_tol,
            "dual_feasibility_tolerance": strict_tol,
            "ipm_optimality_tolerance": strict_tol,
        },
        {
            "presolve": True,
            "primal_feasibility_tolerance": medium_tol,
            "dual_feasibility_tolerance": medium_tol,
            "ipm_optimality_tolerance": medium_tol,
        },
        {
            "presolve": True,
            "primal_feasibility_tolerance": loose_tol,
            "dual_feasibility_tolerance": loose_tol,
            "ipm_optimality_tolerance": loose_tol,
        },
        {
            "presolve": False,
            "primal_feasibility_tolerance": loose_tol,
            "dual_feasibility_tolerance": loose_tol,
            "ipm_optimality_tolerance": loose_tol,
        },
        {
            "presolve": False,
            "primal_feasibility_tolerance": max(loose_tol, 1e-7),
            "dual_feasibility_tolerance": max(loose_tol, 1e-7),
            "ipm_optimality_tolerance": max(loose_tol, 1e-7),
        },
    ]

    objective_scales = [objective_scale]

    last_result = None
    for current_objective_scale in objective_scales:
        current_solver_c = c / current_objective_scale
        for method in methods:
            for options in option_candidates:
                res = linprog(
                    c=current_solver_c,
                    A_ub=solver_a_ub,
                    b_ub=scaled_b_ub,
                    bounds=bounds,
                    method=method,
                    options=options,
                )
                if res.success:
                    res.fun = float(res.fun * current_objective_scale)
                    return res
                last_result = res

    if lp_solver != "legacy-ipm":
        assert last_result is not None
        return last_result

    legacy_tol = max(loose_tol, 1e-8)
    legacy_objective_scale = objective_scales[-1]
    legacy_solver_c = c / legacy_objective_scale
    for legacy_tol_candidate in (legacy_tol, max(legacy_tol, 1e-7)):
        res = linprog(
            c=legacy_solver_c,
            A_ub=solver_a_ub,
            b_ub=scaled_b_ub,
            bounds=bounds,
            method="interior-point",
            options={
                "tol": legacy_tol_candidate,
                "maxiter": 2000,
                "presolve": True,
            },
        )
        if res.success:
            res.fun = float(res.fun * legacy_objective_scale)
            return res
        last_result = res

    assert last_result is not None
    return last_result


def _solve_lp_with_gurobi(
    *,
    c: np.ndarray,
    A_ub: np.ndarray | None,
    b_ub: np.ndarray | None,
    bounds: list[tuple[float | None, float | None]],
    feasibility_tol: float,
) -> SimpleNamespace:
    try:
        import gurobipy as gp
        from gurobipy import GRB
        from scipy import sparse
    except Exception as exc:
        return SimpleNamespace(
            success=False,
            x=np.full_like(c, np.nan),
            fun=float("nan"),
            message=f"Gurobi unavailable: {exc}",
        )

    try:
        model = gp.Model()
        model.Params.OutputFlag = 0
        model.Params.NumericFocus = 3
        model.Params.ScaleFlag = 2
        model.Params.Presolve = 2
        model.Params.Method = 1
        model.Params.FeasibilityTol = min(max(feasibility_tol, 1e-9), 1e-6)
        model.Params.OptimalityTol = min(max(feasibility_tol, 1e-9), 1e-6)

        lb = np.array(
            [-GRB.INFINITY if lower is None else float(lower) for lower, _ in bounds],
            dtype=float,
        )
        ub = np.array(
            [GRB.INFINITY if upper is None else float(upper) for _, upper in bounds],
            dtype=float,
        )
        variables = model.addMVar(shape=c.size, lb=lb, ub=ub, name="z")
        model.setObjective(c @ variables, GRB.MINIMIZE)
        if A_ub is not None and b_ub is not None and A_ub.size > 0:
            model.addMConstr(sparse.csr_matrix(A_ub), variables, "<", b_ub)
        model.optimize()

        if model.Status == GRB.OPTIMAL:
            solution = np.array(variables.X, dtype=float)
            return SimpleNamespace(
                success=True,
                x=solution,
                fun=float(c @ solution),
                message="Gurobi optimal",
            )
        return SimpleNamespace(
            success=False,
            x=np.full_like(c, np.nan),
            fun=float("nan"),
            message=f"Gurobi status {model.Status}",
        )
    except Exception as exc:
        return SimpleNamespace(
            success=False,
            x=np.full_like(c, np.nan),
            fun=float("nan"),
            message=f"Gurobi error: {exc}",
        )


def _generate_dual_constraints(
    network: StochasticNetwork,
    commodities: list[_Commodity],
    t_so: np.ndarray,
    tolls: np.ndarray,
    lambda_value: float,
    state: _DualCGState,
    mtdosp_tolerance: float = 1e-12,
) -> tuple[list[np.ndarray], list[float], list[tuple[int, bytes]]]:
    n_links = network.link_count
    n_commodities = len(commodities)
    variable_count = n_commodities + n_links
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    keys: list[tuple[int, bytes]] = []
    link_costs = t_so + tolls
    destinations = sorted({commodity.destination for commodity in commodities})

    policies: dict[tuple[int, str], MTDPolicy] = {}
    for destination in destinations:
        policies[(destination, "AV")] = solve_mtd_osp(
            network,
            destination,
            link_costs,
            attention_cost=0.0,
            user_type="AV",
            tolerance=mtdosp_tolerance,
        )
        policies[(destination, "RV")] = solve_mtd_osp(
            network,
            destination,
            link_costs,
            attention_cost=lambda_value,
            user_type="RV",
            tolerance=mtdosp_tolerance,
        )

    # Batch flow loading: group commodities by (destination, user_type) so each
    # policy's linear system is solved once for all origins together.
    from collections import defaultdict
    group: dict[tuple[int, str], list[tuple[int, _Commodity]]] = defaultdict(list)
    for commodity_index, commodity in enumerate(commodities):
        group[(commodity.destination, commodity.user_type)].append(
            (commodity_index, commodity)
        )

    # Pre-allocate result arrays indexed by commodity_index
    flow_vecs: dict[int, np.ndarray] = {}
    mbar_sums: dict[int, float] = {}

    for (dest, utype), members in group.items():
        policy = policies[(dest, utype)]
        include_mbar = utype == "RV"
        origins = [c.origin for _, c in members]
        flow_matrix, mbar_vec = batch_load_policy_demands(
            network, policy, origins, include_information_flow=include_mbar
        )
        for i, (commodity_index, _) in enumerate(members):
            flow_vecs[commodity_index] = flow_matrix[i]
            mbar_sums[commodity_index] = float(mbar_vec[i])

    for commodity_index, commodity in enumerate(commodities):
        flow_vec = flow_vecs[commodity_index]
        mbar_sum = mbar_sums[commodity_index]
        signature = _policy_signature(flow_vec, mbar_sum)
        key = (commodity_index, signature)
        if key in state.generated_active:
            continue
        row = np.zeros(variable_count, dtype=float)
        row[commodity_index] = 1.0
        row[-n_links:] = -flow_vec
        rows.append(row)
        rhs.append(float(flow_vec @ t_so + lambda_value * mbar_sum))
        keys.append(key)

    return rows, rhs, keys


def _violated_rows(
    candidate: np.ndarray,
    rows: list[np.ndarray],
    rhs: list[float],
    keys: list[tuple[int, bytes]],
    tolerance: float,
) -> tuple[list[np.ndarray], list[float], list[tuple[int, bytes]]]:
    if not rows:
        return [], [], []
    lhs = np.array([row @ candidate for row in rows], dtype=float)
    rhs_array = np.array(rhs, dtype=float)
    keep = lhs > rhs_array + tolerance
    return [row for row, flag in zip(rows, keep) if flag], [
        value for value, flag in zip(rhs, keep) if flag
    ], [key for key, flag in zip(keys, keep) if flag]


def _solve_first_stage_dual_objective(
    state_links: list[StateLink],
    od_pairs: list[ODPair],
    x_so: np.ndarray,
    lambda_value: float,
    p_c: float,
    max_rounds: int,
    violation_tol: float,
    lp_feasibility_tol: float = 1e-10,
    lp_solver: str = "auto",
    mtdosp_tolerance: float = 1e-12,
    variable_upper_bound: float = 1e6,
    prune_every: int = 0,
    prune_slack_tol: float = 1e-5,
    prune_keep_recent: int = 2500,
) -> _FirstStageDualResult:
    """Compute the first-stage dual optimum V* only.

    For fixed x^SO and p_c, the total RV information amount is independent of
    lambda.  The main loop uses this once-per-p_c result to build
    V*(lambda)=TETT^SO + lambda * info_amount without resolving this dual for
    every lambda.
    """
    network = StochasticNetwork(state_links)
    commodities = _build_commodities(od_pairs, p_c)
    n_links = network.link_count
    n_commodities = len(commodities)
    variable_count = n_commodities + n_links
    t_so = link_times_at_flows(state_links, x_so)
    demand_vec = np.array([commodity.demand for commodity in commodities], dtype=float)
    bounds = [(0.0, variable_upper_bound)] * variable_count

    state = _DualCGState(
        a_ub=np.empty((0, variable_count), dtype=float),
        b_ub=np.empty(0, dtype=float),
    )
    rows, rhs, keys = _generate_dual_constraints(
        network,
        commodities,
        t_so,
        np.zeros(n_links, dtype=float),
        lambda_value,
        state,
        mtdosp_tolerance=mtdosp_tolerance,
    )
    _append_rows(state, rows, rhs, keys)

    dual_c = np.r_[-demand_vec, x_so]
    dual_result = None
    for dual_round in range(1, max_rounds + 1):
        dual_result = _solve_lp_with_fallback(
            c=dual_c,
            A_ub=state.a_ub,
            b_ub=state.b_ub,
            bounds=bounds,
            feasibility_tol=lp_feasibility_tol,
            lp_solver=lp_solver,
        )
        if not dual_result.success:
            return _FirstStageDualResult(
                dual_objective=float("nan"),
                success=False,
                message=str(dual_result.message),
                dual_rounds=dual_round,
                constraints=state.a_ub.shape[0],
                constraint_state=state,
            )

        tolls = np.maximum(dual_result.x[-n_links:], 0.0)
        rows, rhs, keys = _generate_dual_constraints(
            network,
            commodities,
            t_so,
            tolls,
            lambda_value,
            state,
            mtdosp_tolerance=mtdosp_tolerance,
        )
        rows, rhs, keys = _violated_rows(dual_result.x, rows, rhs, keys, violation_tol)
        n_new = len(rows)
        print(
            f"    [vstar {dual_round}] constrs={state.a_ub.shape[0]}  "
            f"new={n_new}  obj={-dual_result.fun:.10g}",
            flush=True,
        )
        if not rows:
            return _FirstStageDualResult(
                dual_objective=float(-dual_result.fun),
                success=True,
                message=str(dual_result.message),
                dual_rounds=dual_round,
                constraints=state.a_ub.shape[0],
                constraint_state=state,
            )
        _append_rows(state, rows, rhs, keys)
        if prune_every > 0 and dual_round % prune_every == 0:
            _prune_active_constraints(
                state,
                dual_result.x,
                slack_tol=prune_slack_tol,
                keep_recent=prune_keep_recent,
            )

    return _FirstStageDualResult(
        dual_objective=float("nan"),
        success=False,
        message=f"V* CG reached max_rounds={max_rounds}",
        dual_rounds=max_rounds,
        constraints=state.a_ub.shape[0],
        constraint_state=state,
    )


def _solve_old_style_min_revenue_toll(
    state_links: list[StateLink],
    od_pairs: list[ODPair],
    x_so: np.ndarray,
    lambda_value: float,
    p_c: float,
    max_rounds: int,
    violation_tol: float,
    objective_tol: float = 1e-8,
    lp_feasibility_tol: float = 1e-10,
    lp_solver: str = "auto",
    mtdosp_tolerance: float = 1e-12,
    variable_upper_bound: float = 1e6,
    prune_every: int = 0,
    prune_slack_tol: float = 1e-5,
    prune_keep_recent: int = 2500,
    fixed_dual_objective: float | None = None,
    solve_dual_before_fixed: bool = False,
    initial_constraint_state: _DualCGState | None = None,
    initial_constraint_lambda: float | None = None,
    max_fixed_vstar_mismatch: float = 1e-7,
) -> _DualMinRevResult:
    network = StochasticNetwork(state_links)
    commodities = _build_commodities(od_pairs, p_c)
    n_links = network.link_count
    n_commodities = len(commodities)
    variable_count = n_commodities + n_links
    t_so = link_times_at_flows(state_links, x_so)
    demand_vec = np.array([commodity.demand for commodity in commodities], dtype=float)
    bounds = [(0.0, variable_upper_bound)] * variable_count

    if initial_constraint_state is None:
        state = _DualCGState(
            a_ub=np.empty((0, variable_count), dtype=float),
            b_ub=np.empty(0, dtype=float),
        )
    else:
        if initial_constraint_state.a_ub.shape[1] != variable_count:
            raise ValueError("Initial policy pool has an incompatible width.")
        if initial_constraint_lambda is None or initial_constraint_lambda <= 0.0:
            raise ValueError(
                "A positive initial_constraint_lambda is required with an "
                "initial policy pool."
            )
        initial_rows = np.array(initial_constraint_state.a_ub, copy=True)
        initial_flows = -initial_rows[:, -n_links:]
        initial_travel_costs = initial_flows @ t_so
        initial_information = (
            np.asarray(initial_constraint_state.b_ub) - initial_travel_costs
        ) / initial_constraint_lambda
        transformed_rhs = (
            initial_travel_costs + lambda_value * initial_information
        )
        state = _DualCGState(
            a_ub=initial_rows,
            b_ub=np.asarray(transformed_rhs, dtype=float),
            generated_active=set(initial_constraint_state.generated_active),
            row_keys=list(initial_constraint_state.row_keys),
        )
        print(
            f"    [dual seed] imported={state.a_ub.shape[0]} "
            f"from lambda={initial_constraint_lambda:g}",
            flush=True,
        )
    rows, rhs, keys = _generate_dual_constraints(
        network,
        commodities,
        t_so,
        np.zeros(n_links, dtype=float),
        lambda_value,
        state,
        mtdosp_tolerance=mtdosp_tolerance,
    )
    _append_rows(state, rows, rhs, keys)

    dual_c = np.r_[-demand_vec, x_so]
    dual_result = None
    dual_round = 0
    dual_objective: float
    effective_objective_tol = float(objective_tol)
    target_mismatch = 0.0
    max_adaptive_objective_tol = float(max_fixed_vstar_mismatch)
    if (
        fixed_dual_objective is not None
        and max_adaptive_objective_tol < objective_tol
    ):
        raise ValueError(
            "max_fixed_vstar_mismatch cannot be smaller than objective_tol."
        )

    def adjust_objective_tolerance(computed_objective: float) -> None:
        nonlocal effective_objective_tol, target_mismatch
        if fixed_dual_objective is None:
            return
        scale = max(1.0, abs(float(fixed_dual_objective)))
        required = max(
            0.0,
            (float(fixed_dual_objective) - computed_objective) / scale,
        )
        target_mismatch = required
        if required > max_adaptive_objective_tol:
            print(
                "    [dual target mismatch] "
                f"required={required:.3g} exceeds "
                f"limit={max_adaptive_objective_tol:.3g}",
                flush=True,
            )
            return
        adjusted = (
            objective_tol
            if required <= objective_tol
            else min(max_adaptive_objective_tol, required + 3e-8)
        )
        if adjusted > effective_objective_tol * (1.0 + 1e-12):
            effective_objective_tol = adjusted
            print(
                "    [dual target tolerance] "
                f"using={effective_objective_tol:.3g}  "
                f"required={required:.3g}",
                flush=True,
            )
    if fixed_dual_objective is None or solve_dual_before_fixed:
        for dual_round in range(1, max_rounds + 1):
            dual_result = _solve_lp_with_fallback(
                c=dual_c,
                A_ub=state.a_ub,
                b_ub=state.b_ub,
                bounds=bounds,
                feasibility_tol=lp_feasibility_tol,
                lp_solver=lp_solver,
            )
            if not dual_result.success:
                return _DualMinRevResult(
                    tolls=np.full(n_links, np.nan),
                    revenue=float("nan"),
                    dual_objective=float("nan"),
                    success=False,
                    message=str(dual_result.message),
                    dual_rounds=dual_round,
                    revenue_rounds=0,
                    constraints=state.a_ub.shape[0],
                )

            tolls = np.maximum(dual_result.x[-n_links:], 0.0)
            rows, rhs, keys = _generate_dual_constraints(
                network,
                commodities,
                t_so,
                tolls,
                lambda_value,
                state,
                mtdosp_tolerance=mtdosp_tolerance,
            )
            rows, rhs, keys = _violated_rows(dual_result.x, rows, rhs, keys, violation_tol)
            n_new = len(rows)
            print(
                f"    [dual {dual_round}] constrs={state.a_ub.shape[0]}  new={n_new}  obj={-dual_result.fun:.10g}",
                flush=True,
            )
            if not rows:
                break
            _append_rows(state, rows, rhs, keys)
            if prune_every > 0 and dual_round % prune_every == 0:
                _prune_active_constraints(
                    state,
                    dual_result.x,
                    slack_tol=prune_slack_tol,
                    keep_recent=prune_keep_recent,
                )
        else:
            return _DualMinRevResult(
                tolls=np.full(n_links, np.nan),
                revenue=float("nan"),
                dual_objective=float("nan"),
                success=False,
                message=f"Dual CG reached max_rounds={max_rounds}",
                dual_rounds=max_rounds,
                revenue_rounds=0,
                constraints=state.a_ub.shape[0],
            )

        assert dual_result is not None
        computed_dual_objective = float(-dual_result.fun)
        dual_objective = (
            computed_dual_objective
            if fixed_dual_objective is None
            else float(fixed_dual_objective)
        )
        if fixed_dual_objective is not None:
            adjust_objective_tolerance(computed_dual_objective)
            print(
                "    [dual target] "
                f"computed={computed_dual_objective:.10g}  "
                f"fixed={dual_objective:.10g}",
                flush=True,
            )
            if target_mismatch > max_adaptive_objective_tol:
                return _DualMinRevResult(
                    tolls=np.full(n_links, np.nan),
                    revenue=float("nan"),
                    dual_objective=dual_objective,
                    success=False,
                    message=(
                        "Same-lambda dual objective is inconsistent with the "
                        "fixed analytic V*: relative gap "
                        f"{target_mismatch:.3g} exceeds "
                        f"{max_adaptive_objective_tol:.3g}."
                    ),
                    dual_rounds=dual_round,
                    revenue_rounds=0,
                    constraints=state.a_ub.shape[0],
                )
    else:
        dual_objective = float(fixed_dual_objective)
        print(
            f"    [dual cached] constrs={state.a_ub.shape[0]}  obj={dual_objective:.10g}",
            flush=True,
        )
    revenue_c = np.r_[np.zeros(n_commodities, dtype=float), x_so]
    optimality_row = np.r_[-demand_vec, x_so]

    revenue_result = None
    for revenue_round in range(1, max_rounds + 1):
        optimality_rhs = (
            -dual_objective
            + effective_objective_tol * max(1.0, abs(dual_objective))
        )
        a_ub = np.vstack([state.a_ub, optimality_row])
        b_ub = np.r_[state.b_ub, optimality_rhs]
        revenue_result = _solve_lp_with_fallback(
            c=revenue_c,
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=bounds,
            feasibility_tol=lp_feasibility_tol,
            lp_solver=lp_solver,
        )
        if not revenue_result.success:
            return _DualMinRevResult(
                tolls=np.full(n_links, np.nan),
                revenue=float("nan"),
                dual_objective=dual_objective,
                success=False,
                message=str(revenue_result.message),
                dual_rounds=dual_round,
                revenue_rounds=revenue_round,
                constraints=state.a_ub.shape[0],
            )

        tolls = np.maximum(revenue_result.x[-n_links:], 0.0)
        rows, rhs, keys = _generate_dual_constraints(
            network,
            commodities,
            t_so,
            tolls,
            lambda_value,
            state,
            mtdosp_tolerance=mtdosp_tolerance,
        )
        rows, rhs, keys = _violated_rows(
            revenue_result.x, rows, rhs, keys, violation_tol
        )
        n_new = len(rows)
        print(
            f"    [rev  {revenue_round}] constrs={state.a_ub.shape[0]}  new={n_new}  rev={x_so @ np.maximum(revenue_result.x[-n_links:], 0.0):.6g}",
            flush=True,
        )
        if not rows:
            return _DualMinRevResult(
                tolls=tolls,
                revenue=float(x_so @ tolls),
                dual_objective=dual_objective,
                success=True,
                message=str(revenue_result.message),
                dual_rounds=dual_round,
                revenue_rounds=revenue_round,
                constraints=state.a_ub.shape[0],
                constraint_state=state,
            )
        _append_rows(state, rows, rhs, keys)

        # Revenue-stage separation can add valid constraints that were inactive
        # at the first-stage optimum. Re-optimize V* on the enlarged shared
        # constraint pool even when the initial V* came from a cache. Otherwise
        # a tiny inconsistency between independently generated masters can make
        # the next revenue LP numerically infeasible.
        while dual_round < max_rounds:
            dual_round += 1
            dual_result = _solve_lp_with_fallback(
                c=dual_c,
                A_ub=state.a_ub,
                b_ub=state.b_ub,
                bounds=bounds,
                feasibility_tol=lp_feasibility_tol,
                lp_solver=lp_solver,
            )
            if not dual_result.success:
                return _DualMinRevResult(
                    tolls=np.full(n_links, np.nan),
                    revenue=float("nan"),
                    dual_objective=dual_objective,
                    success=False,
                    message=str(dual_result.message),
                    dual_rounds=dual_round,
                    revenue_rounds=revenue_round,
                    constraints=state.a_ub.shape[0],
                )

            dual_tolls = np.maximum(dual_result.x[-n_links:], 0.0)
            dual_rows, dual_rhs, dual_keys = _generate_dual_constraints(
                network,
                commodities,
                t_so,
                dual_tolls,
                lambda_value,
                state,
                mtdosp_tolerance=mtdosp_tolerance,
            )
            dual_rows, dual_rhs, dual_keys = _violated_rows(
                dual_result.x, dual_rows, dual_rhs, dual_keys, violation_tol
            )
            n_new_dual = len(dual_rows)
            print(
                f"    [dual {dual_round}] constrs={state.a_ub.shape[0]}  new={n_new_dual}  obj={-dual_result.fun:.10g}",
                flush=True,
            )
            computed_dual_objective = float(-dual_result.fun)
            if fixed_dual_objective is None:
                dual_objective = computed_dual_objective
            else:
                dual_objective = float(fixed_dual_objective)
                adjust_objective_tolerance(computed_dual_objective)
                if target_mismatch > max_adaptive_objective_tol:
                    return _DualMinRevResult(
                        tolls=np.full(n_links, np.nan),
                        revenue=float("nan"),
                        dual_objective=dual_objective,
                        success=False,
                        message=(
                            "Revenue-stage policy rows expose a fixed-V* "
                            "mismatch: relative gap "
                            f"{target_mismatch:.3g} exceeds "
                            f"{max_adaptive_objective_tol:.3g}."
                        ),
                        dual_rounds=dual_round,
                        revenue_rounds=revenue_round,
                        constraints=state.a_ub.shape[0],
                    )
            if not dual_rows:
                break
            _append_rows(state, dual_rows, dual_rhs, dual_keys)
            if prune_every > 0 and dual_round % prune_every == 0:
                _prune_active_constraints(
                    state,
                    dual_result.x,
                    slack_tol=prune_slack_tol,
                    keep_recent=prune_keep_recent,
                )
        else:
            return _DualMinRevResult(
                tolls=np.full(n_links, np.nan),
                revenue=float("nan"),
                dual_objective=dual_objective,
                success=False,
                message=f"Dual CG reached max_rounds={max_rounds}",
                dual_rounds=max_rounds,
                revenue_rounds=revenue_round,
                constraints=state.a_ub.shape[0],
            )

        if prune_every > 0 and revenue_round % prune_every == 0:
            _prune_active_constraints(
                state,
                revenue_result.x,
                slack_tol=prune_slack_tol,
                keep_recent=prune_keep_recent,
            )

    assert revenue_result is not None
    tolls = np.maximum(revenue_result.x[-n_links:], 0.0)
    return _DualMinRevResult(
        tolls=tolls,
        revenue=float(x_so @ tolls),
        dual_objective=dual_objective,
        success=False,
        message=f"Revenue CG reached max_rounds={max_rounds}",
        dual_rounds=dual_round,
        revenue_rounds=max_rounds,
        constraints=state.a_ub.shape[0],
    )


# ---------------------------------------------------------------------------
# LP (variables: τ only)
# ---------------------------------------------------------------------------

class _TollLP:
    """Incremental LP: min τ^T x^SO, subject to τ ≥ 0 and equilibrium constraints.

    Each constraint has the form:
        (flow_used - flow_candidate)^T τ ≤ (base_cost_candidate - base_cost_used)
    where base costs are at t^SO (without toll).
    """

    def __init__(self, n: int, x_so: np.ndarray) -> None:
        self.n = n
        self.x_so = x_so
        self.bounds = [(0.0, None)] * n
        self._a_ub_rows: list[np.ndarray] = []
        self._b_ub: list[float] = []

    def add_constraint(
        self,
        flow_used: np.ndarray,
        flow_candidate: np.ndarray,
        base_cost_used: float,
        base_cost_candidate: float,
    ) -> None:
        row = flow_used - flow_candidate
        rhs = base_cost_candidate - base_cost_used
        self._a_ub_rows.append(row)
        self._b_ub.append(float(rhs))

    def solve(self) -> "linprog":  # type: ignore[return]
        A_ub = np.vstack(self._a_ub_rows) if self._a_ub_rows else None
        b_ub = np.array(self._b_ub) if self._b_ub else None
        return _solve_lp_with_fallback(
            c=self.x_so,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=self.bounds,
        )

    @property
    def n_constraints(self) -> int:
        return len(self._a_ub_rows)


# ---------------------------------------------------------------------------
# Per-OD policy tracking
# ---------------------------------------------------------------------------

@dataclass
class _PolicyEntry:
    """Tracks the 'best known policy' for one OD pair and user type."""
    flow_vec: np.ndarray        # unit-demand flow vector at t^SO (base)
    base_cost: float            # cost at t^SO (no toll), for AV: travel, for RV: travel+λ·mbar
    mbar_sum: float             # RV information usage (0 for AV)


def _build_initial_policies(
    od_pairs: list[ODPair],
    network: StochasticNetwork,
    state_links: list[StateLink],
    x_so: np.ndarray,
    t_so: np.ndarray,
    lambda_value: float,
    p_c: float,
    by_dest: dict[int, list[tuple[int, ODPair]]],
) -> tuple[list[_PolicyEntry | None], list[_PolicyEntry | None]]:
    """Build initial SO-consistent policies via MTD-OSP at MSC(x^SO).

    π*_k is the policy that produces x^SO when followed by all users.  It is
    found by running MTD-OSP at marginal social costs, mirroring what the
    Frank-Wolfe SO solver uses as its descent direction.

    Returns (av_entries, rv_entries), one entry per OD pair index.
    Entries are None if the user type has zero population share.
    """
    msc = marginal_social_costs(state_links, x_so)   # MSC(x^SO)

    K = len(od_pairs)
    av_entries: list[_PolicyEntry | None] = [None] * K
    rv_entries: list[_PolicyEntry | None] = [None] * K

    # AV: SO-consistent policy = shortest path under MSC (λ=0, no attention cost)
    if p_c > 0.0:
        for dest, dest_ods in by_dest.items():
            av_pol = solve_mtd_osp(network, dest, msc, 0.0, "AV")
            for k, od in dest_ods:
                fv, _ = _load_unit_flow(network, av_pol, od.origin, include_mbar=False)
                av_entries[k] = _PolicyEntry(
                    flow_vec=fv,
                    base_cost=float(fv @ t_so),
                    mbar_sum=0.0,
                )

    # RV: SO-consistent policy = MTD-OSP under MSC with λ (RVs minimise travel + λ·mbar)
    if p_c < 1.0:
        for dest, dest_ods in by_dest.items():
            rv_pol = solve_mtd_osp(network, dest, msc, lambda_value, "RV")
            for k, od in dest_ods:
                fv, ms = _load_unit_flow(network, rv_pol, od.origin, include_mbar=True)
                rv_entries[k] = _PolicyEntry(
                    flow_vec=fv,
                    base_cost=float(fv @ t_so),
                    mbar_sum=ms,
                )

    return av_entries, rv_entries


# ---------------------------------------------------------------------------
# Separation oracle
# ---------------------------------------------------------------------------

def _separation_step(
    lp: _TollLP,
    od_pairs: list[ODPair],
    network: StochasticNetwork,
    by_dest: dict[int, list[tuple[int, ODPair]]],
    t_so: np.ndarray,
    tau_bar: np.ndarray,
    av_entries: list[_PolicyEntry | None],
    rv_entries: list[_PolicyEntry | None],
    lambda_value: float,
    p_c: float,
    violation_tol: float,
) -> int:
    """Find violated constraints and add them to the LP.

    Also updates av_entries / rv_entries in-place when a better policy is found
    (so subsequent iterations start from a better base).

    Returns number of new constraints added.
    """
    toll_plus_time = t_so + tau_bar
    new_count = 0

    for dest, dest_ods in by_dest.items():
        # ---- AV ----
        if p_c > 0.0:
            av_pol = solve_mtd_osp(network, dest, toll_plus_time, 0.0, "AV")
            for k, od in dest_ods:
                assert av_entries[k] is not None
                orig_pos = network.node_to_pos[od.origin]
                # Compute candidate flow vector first (needed for both cost and constraint)
                fv_cand, _ = _load_unit_flow(network, av_pol, od.origin, False)
                # Cost of candidate policy at t^SO + tau_bar  =  fv_cand @ toll_plus_time
                cost_candidate_total = float(fv_cand @ toll_plus_time)
                # Cost of current "used" policy at t^SO + tau_bar
                cost_used_total = (
                    av_entries[k].base_cost + float(av_entries[k].flow_vec @ tau_bar)
                )
                if cost_candidate_total < cost_used_total - violation_tol:
                    # base cost of candidate at t^SO (without toll)
                    base_cost_cand = float(fv_cand @ t_so)
                    lp.add_constraint(
                        flow_used=av_entries[k].flow_vec,
                        flow_candidate=fv_cand,
                        base_cost_used=av_entries[k].base_cost,
                        base_cost_candidate=base_cost_cand,
                    )
                    new_count += 1

        # ---- RV ----
        if p_c < 1.0:
            rv_pol = solve_mtd_osp(network, dest, toll_plus_time, lambda_value, "RV")
            for k, od in dest_ods:
                assert rv_entries[k] is not None
                orig_pos = network.node_to_pos[od.origin]
                fv_cand, ms_cand = _load_unit_flow(network, rv_pol, od.origin, True)
                # Generalized cost of candidate at t^SO + tau_bar: travel + λ*mbar
                cost_candidate_total = float(fv_cand @ toll_plus_time) + lambda_value * ms_cand
                # Generalized cost of current "used" policy at t^SO + tau_bar
                cost_used_total = (
                    rv_entries[k].base_cost
                    + float(rv_entries[k].flow_vec @ tau_bar)
                    + lambda_value * rv_entries[k].mbar_sum
                )
                if cost_candidate_total < cost_used_total - violation_tol:
                    base_cost_cand = float(fv_cand @ t_so)
                    lp.add_constraint(
                        flow_used=rv_entries[k].flow_vec,
                        flow_candidate=fv_cand,
                        base_cost_used=(
                            rv_entries[k].base_cost
                            + lambda_value * rv_entries[k].mbar_sum
                        ),
                        base_cost_candidate=base_cost_cand + lambda_value * ms_cand,
                    )
                    new_count += 1

    return new_count


# ---------------------------------------------------------------------------
# Main solver
# ---------------------------------------------------------------------------

def solve_minimal_revenue_toll(
    state_links: list[StateLink],
    od_pairs: list[ODPair],
    so_result: SiouxFallsSOResult,
    lambda_value: float,
    p_c: float,
    network: StochasticNetwork | None = None,
    max_iter: int = 200,
    violation_tol: float = 1e-8,
    objective_tol: float = 1e-8,
    lp_feasibility_tol: float = 1e-10,
    lp_solver: str = "auto",
    mtdosp_tolerance: float = 1e-12,
    prune_every: int = 0,
    prune_slack_tol: float = 1e-5,
    prune_keep_recent: int = 2500,
    fixed_dual_objective: float | None = None,
    solve_dual_before_fixed: bool = False,
    initial_constraint_state: _DualCGState | None = None,
    initial_constraint_lambda: float | None = None,
    max_fixed_vstar_mismatch: float = 1e-7,
    info_amount: float = float("nan"),
    variable_upper_bound: float = 1e6,
) -> MinRevTollResult:
    dual_result = _solve_old_style_min_revenue_toll(
        state_links,
        od_pairs,
        so_result.link_flows,
        lambda_value=lambda_value,
        p_c=p_c,
        max_rounds=max_iter,
        violation_tol=violation_tol,
        objective_tol=objective_tol,
        lp_feasibility_tol=lp_feasibility_tol,
        lp_solver=lp_solver,
        mtdosp_tolerance=mtdosp_tolerance,
        prune_every=prune_every,
        prune_slack_tol=prune_slack_tol,
        prune_keep_recent=prune_keep_recent,
        fixed_dual_objective=fixed_dual_objective,
        solve_dual_before_fixed=solve_dual_before_fixed,
        initial_constraint_state=initial_constraint_state,
        initial_constraint_lambda=initial_constraint_lambda,
        max_fixed_vstar_mismatch=max_fixed_vstar_mismatch,
        variable_upper_bound=variable_upper_bound,
    )
    return MinRevTollResult(
        lambda_value=lambda_value,
        p_c=p_c,
        toll_revenue=dual_result.revenue,
        tolls=dual_result.tolls,
        V_star=dual_result.dual_objective,
        info_amount=info_amount,
        n_constraints=dual_result.constraints,
        n_iterations=dual_result.dual_rounds + dual_result.revenue_rounds,
        success=dual_result.success,
        message=dual_result.message,
        constraint_state=dual_result.constraint_state,
    )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_toll_results(
    path: Path,
    state_links: list[StateLink],
    rows: list[MinRevTollResult],
    *,
    so_result: SiouxFallsSOResult,
    prob_good: float,
    bad_capacity_multiplier: float,
    vstar_reference_lambda: float,
    vstar_variable_upper_bound: float,
    base_variable_upper_bound: float,
    fixed_revenue_variable_upper_bound: float | None,
    max_fixed_vstar_mismatch: float,
    vstar_mode: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        header = [
            "lambda", "p_c",
            "toll_revenue", "V_star", "info_amount",
            "success", "message",
            "n_constraints", "n_iterations",
            "prob_good", "bad_capacity_multiplier",
            "SO_TETT", "SO_relative_gap", "SO_iterations",
            "vstar_reference_lambda", "vstar_variable_upper_bound",
            "revenue_variable_upper_bound",
            "max_fixed_vstar_mismatch",
            "vstar_mode",
        ]
        header += [f"tau_{link.key}" for link in state_links]
        writer.writerow(header)

        for r in rows:
            row: list = [
                r.lambda_value, r.p_c,
                r.toll_revenue, r.V_star, r.info_amount,
                r.success, r.message,
                r.n_constraints, r.n_iterations,
                prob_good, bad_capacity_multiplier,
                so_result.tett, so_result.relative_gap, so_result.iterations,
                vstar_reference_lambda,
                vstar_variable_upper_bound,
                (
                    fixed_revenue_variable_upper_bound
                    if fixed_revenue_variable_upper_bound is not None
                    else base_variable_upper_bound
                    * max(1.0, abs(r.lambda_value))
                ),
                max_fixed_vstar_mismatch,
                vstar_mode,
            ]
            row += list(r.tolls)
            writer.writerow(row)


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def parse_float_grid(text: str) -> list[float]:
    """Parse comma-separated values and inclusive ranges.

    Examples:
        "0,0.2,1" -> [0.0, 0.2, 1.0]
        "0:14" -> [0.0, 1.0, ..., 14.0]
        "0:1:0.2" -> [0.0, 0.2, ..., 1.0]
    """
    values: list[float] = []
    for item in text.split(","):
        token = item.strip()
        if not token:
            continue
        if ":" not in token:
            values.append(float(token))
            continue

        parts = [float(part.strip()) for part in token.split(":")]
        if len(parts) == 2:
            start, stop = parts
            step = 1.0 if stop >= start else -1.0
        elif len(parts) == 3:
            start, stop, step = parts
        else:
            raise ValueError(f"Invalid range specification: {token}")
        if step == 0.0:
            raise ValueError(f"Range step cannot be zero: {token}")
        if (stop - start) * step < 0.0:
            raise ValueError(f"Range step points away from stop: {token}")

        value = start
        epsilon = abs(step) * 1e-9
        if step > 0.0:
            while value <= stop + epsilon:
                values.append(round(value, 12))
                value += step
        else:
            while value >= stop - epsilon:
                values.append(round(value, 12))
                value += step

    if not values:
        raise ValueError("At least one value is required.")
    return values


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve minimal-revenue anonymous toll for SiouxFalls "
                    "using constraint generation (Section 4, Algorithm 3)."
    )
    parser.add_argument("--network-dir", default=None)
    parser.add_argument("--prob-good", type=float, default=0.9)
    parser.add_argument("--bad-capacity-multiplier", type=float, default=0.5)
    parser.add_argument(
        "--lambdas",
        default="0,0.2,0.4,0.6,0.8,1:10",
        help=(
            "Comma-separated λ values or inclusive ranges. "
            "Default: 0,0.2,0.4,0.6,0.8,1:10, i.e., "
            "0,0.2,0.4,0.6,0.8,1,2,...,10."
        ),
    )
    parser.add_argument(
        "--p-c-values",
        default="0,0.25,0.5,0.75,1",
        help="Comma-separated p_c values (default: 0,0.25,0.5,0.75,1)",
    )
    # SO solver options
    parser.add_argument("--so-max-iter", type=int, default=100000)
    parser.add_argument("--so-tolerance", type=float, default=1e-7)
    parser.add_argument("--so-progress-every", type=int, default=5000)
    parser.add_argument(
        "--so-cache",
        default="Results/siouxfalls_so_bfw_tol1e-7.csv",
        help="CSV cache for SO link flow. If it exists, SO solving is skipped.",
    )
    parser.add_argument(
        "--force-solve-so",
        action="store_true",
        help="Ignore --so-cache and recompute SO before overwriting the cache.",
    )
    # CG options
    parser.add_argument("--cg-max-iter", type=int, default=200)
    parser.add_argument("--violation-tol", type=float, default=1e-8)
    parser.add_argument(
        "--vstar-violation-tols",
        default="1e-10,1e-9,1e-8,1e-7,1e-6",
        help=(
            "Comma-separated first-stage V* violation tolerances to try in "
            "order. Default: 1e-10,1e-9,1e-8,1e-7,1e-6."
        ),
    )
    parser.add_argument(
        "--objective-tol",
        type=float,
        default=1e-6,
        help="Relative tolerance for keeping the first-stage dual optimum in the revenue LP.",
    )
    parser.add_argument(
        "--objective-tols",
        default="1e-10,1e-8,1e-7,1e-6",
        help=(
            "Comma-separated revenue-stage objective tolerances to try in "
            "order. Default: 1e-10,1e-8,1e-7,1e-6. If empty, use "
            "--objective-tol only."
        ),
    )
    parser.add_argument(
        "--lp-feasibility-tol",
        type=float,
        default=1e-10,
        help="HiGHS primal/dual feasibility tolerance for LP solves.",
    )
    parser.add_argument(
        "--lp-solver",
        choices=["auto", "gurobi", "highs", "legacy-ipm"],
        default="gurobi",
        help=(
            "LP backend for the toll LPs. Default: gurobi, which fails fast "
            "instead of silently falling back to HiGHS."
        ),
    )
    parser.add_argument(
        "--no-vstar-cache",
        action="store_true",
        help=(
            "Disable once-per-p_c V* reuse. By default, the script computes "
            "the total SO information amount once per p_c and uses the linear "
            "identity V*(lambda)=TETT_SO+lambda*info_amount."
        ),
    )
    parser.add_argument(
        "--warm-start-fixed-vstar",
        action="store_true",
        help=(
            "When reusing the analytic V*(lambda) slope, first solve the "
            "same-lambda dual constraint-generation problem and retain its "
            "policy rows before minimizing revenue. This is slower but avoids "
            "an inconsistent restricted master."
        ),
    )
    parser.add_argument(
        "--target-vstar-from-same-lambda",
        action="store_true",
        help=(
            "Use the converged same-lambda dual objective in the revenue LP, "
            "while still using the reference-lambda policy pool as a seed. "
            "This avoids relaxing inducibility to absorb a numerical gap "
            "between analytic and same-lambda V*."
        ),
    )
    parser.add_argument(
        "--fixed-info-amount",
        type=float,
        default=None,
        help=(
            "Reuse a previously validated SO information amount instead of "
            "re-solving the reference-lambda V* problem. This diagnostic "
            "shortcut requires exactly one p_c value."
        ),
    )
    parser.add_argument(
        "--vstar-reference-lambda",
        type=float,
        default=None,
        help=(
            "Reference lambda used to compute the once-per-p_c information "
            "amount. Default: 1, which avoids magnifying the stabilizing box "
            "bound when the requested lambda grid contains large values."
        ),
    )
    parser.add_argument(
        "--gurobi-license",
        default=str(DEFAULT_GUROBI_LICENSE),
        help=(
            "Path to gurobi.lic. If the file exists and GRB_LICENSE_FILE is not "
            "already set, the script sets GRB_LICENSE_FILE to this path."
        ),
    )
    parser.add_argument(
        "--mtdosp-tolerance",
        type=float,
        default=1e-12,
        help="Tolerance passed to MTD-OSP separation solves.",
    )
    parser.add_argument(
        "--dual-variable-upper-bound",
        type=float,
        default=1e6,
        help=(
            "Base box upper bound used to stabilize the restricted dual masters. "
            "The revenue-stage bound is multiplied by max(1, abs(lambda)). "
            "Default: 1e6. Results must be checked against a larger bound."
        ),
    )
    parser.add_argument(
        "--vstar-dual-variable-upper-bound",
        type=float,
        default=None,
        help=(
            "Optional separate upper bound for the reference-lambda V* solve. "
            "By default it uses --dual-variable-upper-bound times the reference "
            "lambda."
        ),
    )
    parser.add_argument(
        "--revenue-dual-variable-upper-bound",
        type=float,
        default=None,
        help=(
            "Optional fixed box bound for every target-lambda revenue solve. "
            "When omitted, --dual-variable-upper-bound is multiplied by "
            "max(1, abs(lambda))."
        ),
    )
    parser.add_argument(
        "--max-fixed-vstar-mismatch",
        type=float,
        default=1e-7,
        help=(
            "Largest relative numerical mismatch allowed between the "
            "same-lambda dual objective and analytic V*. Default: 1e-7."
        ),
    )
    parser.add_argument(
        "--cg-prune-every",
        type=int,
        default=0,
        help="If >0, drop inactive constraints every N CG rounds (default: off)",
    )
    parser.add_argument(
        "--cg-prune-slack-tol",
        type=float,
        default=1e-5,
        help="Drop rows whose slack is above this tolerance (default: 1e-5)",
    )
    parser.add_argument(
        "--cg-prune-keep-recent",
        type=int,
        default=2500,
        help="Always keep the most recent K constraints when pruning (default: 2500)",
    )
    parser.add_argument(
        "--output",
        default="Results/siouxfalls_min_rev_toll_lambda_pc_grid.csv",
    )
    args = parser.parse_args()

    start_time = time.perf_counter()

    lambda_values = parse_float_grid(args.lambdas)
    pc_values = parse_float_grid(args.p_c_values)
    vstar_violation_tols = parse_float_grid(args.vstar_violation_tols)
    objective_tols = (
        parse_float_grid(args.objective_tols)
        if args.objective_tols.strip()
        else [args.objective_tol]
    )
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
    if (
        args.revenue_dual_variable_upper_bound is not None
        and args.revenue_dual_variable_upper_bound <= 0.0
    ):
        raise ValueError("--revenue-dual-variable-upper-bound must be positive.")
    if args.max_fixed_vstar_mismatch <= 0.0:
        raise ValueError("--max-fixed-vstar-mismatch must be positive.")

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

    print(
        f"Network: {NETWORK_NAME} | state links: {len(state_links)} | "
        f"OD pairs: {len(od_pairs)} | prob_good={args.prob_good} | "
        f"bad_cap_mult={args.bad_capacity_multiplier}",
        flush=True,
    )
    print(
        f"Lambda grid: {lambda_values}\n"
        f"p_c grid: {pc_values}\n"
        f"V* reference λ: {vstar_reference_lambda}\n"
        f"V* violation tolerance ladder: {vstar_violation_tols}\n"
        f"Revenue objective tolerance ladder: {objective_tols}\n"
        f"LP solver: {args.lp_solver}\n"
        f"Base dual variable upper bound: {args.dual_variable_upper_bound:g}"
        + (
            f" | GRB_LICENSE_FILE={os.environ['GRB_LICENSE_FILE']}"
            if "GRB_LICENSE_FILE" in os.environ
            else ""
        ),
        flush=True,
    )

    network = StochasticNetwork(state_links)
    so_cache_path = Path(args.so_cache)
    so_result = None if args.force_solve_so else read_so_cache(
        so_cache_path,
        state_links,
        expected_prob_good=args.prob_good,
        expected_bad_capacity_multiplier=args.bad_capacity_multiplier,
        max_relative_gap=args.so_tolerance,
    )
    if so_result is None:
        print("Solving SO ...", flush=True)
        so_result = solve_siouxfalls_so(
            state_links, od_pairs,
            max_iter=args.so_max_iter,
            tolerance=args.so_tolerance,
            network=network,
            progress_every=args.so_progress_every,
        )
        if so_result.relative_gap > args.so_tolerance:
            raise RuntimeError(
                "SO solver did not meet the requested tolerance: "
                f"gap={so_result.relative_gap:.3e} > {args.so_tolerance:.3e}. "
                "Increase --so-max-iter before computing tolls."
            )
        write_so_cache(
            so_cache_path,
            state_links,
            so_result,
            prob_good=args.prob_good,
            bad_capacity_multiplier=args.bad_capacity_multiplier,
        )
        print(f"  SO cache written to: {so_cache_path.resolve()}", flush=True)
    else:
        print(f"Reading SO from cache: {so_cache_path.resolve()}", flush=True)
    print(
        f"  SO TETT={so_result.tett:.6g}  "
        f"gap={so_result.relative_gap:.2e}  "
        f"iters={so_result.iterations}",
        flush=True,
    )

    t_so_for_vstar = link_times_at_flows(state_links, so_result.link_flows)
    so_tett_value = float(t_so_for_vstar @ so_result.link_flows)
    info_amount_by_pc: dict[float, float] = {}
    constraint_pool_by_pc: dict[float, _DualCGState] = {}
    use_vstar_cache = not args.no_vstar_cache
    if use_vstar_cache:
        if vstar_reference_lambda <= 0.0:
            raise ValueError("--vstar-reference-lambda must be positive.")
        if args.fixed_info_amount is not None:
            if len(pc_values) != 1:
                raise ValueError(
                    "--fixed-info-amount requires exactly one --p-c-values entry."
                )
            if args.fixed_info_amount < 0.0:
                raise ValueError("--fixed-info-amount must be nonnegative.")
            info_amount_by_pc[pc_values[0]] = float(args.fixed_info_amount)
            print(
                "Reusing validated V* information slope: "
                f"p_c={pc_values[0]:g}, "
                f"info_amount={args.fixed_info_amount:.10g}",
                flush=True,
            )
        else:
            print(
                "Computing V* information slopes once per p_c "
                f"(reference λ={vstar_reference_lambda:g}) ...",
                flush=True,
            )
        need_positive_lambda = any(lam > 0.0 for lam in lambda_values)
        for pc in ([] if args.fixed_info_amount is not None else pc_values):
            if pc >= 1.0 - 1e-12 or not need_positive_lambda:
                info_amount_by_pc[pc] = 0.0
                print(f"  p_c={pc:g}: info_amount=0", flush=True)
                continue
            print(f"  p_c={pc:g}: solving first-stage V* once ...", flush=True)
            first_stage = None
            used_vstar_tol = None
            last_vstar_message = ""
            for vstar_tol in vstar_violation_tols:
                print(f"    trying V* violation_tol={vstar_tol:g}", flush=True)
                candidate = _solve_first_stage_dual_objective(
                    state_links,
                    od_pairs,
                    so_result.link_flows,
                    lambda_value=vstar_reference_lambda,
                    p_c=pc,
                    max_rounds=args.cg_max_iter,
                    violation_tol=vstar_tol,
                    lp_feasibility_tol=args.lp_feasibility_tol,
                    lp_solver=args.lp_solver,
                    mtdosp_tolerance=args.mtdosp_tolerance,
                    prune_every=args.cg_prune_every,
                    prune_slack_tol=args.cg_prune_slack_tol,
                    prune_keep_recent=args.cg_prune_keep_recent,
                    variable_upper_bound=(
                        vstar_variable_upper_bound
                    ),
                )
                if candidate.success:
                    first_stage = candidate
                    used_vstar_tol = vstar_tol
                    break
                last_vstar_message = candidate.message
                print(
                    f"    V* failed at violation_tol={vstar_tol:g}: "
                    f"{candidate.message}",
                    flush=True,
                )
            if first_stage is None:
                raise RuntimeError(
                    f"Failed to compute V* information amount for p_c={pc}: "
                    f"{last_vstar_message}"
                )
            info_amount = max(
                0.0,
                (first_stage.dual_objective - so_tett_value)
                / vstar_reference_lambda,
            )
            info_amount_by_pc[pc] = info_amount
            if first_stage.constraint_state is not None:
                constraint_pool_by_pc[pc] = first_stage.constraint_state
            print(
                f"  p_c={pc:g}: V*(ref)={first_stage.dual_objective:.10g}  "
                f"info_amount={info_amount:.10g}  "
                f"tol={used_vstar_tol:g}  "
                f"constrs={first_stage.constraints}",
                flush=True,
            )

    output_path = Path(args.output)
    results: list[MinRevTollResult] = []
    total_cases = len(lambda_values) * len(pc_values)
    case = 0
    for lam in lambda_values:
        for pc in pc_values:
            case += 1
            t0 = time.perf_counter()
            print(
                f"  [{case}/{total_cases}] λ={lam}  p_c={pc} ...",
                end=" ",
                flush=True,
            )
            fixed_vstar = None
            info_amount = float("nan")
            if use_vstar_cache:
                info_amount = info_amount_by_pc[pc]
                if not args.target_vstar_from_same_lambda:
                    fixed_vstar = so_tett_value + lam * info_amount
            res = None
            for obj_tol in objective_tols:
                print(f"\n    trying revenue objective_tol={obj_tol:g}", flush=True)
                candidate_result = solve_minimal_revenue_toll(
                    state_links, od_pairs, so_result,
                    lambda_value=lam,
                    p_c=pc,
                    network=network,
                    max_iter=args.cg_max_iter,
                    violation_tol=args.violation_tol,
                    objective_tol=obj_tol,
                    lp_feasibility_tol=args.lp_feasibility_tol,
                    lp_solver=args.lp_solver,
                    mtdosp_tolerance=args.mtdosp_tolerance,
                    prune_every=args.cg_prune_every,
                    prune_slack_tol=args.cg_prune_slack_tol,
                    prune_keep_recent=args.cg_prune_keep_recent,
                    fixed_dual_objective=fixed_vstar,
                    solve_dual_before_fixed=args.warm_start_fixed_vstar,
                    initial_constraint_state=constraint_pool_by_pc.get(pc),
                    initial_constraint_lambda=(
                        vstar_reference_lambda
                        if pc in constraint_pool_by_pc
                        else None
                    ),
                    max_fixed_vstar_mismatch=args.max_fixed_vstar_mismatch,
                    info_amount=info_amount,
                    variable_upper_bound=(
                        args.revenue_dual_variable_upper_bound
                        if args.revenue_dual_variable_upper_bound is not None
                        else args.dual_variable_upper_bound
                        * max(1.0, abs(lam))
                    ),
                )
                res = candidate_result
                if res.success:
                    break
                print(
                    f"    revenue failed at objective_tol={obj_tol:g}: "
                    f"{res.message}",
                    flush=True,
                )
            assert res is not None
            results.append(res)
            write_toll_results(
                output_path,
                state_links,
                results,
                so_result=so_result,
                prob_good=args.prob_good,
                bad_capacity_multiplier=args.bad_capacity_multiplier,
                vstar_reference_lambda=vstar_reference_lambda,
                vstar_variable_upper_bound=vstar_variable_upper_bound,
                base_variable_upper_bound=args.dual_variable_upper_bound,
                fixed_revenue_variable_upper_bound=(
                    args.revenue_dual_variable_upper_bound
                ),
                max_fixed_vstar_mismatch=args.max_fixed_vstar_mismatch,
                vstar_mode=(
                    "same_lambda"
                    if args.target_vstar_from_same_lambda
                    else "analytic_fixed"
                ),
            )
            print(
                f"rev={res.toll_revenue:.4g}  "
                f"iters={res.n_iterations}  "
                f"constrs={res.n_constraints}  "
                f"ok={res.success}  "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    print(
        f"\nResults written to: {output_path.resolve()}\n"
        f"Total runtime: {time.perf_counter()-start_time:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize_scalar

from braess_common import (
    Policy,
    StateLink,
    build_braess_policies,
    build_state_links,
    read_tntp_net,
    read_total_demand,
    resolve_network_dir,
)


NETWORK_NAME = "Braess-Example"


@dataclass
class BraessSOResult:
    policy_flows: np.ndarray
    link_flows: np.ndarray
    tett: float
    success: bool
    message: str
    relative_gap: float
    iterations: int


@dataclass
class AnonymousTollResult:
    tolls: np.ndarray
    revenue: float
    total_toll: float
    success: bool
    message: str
    av_policy_costs: np.ndarray
    rv_policy_costs: np.ndarray


def link_flows_from_policy_flows(
    policies: list[Policy],
    policy_flows: np.ndarray,
) -> np.ndarray:
    link_flows = np.zeros(policies[0].x.size, dtype=float)
    for flow, policy in zip(policy_flows, policies):
        link_flows += flow * policy.x
    return link_flows


def compute_tett(state_links: list[StateLink], link_flows: np.ndarray) -> float:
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


def solve_braess_so(
    state_links: list[StateLink],
    policies: list[Policy],
    total_demand: float,
    max_iter: int,
    tolerance: float,
) -> BraessSOResult:
    policy_matrix = np.vstack([policy.x for policy in policies])

    def objective(policy_flows: np.ndarray) -> float:
        link_flows = link_flows_from_policy_flows(policies, policy_flows)
        return compute_tett(state_links, link_flows)

    zero_link_flows = np.zeros(len(state_links), dtype=float)
    zero_policy_costs = policy_matrix @ marginal_social_costs(
        state_links,
        zero_link_flows,
    )
    policy_flows = np.zeros(len(policies), dtype=float)
    policy_flows[int(np.argmin(zero_policy_costs))] = total_demand
    objective_value = objective(policy_flows)
    relative_gap = float("inf")

    for iteration in range(1, max_iter + 1):
        link_flows = link_flows_from_policy_flows(policies, policy_flows)
        policy_costs = policy_matrix @ marginal_social_costs(state_links, link_flows)
        auxiliary = np.zeros(len(policies), dtype=float)
        auxiliary[int(np.argmin(policy_costs))] = total_demand
        direction = auxiliary - policy_flows
        fw_gap = float(policy_costs @ (policy_flows - auxiliary))
        relative_gap = fw_gap / max(1.0, abs(objective_value))
        if relative_gap <= tolerance:
            break

        line_search = minimize_scalar(
            lambda alpha: objective(policy_flows + alpha * direction),
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-14, "maxiter": 200},
        )
        step_size = float(line_search.x)
        policy_flows = policy_flows + step_size * direction
        objective_value = objective(policy_flows)

    link_flows = link_flows_from_policy_flows(policies, policy_flows)
    return BraessSOResult(
        policy_flows=policy_flows,
        link_flows=link_flows,
        tett=compute_tett(state_links, link_flows),
        success=relative_gap <= tolerance,
        message="Frank-Wolfe SO solved with marginal social costs",
        relative_gap=relative_gap,
        iterations=iteration,
    )


def policy_travel_costs(
    state_links: list[StateLink],
    policies: list[Policy],
    link_flows: np.ndarray,
) -> np.ndarray:
    link_times = np.array(
        [link.time(flow) for link, flow in zip(state_links, link_flows)],
        dtype=float,
    )
    return np.array([policy.x @ link_times for policy in policies], dtype=float)


def solve_minimal_revenue_anonymous_toll(
    state_links: list[StateLink],
    policies: list[Policy],
    so_result: BraessSOResult,
    lambda_value: float,
    p_c: float,
    flow_tolerance: float,
) -> AnonymousTollResult:
    policy_matrix = np.vstack([policy.x for policy in policies])
    travel_costs = policy_travel_costs(
        state_links,
        policies,
        so_result.link_flows,
    )
    attention_costs = np.array([policy.mbar.sum() for policy in policies], dtype=float)
    used_policy_indices = [
        index
        for index, flow in enumerate(so_result.policy_flows)
        if flow > flow_tolerance
    ]
    if not used_policy_indices:
        raise ValueError("No positive-flow SO policy found")

    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []

    def add_user_constraints(generalized_base_costs: np.ndarray) -> None:
        for used_index in used_policy_indices:
            for candidate_index in range(len(policies)):
                row = policy_matrix[used_index] - policy_matrix[candidate_index]
                rhs = (
                    generalized_base_costs[candidate_index]
                    - generalized_base_costs[used_index]
                )
                a_ub.append(row)
                b_ub.append(float(rhs))

    if p_c > flow_tolerance:
        add_user_constraints(travel_costs)
    if 1.0 - p_c > flow_tolerance:
        add_user_constraints(travel_costs + lambda_value * attention_costs)

    revenue_coefficients = so_result.link_flows.copy()
    bounds = [(0.0, None)] * len(state_links)
    first_stage = linprog(
        c=revenue_coefficients,
        A_ub=np.vstack(a_ub) if a_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        bounds=bounds,
        method="highs",
    )
    if not first_stage.success:
        return AnonymousTollResult(
            tolls=np.full(len(state_links), np.nan),
            revenue=float("nan"),
            total_toll=float("nan"),
            success=False,
            message=str(first_stage.message),
            av_policy_costs=np.full(len(policies), np.nan),
            rv_policy_costs=np.full(len(policies), np.nan),
        )

    revenue_limit = float(first_stage.fun) + 1e-9
    second_a_ub = list(a_ub)
    second_b_ub = list(b_ub)
    second_a_ub.append(revenue_coefficients)
    second_b_ub.append(revenue_limit)
    second_stage = linprog(
        c=np.ones(len(state_links), dtype=float),
        A_ub=np.vstack(second_a_ub),
        b_ub=np.array(second_b_ub),
        bounds=bounds,
        method="highs",
    )
    lp_result = second_stage if second_stage.success else first_stage
    tolls = np.maximum(lp_result.x, 0.0)
    toll_costs = policy_matrix @ tolls
    av_policy_costs = travel_costs + toll_costs
    rv_policy_costs = travel_costs + toll_costs + lambda_value * attention_costs
    return AnonymousTollResult(
        tolls=tolls,
        revenue=float(revenue_coefficients @ tolls),
        total_toll=float(np.sum(tolls)),
        success=bool(lp_result.success),
        message=str(lp_result.message),
        av_policy_costs=av_policy_costs,
        rv_policy_costs=rv_policy_costs,
    )


def write_so_result(
    path: Path,
    state_links: list[StateLink],
    policies: list[Policy],
    result: BraessSOResult,
    toll_result: AnonymousTollResult,
    lambda_value: float,
    p_c: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        header = [
            "lambda",
            "p_c",
            "TETT",
            "SO_relative_gap",
            "SO_iterations",
            "SO_success",
            "SO_message",
            "toll_revenue",
            "total_toll",
            "toll_success",
            "toll_message",
        ]
        header += [f"y_{policy.name}" for policy in policies]
        header += [f"x_{link.key}" for link in state_links]
        header += [f"tau_{link.key}" for link in state_links]
        header += [f"av_cost_{policy.name}" for policy in policies]
        header += [f"rv_cost_{policy.name}" for policy in policies]
        writer.writerow(header)

        row: list[float | str | bool] = [
            lambda_value,
            p_c,
            result.tett,
            result.relative_gap,
            result.iterations,
            result.success,
            result.message,
            toll_result.revenue,
            toll_result.total_toll,
            toll_result.success,
            toll_result.message,
        ]
        row += list(result.policy_flows)
        row += list(result.link_flows)
        row += list(toll_result.tolls)
        row += list(toll_result.av_policy_costs)
        row += list(toll_result.rv_policy_costs)
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve the Braess system-optimal flow before anonymous toll design."
    )
    parser.add_argument("--network-dir", default=None)
    parser.add_argument("--prob-34-state0", type=float, default=0.8)
    parser.add_argument("--state1-34-fftt", type=float, default=1000.0)
    parser.add_argument("--state1-34-b", type=float, default=1.0)
    parser.add_argument("--state1-34-power", type=float, default=1.0)
    parser.add_argument("--lambda-value", type=float, default=20.0)
    parser.add_argument("--p-c", type=float, default=0.5)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--flow-tolerance", type=float, default=1e-8)
    parser.add_argument("--output", default="Results/braess_case1_so_toll.csv")
    args = parser.parse_args()
    start_time = time.perf_counter()

    if not 0.0 <= args.prob_34_state0 <= 1.0:
        raise ValueError("--prob-34-state0 must be in [0, 1]")
    if not 0.0 <= args.p_c <= 1.0:
        raise ValueError("--p-c must be in [0, 1]")

    network_dir = resolve_network_dir(args.network_dir, NETWORK_NAME)
    raw_links, _ = read_tntp_net(network_dir / "Braess_net.tntp")
    total_demand = read_total_demand(network_dir / "Braess_trips.tntp")
    state_links = build_state_links(
        raw_links,
        prob_34_good=args.prob_34_state0,
        bad_fftt=args.state1_34_fftt,
        bad_b=args.state1_34_b,
        bad_power=args.state1_34_power,
    )
    policies = build_braess_policies(state_links, args.prob_34_state0)
    result = solve_braess_so(
        state_links,
        policies,
        total_demand,
        max_iter=args.max_iter,
        tolerance=args.tolerance,
    )
    toll_result = solve_minimal_revenue_anonymous_toll(
        state_links,
        policies,
        result,
        lambda_value=args.lambda_value,
        p_c=args.p_c,
        flow_tolerance=args.flow_tolerance,
    )

    output_path = Path(args.output)
    write_so_result(
        output_path,
        state_links,
        policies,
        result,
        toll_result,
        lambda_value=args.lambda_value,
        p_c=args.p_c,
    )
    elapsed_time = time.perf_counter() - start_time

    print("Case: Braess Case 1 SO anonymous toll", flush=True)
    print(f"Network input: {network_dir}", flush=True)
    print(f"Total demand: {total_demand:g}", flush=True)
    print(f"Pr[(3,4) state 0]: {args.prob_34_state0:g}", flush=True)
    print(f"lambda: {args.lambda_value:g}", flush=True)
    print(f"p_c: {args.p_c:g}", flush=True)
    print("Policy flows:", flush=True)
    for policy, flow in zip(policies, result.policy_flows):
        print(f"  {policy.name}: {flow:.12g}", flush=True)
    print("State-link flows:", flush=True)
    for link, flow in zip(state_links, result.link_flows):
        print(f"  {link.key}: {flow:.12g}", flush=True)
    print(f"TETT: {result.tett:.12g}", flush=True)
    print(
        f"SO solver: success={result.success}, iterations={result.iterations}, "
        f"relative_gap={result.relative_gap:.3e}",
        flush=True,
    )
    print("Anonymous tolls:", flush=True)
    for link, toll in zip(state_links, toll_result.tolls):
        print(f"  tau_{link.key}: {toll:.12g}", flush=True)
    print(f"Minimal toll revenue: {toll_result.revenue:.12g}", flush=True)
    print(f"Toll LP success: {toll_result.success} ({toll_result.message})", flush=True)
    print(f"Results written to: {output_path.resolve()}", flush=True)
    print(f"Runtime: {elapsed_time:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()

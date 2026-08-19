# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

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
CASE2_OVERRIDES = {
    # Swap the two deterministic link-cost groups from Case 1:
    # (1,4)/(3,2) <-> (1,3)/(4,2). Keep the Case 2 override on (3,4).
    (1, 4): (20, 0.5, 1.0),
    (3, 2): (20, 0.5, 1.0),
    (1, 3): (30, 0.03333333333, 1.0),
    (4, 2): (30, 0.03333333333, 1.0),
    (3, 4): (0, 0, 1.0),
}


@dataclass
class BraessSOResult:
    policy_flows: np.ndarray
    link_flows: np.ndarray
    tett: float
    success: bool
    message: str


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


def solve_braess_so(
    state_links: list[StateLink],
    policies: list[Policy],
    total_demand: float,
) -> BraessSOResult:
    initial_policy_flows = np.full(len(policies), total_demand / len(policies))

    def objective(policy_flows: np.ndarray) -> float:
        link_flows = link_flows_from_policy_flows(policies, policy_flows)
        return compute_tett(state_links, link_flows)

    result = minimize(
        objective,
        initial_policy_flows,
        method="SLSQP",
        bounds=[(0.0, total_demand)] * len(policies),
        constraints=[
            {
                "type": "eq",
                "fun": lambda policy_flows: np.sum(policy_flows) - total_demand,
            }
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )

    policy_flows = np.maximum(result.x, 0.0)
    policy_flows *= total_demand / np.sum(policy_flows)
    link_flows = link_flows_from_policy_flows(policies, policy_flows)
    return BraessSOResult(
        policy_flows=policy_flows,
        link_flows=link_flows,
        tett=compute_tett(state_links, link_flows),
        success=bool(result.success),
        message=str(result.message),
    )


def write_so_result(
    path: Path,
    state_links: list[StateLink],
    policies: list[Policy],
    result: BraessSOResult,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        header = ["TETT", "success", "message"]
        header += [f"y_{policy.name}" for policy in policies]
        header += [f"x_{link.key}" for link in state_links]
        writer.writerow(header)

        row: list[float | str | bool] = [
            result.tett,
            result.success,
            result.message,
        ]
        row += list(result.policy_flows)
        row += list(result.link_flows)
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
    parser.add_argument("--output", default="Results/braess_so_flow_Case2.csv")
    args = parser.parse_args()
    start_time = time.perf_counter()

    if not 0.0 <= args.prob_34_state0 <= 1.0:
        raise ValueError("--prob-34-state0 must be in [0, 1]")

    network_dir = resolve_network_dir(args.network_dir, NETWORK_NAME)
    raw_links, _ = read_tntp_net(network_dir / "Braess_net.tntp")
    total_demand = read_total_demand(network_dir / "Braess_trips.tntp")
    state_links = build_state_links(
        raw_links,
        prob_34_good=args.prob_34_state0,
        bad_fftt=args.state1_34_fftt,
        bad_b=args.state1_34_b,
        bad_power=args.state1_34_power,
        deterministic_overrides=CASE2_OVERRIDES,
    )
    policies = build_braess_policies(state_links, args.prob_34_state0)
    result = solve_braess_so(state_links, policies, total_demand)

    output_path = Path(args.output)
    write_so_result(output_path, state_links, policies, result)
    elapsed_time = time.perf_counter() - start_time

    print("Case: Braess SO anonymous toll preparation", flush=True)
    print(f"Network input: {network_dir}", flush=True)
    print(f"Total demand: {total_demand:g}", flush=True)
    print(f"Pr[(3,4) state 0]: {args.prob_34_state0:g}", flush=True)
    print("Policy flows:", flush=True)
    for policy, flow in zip(policies, result.policy_flows):
        print(f"  {policy.name}: {flow:.12g}", flush=True)
    print("State-link flows:", flush=True)
    for link, flow in zip(state_links, result.link_flows):
        print(f"  {link.key}: {flow:.12g}", flush=True)
    print(f"TETT: {result.tett:.12g}", flush=True)
    print(f"Solver success: {result.success} ({result.message})", flush=True)
    print(f"Results written to: {output_path.resolve()}", flush=True)
    print(f"Runtime: {elapsed_time:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()

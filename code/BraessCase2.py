# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import time
from pathlib import Path

from bfw_solver import solve_bfw
from braess_common import (
    build_braess_policies,
    build_state_links,
    parse_float_list,
    parse_tolls,
    read_tntp_net,
    read_total_demand,
    resolve_network_dir,
    write_results,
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Braess Case 2 BFW equilibrium solver."
    )
    parser.add_argument("--network-dir", default=None)
    parser.add_argument("--lambdas", default="0")
    parser.add_argument("--p-c", default="0")
    parser.add_argument("--prob-34-state0", type=float, default=0.8)
    parser.add_argument("--state1-34-fftt", type=float, default=1000.0)
    parser.add_argument("--state1-34-b", type=float, default=1.0)
    parser.add_argument("--state1-34-power", type=float, default=1.0)
    parser.add_argument(
        "--tolls",
        default="",
        help="Comma-separated tolls, e.g. '3-4:good=45,1-4=2'.",
    )
    parser.add_argument("--max-iter", type=int, default=500000)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--output", default="Results/braess_case2_bfw_equilibrium.csv")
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
    tolls = parse_tolls(args.tolls, state_links)

    lambda_values = parse_float_list(args.lambdas)
    p_c_values = parse_float_list(args.p_c)
    scenario_count = len(lambda_values) * len(p_c_values)
    print("Case: Braess Case 2", flush=True)
    print(f"Network input: {network_dir}", flush=True)
    print(f"Total demand: {total_demand:g}", flush=True)
    print(f"Pr[(3,4) state 0]: {args.prob_34_state0:g}", flush=True)
    print("State-link order:", ", ".join(link.key for link in state_links), flush=True)
    print(f"Scenarios to solve: {scenario_count}", flush=True)

    results = []
    scenario_index = 0
    for lambda_value in lambda_values:
        for p_c in p_c_values:
            if not 0.0 <= p_c <= 1.0:
                raise ValueError("Each p_c value must be in [0, 1]")
            scenario_index += 1
            print(
                f"Solving scenario {scenario_index}/{scenario_count}: "
                f"lambda={lambda_value:g}, p_c={p_c:g}",
                flush=True,
            )
            result = solve_bfw(
                state_links,
                policies,
                total_demand,
                lambda_value,
                p_c,
                tolls,
                max_iter=args.max_iter,
                tolerance=args.tolerance,
            )
            results.append(result)
            print(
                f"  done: iterations={result.iterations}, "
                f"relative_gap={result.relative_gap:.3e}",
                flush=True,
            )

    output_path = Path(args.output)
    write_results(output_path, state_links, results, tolls)
    elapsed_time = time.perf_counter() - start_time
    print(f"Scenarios solved: {len(results)}")
    print(f"Results written to: {output_path.resolve()}")
    print(f"Runtime: {elapsed_time:.2f} seconds")


if __name__ == "__main__":
    main()

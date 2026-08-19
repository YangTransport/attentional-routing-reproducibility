# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from bfw_solver import solve_bfw_mtdosp
from braess_common import (
    build_all_links_two_state,
    parse_float_list,
    parse_tolls,
    read_tntp_net,
    read_tntp_trips,
    resolve_network_dir,
    write_results,
)


NETWORK_NAME = "SiouxFalls"


def write_state_links(path: Path, state_links) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "index",
                "tail",
                "head",
                "state",
                "probability",
                "capacity",
                "free_flow_time",
                "b",
                "power",
                "key",
            ]
        )
        for link in state_links:
            writer.writerow(
                [
                    link.index,
                    link.tail,
                    link.head,
                    link.state,
                    link.probability,
                    link.capacity,
                    link.free_flow_time,
                    link.b,
                    link.power,
                    link.key,
                ]
            )


def write_od_pairs(path: Path, od_pairs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["origin", "destination", "demand"])
        for od in od_pairs:
            writer.writerow([od.origin, od.destination, od.demand])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BFW equilibrium solver with an MTD-OSP oracle for Sioux Falls."
    )
    parser.add_argument("--network-dir", default=None)
    parser.add_argument("--lambdas", default="20")
    parser.add_argument("--p-c", default="1")
    parser.add_argument("--prob-good", type=float, default=0.9)
    parser.add_argument("--bad-capacity-multiplier", type=float, default=0.5)
    parser.add_argument(
        "--tolls",
        default="",
        help="Comma-separated tolls, e.g. '1-2:good=3,1-2:bad=6'.",
    )
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--output", default="Results/siouxfalls_mtdosp_equilibrium.csv")
    parser.add_argument(
        "--instance-output-prefix",
        default="",
        help="Optional prefix for writing state-link and OD instance CSV files.",
    )
    args = parser.parse_args()
    start_time = time.perf_counter()

    if not 0.0 <= args.prob_good <= 1.0:
        raise ValueError("--prob-good must be in [0, 1]")
    if args.bad_capacity_multiplier <= 0.0:
        raise ValueError("--bad-capacity-multiplier must be positive")

    network_dir = resolve_network_dir(args.network_dir, NETWORK_NAME)
    raw_links, _ = read_tntp_net(network_dir / "SiouxFalls_net.tntp")
    od_pairs = read_tntp_trips(network_dir / "SiouxFalls_trips.tntp")
    state_links = build_all_links_two_state(
        raw_links,
        prob_good=args.prob_good,
        bad_capacity_multiplier=args.bad_capacity_multiplier,
    )
    tolls = parse_tolls(args.tolls, state_links)

    lambda_values = parse_float_list(args.lambdas)
    p_c_values = parse_float_list(args.p_c)
    scenario_count = len(lambda_values) * len(p_c_values)
    print("Case: Sioux Falls", flush=True)
    print(f"Network input: {network_dir}", flush=True)
    print(f"Raw links: {len(raw_links)}", flush=True)
    print(f"State links: {len(state_links)}", flush=True)
    print(f"Positive OD pairs: {len(od_pairs)}", flush=True)
    print(f"Total demand: {sum(od.demand for od in od_pairs):g}", flush=True)
    print(f"Pr[good state on each link]: {args.prob_good:g}", flush=True)
    print(
        "Capacity rule: good = original * Pr[good]; "
        f"bad = original * Pr[bad] * {args.bad_capacity_multiplier:g}",
        flush=True,
    )
    print(f"Toll vector norm: {float(np.linalg.norm(tolls)):.6g}", flush=True)
    print(f"Scenarios to solve: {scenario_count}", flush=True)

    if args.instance_output_prefix:
        output_prefix = Path(args.instance_output_prefix)
        link_output = output_prefix.with_name(output_prefix.name + "_links.csv")
        od_output = output_prefix.with_name(output_prefix.name + "_od.csv")
        write_state_links(link_output, state_links)
        write_od_pairs(od_output, od_pairs)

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
            result = solve_bfw_mtdosp(
                state_links,
                od_pairs,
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
    if args.instance_output_prefix:
        print(f"State-link data written to: {link_output.resolve()}")
        print(f"OD data written to: {od_output.resolve()}")


if __name__ == "__main__":
    main()

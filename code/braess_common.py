# SPDX-License-Identifier: MIT
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class StateLink:
    index: int
    tail: int
    head: int
    state: str
    probability: float
    free_flow_time: float
    b: float
    power: float
    capacity: float

    @property
    def key(self) -> str:
        if self.state == "det":
            return f"{self.tail}-{self.head}"
        return f"{self.tail}-{self.head}:{self.state}"

    def time(self, flow: float) -> float:
        if self.capacity <= 0:
            return self.free_flow_time
        return self.free_flow_time * (
            1.0 + self.b * (flow / self.capacity) ** self.power
        )

    def derivative(self, flow: float) -> float:
        if self.capacity <= 0 or (flow <= 0.0 and self.power < 1.0):
            return 0.0
        return (
            self.free_flow_time
            * self.b
            * self.power
            * (flow / self.capacity) ** (self.power - 1.0)
            / self.capacity
        )

    def integral(self, flow: float, toll: float) -> float:
        if self.capacity <= 0:
            return self.free_flow_time * flow + toll * flow
        return (
            self.free_flow_time * flow
            + self.free_flow_time
            * self.b
            * self.capacity
            * flow ** (self.power + 1.0)
            / (self.capacity ** (self.power + 1.0) * (self.power + 1.0))
            + toll * flow
        )


@dataclass(frozen=True)
class RawLink:
    tail: int
    head: int
    capacity: float
    free_flow_time: float
    b: float
    power: float


@dataclass(frozen=True)
class ODPair:
    origin: int
    destination: int
    demand: float


@dataclass(frozen=True)
class Policy:
    name: str
    x: np.ndarray
    mbar: np.ndarray


@dataclass
class BFWResult:
    lambda_value: float
    p_c: float
    q: np.ndarray
    objective: float
    relative_gap: float
    iterations: int
    policy_costs_av: dict[str, float]
    policy_costs_rv: dict[str, float]

    @property
    def x(self) -> np.ndarray:
        return self.q[: self.q.size // 2]

    @property
    def mbar(self) -> np.ndarray:
        return self.q[self.q.size // 2 :]


def parse_float_list(text: str) -> list[float]:
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def parse_tolls(text: str, state_links: list[StateLink]) -> np.ndarray:
    tolls = np.zeros(len(state_links), dtype=float)
    if not text:
        return tolls
    key_to_index = {link.key: link.index for link in state_links}
    for item in text.split(","):
        if not item.strip():
            continue
        key, value = item.split("=")
        key = key.strip()
        if key not in key_to_index:
            known = ", ".join(sorted(key_to_index))
            raise ValueError(f"Unknown toll key '{key}'. Known keys: {known}")
        tolls[key_to_index[key]] = float(value)
    return tolls


def parse_metadata(lines: list[str]) -> dict[str, float | str]:
    metadata: dict[str, float | str] = {}
    pattern = re.compile(r"<([^>]+)>\s*([^<]*)")
    for line in lines:
        for key, value in pattern.findall(line):
            value = value.strip()
            try:
                metadata[key.strip().lower()] = float(value)
            except ValueError:
                metadata[key.strip().lower()] = value
    return metadata


def read_tntp_net(path: Path) -> tuple[list[RawLink], dict[str, float | str]]:
    lines = path.read_text().splitlines()
    metadata = parse_metadata(lines)
    raw_links: list[RawLink] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("<") or stripped.startswith("~"):
            continue
        if ";" not in stripped:
            continue
        fields = stripped.replace(";", "").split()
        if len(fields) < 7:
            continue
        raw_links.append(
            RawLink(
                tail=int(fields[0]),
                head=int(fields[1]),
                capacity=float(fields[2]),
                free_flow_time=float(fields[4]),
                b=float(fields[5]),
                power=float(fields[6]),
            )
        )
    if not raw_links:
        raise ValueError(f"No links parsed from {path}")
    return raw_links, metadata


def read_total_demand(path: Path, origin: int = 1, destination: int = 2) -> float:
    current_origin: int | None = None
    for line in path.read_text().splitlines():
        stripped = line.strip()
        match = re.match(r"Origin\s+(\d+)", stripped, flags=re.IGNORECASE)
        if match:
            current_origin = int(match.group(1))
            continue
        if current_origin != origin:
            continue
        for dest, demand in re.findall(r"(\d+)\s*:\s*([0-9.eE+-]+)", stripped):
            if int(dest) == destination:
                return float(demand)
    raise ValueError(f"Demand {origin}->{destination} not found in {path}")


def read_tntp_trips(path: Path) -> list[ODPair]:
    od_pairs: list[ODPair] = []
    current_origin: int | None = None
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("<"):
            continue
        match = re.match(r"Origin\s+(\d+)", stripped, flags=re.IGNORECASE)
        if match:
            current_origin = int(match.group(1))
            continue
        if current_origin is None:
            continue
        for dest, demand in re.findall(r"(\d+)\s*:\s*([0-9.eE+-]+)", stripped):
            demand_value = float(demand)
            if demand_value > 0.0:
                od_pairs.append(ODPair(current_origin, int(dest), demand_value))
    if not od_pairs:
        raise ValueError(f"No positive OD demand found in {path}")
    return od_pairs


def build_state_links(
    raw_links: list[RawLink],
    prob_34_good: float,
    bad_fftt: float,
    bad_b: float,
    bad_power: float,
    deterministic_overrides: dict[tuple[int, int], tuple[float, float, float]] | None = None,
) -> list[StateLink]:
    deterministic_overrides = deterministic_overrides or {}
    state_links: list[StateLink] = []
    for raw in raw_links:
        free_flow_time = raw.free_flow_time
        b = raw.b
        power = raw.power
        if (raw.tail, raw.head) in deterministic_overrides:
            free_flow_time, b, power = deterministic_overrides[(raw.tail, raw.head)]

        if (raw.tail, raw.head) == (3, 4):
            state_links.append(
                StateLink(
                    index=len(state_links),
                    tail=3,
                    head=4,
                    state="good",
                    probability=prob_34_good,
                    free_flow_time=free_flow_time,
                    b=b,
                    power=power,
                    capacity=raw.capacity,
                )
            )
            state_links.append(
                StateLink(
                    index=len(state_links),
                    tail=3,
                    head=4,
                    state="bad",
                    probability=1.0 - prob_34_good,
                    free_flow_time=bad_fftt,
                    b=bad_b,
                    power=bad_power,
                    capacity=raw.capacity,
                )
            )
        else:
            state_links.append(
                StateLink(
                    index=len(state_links),
                    tail=raw.tail,
                    head=raw.head,
                    state="det",
                    probability=1.0,
                    free_flow_time=free_flow_time,
                    b=b,
                    power=power,
                    capacity=raw.capacity,
                )
            )
    return state_links


def build_all_links_two_state(
    raw_links: list[RawLink],
    prob_good: float,
    bad_capacity_multiplier: float = 0.5,
) -> list[StateLink]:
    state_links: list[StateLink] = []
    for raw in raw_links:
        prob_bad = 1.0 - prob_good
        state_links.append(
            StateLink(
                index=len(state_links),
                tail=raw.tail,
                head=raw.head,
                state="good",
                probability=prob_good,
                free_flow_time=raw.free_flow_time,
                b=raw.b,
                power=raw.power,
                capacity=raw.capacity * prob_good,
            )
        )
        state_links.append(
            StateLink(
                index=len(state_links),
                tail=raw.tail,
                head=raw.head,
                state="bad",
                probability=prob_bad,
                free_flow_time=raw.free_flow_time,
                b=raw.b,
                power=raw.power,
                capacity=raw.capacity * prob_bad * bad_capacity_multiplier,
            )
        )
    return state_links


def link_index(state_links: list[StateLink], key: str) -> int:
    for link in state_links:
        if link.key == key:
            return link.index
    raise KeyError(key)


def entropy_binary(prob: float) -> float:
    if prob <= 0.0 or prob >= 1.0:
        return 0.0
    return -(prob * math.log2(prob) + (1.0 - prob) * math.log2(1.0 - prob))


def build_braess_policies(
    state_links: list[StateLink],
    prob_34_good: float,
) -> list[Policy]:
    n = len(state_links)
    h3 = entropy_binary(prob_34_good)
    i13 = link_index(state_links, "1-3")
    i14 = link_index(state_links, "1-4")
    i32 = link_index(state_links, "3-2")
    i34_good = link_index(state_links, "3-4:good")
    i42 = link_index(state_links, "4-2")

    pi1_x = np.zeros(n)
    pi1_m = np.zeros(n)
    pi1_x[i14] = 1.0
    pi1_x[i42] = 1.0

    pi2_x = np.zeros(n)
    pi2_m = np.zeros(n)
    pi2_x[i13] = 1.0
    pi2_x[i32] = 1.0 - prob_34_good
    pi2_x[i34_good] = prob_34_good
    pi2_x[i42] = prob_34_good
    pi2_m[i32] = (1.0 - prob_34_good) * h3
    pi2_m[i34_good] = prob_34_good * h3

    pi3_x = np.zeros(n)
    pi3_m = np.zeros(n)
    pi3_x[i13] = 1.0
    pi3_x[i32] = 1.0

    return [
        Policy("pi1_1-4-2", pi1_x, pi1_m),
        Policy("pi2_state_contingent", pi2_x, pi2_m),
        Policy("pi3_1-3-2", pi3_x, pi3_m),
    ]


def resolve_braess_dir(cli_value: str | None) -> Path:
    if cli_value:
        return Path(cli_value).expanduser().resolve()
    project_dir = Path(__file__).resolve().parents[1]
    return (
        project_dir
        / "Input"
        / "TransportationNetworks-master"
        / "Braess-Example"
    )


def resolve_network_dir(cli_value: str | None, network_name: str) -> Path:
    if cli_value:
        return Path(cli_value).expanduser().resolve()
    project_dir = Path(__file__).resolve().parents[1]
    return project_dir / "Input" / "TransportationNetworks-master" / network_name


def write_results(
    path: Path,
    state_links: list[StateLink],
    results: list[BFWResult],
    tolls: np.ndarray,
) -> None:
    if not results:
        raise ValueError("No results to write")
    av_cost_names = sorted(
        {name for result in results for name in result.policy_costs_av}
    )
    rv_cost_names = sorted(
        {name for result in results for name in result.policy_costs_rv}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        header = ["lambda", "p_c", "objective", "TETT", "total_mbar", "relative_gap", "iterations"]
        header += [f"x_{link.key}" for link in state_links]
        header += [f"mbar_{link.key}" for link in state_links]
        header += [f"toll_{link.key}" for link in state_links]
        header += [f"av_cost_{name}" for name in av_cost_names]
        header += [f"rv_cost_{name}" for name in rv_cost_names]
        writer.writerow(header)
        for result in results:
            tett = sum(
                flow * link.time(flow)
                for link, flow in zip(state_links, result.x)
            )
            row = [
                result.lambda_value,
                result.p_c,
                result.objective,
                tett,
                float(np.sum(result.mbar)),
                result.relative_gap,
                result.iterations,
            ]
            row += list(result.x)
            row += list(result.mbar)
            row += list(tolls)
            row += [result.policy_costs_av.get(name, "") for name in av_cost_names]
            row += [result.policy_costs_rv.get(name, "") for name in rv_cost_names]
            writer.writerow(row)

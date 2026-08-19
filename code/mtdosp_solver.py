# SPDX-License-Identifier: MIT
from __future__ import annotations

import itertools
import math
from collections import defaultdict, deque
from dataclasses import dataclass
import concurrent.futures

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from braess_common import ODPair, StateLink

try:
    import mtdosp_core as _cy
    _CYTHON_AVAILABLE = True
except ImportError:
    _CYTHON_AVAILABLE = False


LOAD_NONDECREASE_TOL = 1e-8
DENSE_FALLBACK_MAX_LINKS = 64


@dataclass(frozen=True)
class PhysicalEdge:
    tail: int
    head: int
    state_indices: tuple[int, ...]


class MTDPolicy:
    def __init__(
        self,
        destination: int,
        nodes: list[int],
        labels_arr: np.ndarray,
        informed_arr: np.ndarray,
        transition_matrix: np.ndarray,
        entropy_arr: np.ndarray,
        ordered_positions: np.ndarray,
        labels: dict[int, float] | None = None,
        informed: dict[int, bool] | None = None,
        transition_by_node: dict[int, np.ndarray] | None = None,
        entropy_by_node: dict[int, float] | None = None,
    ):
        self.destination = destination
        self.nodes = tuple(nodes)
        self.labels_arr = labels_arr
        self.informed_arr = informed_arr
        self.transition_matrix = transition_matrix
        self.entropy_arr = entropy_arr
        self.ordered_positions = ordered_positions
        self._labels = labels
        self._informed = informed
        self._transition_by_node = transition_by_node
        self._entropy_by_node = entropy_by_node

    @property
    def labels(self) -> dict[int, float]:
        if self._labels is None:
            self._labels = {
                node: float(label) for node, label in zip(self.nodes, self.labels_arr)
            }
        return self._labels

    @property
    def informed(self) -> dict[int, bool]:
        if self._informed is None:
            self._informed = {
                node: bool(flag) for node, flag in zip(self.nodes, self.informed_arr)
            }
        return self._informed

    @property
    def transition_by_node(self) -> dict[int, np.ndarray]:
        if self._transition_by_node is None:
            self._transition_by_node = {
                node: self.transition_matrix[pos]
                for pos, node in enumerate(self.nodes)
            }
        return self._transition_by_node

    @property
    def entropy_by_node(self) -> dict[int, float]:
        if self._entropy_by_node is None:
            self._entropy_by_node = {
                node: float(entropy) for node, entropy in zip(self.nodes, self.entropy_arr)
            }
        return self._entropy_by_node


class StochasticNetwork:
    def __init__(self, state_links: list[StateLink]):
        self.state_links = state_links
        self.link_count = len(state_links)
        self.nodes = sorted({link.tail for link in state_links} | {link.head for link in state_links})
        self.node_to_pos = {node: pos for pos, node in enumerate(self.nodes)}
        self.link_heads = np.array([link.head for link in state_links], dtype=int)
        self.link_tail_pos = np.array(
            [self.node_to_pos[link.tail] for link in state_links], dtype=int
        )
        self.link_head_pos = np.array(
            [self.node_to_pos[link.head] for link in state_links], dtype=int
        )
        self.edges_by_pair: dict[tuple[int, int], list[int]] = defaultdict(list)
        for link in state_links:
            self.edges_by_pair[(link.tail, link.head)].append(link.index)

        self.out_edges: dict[int, list[PhysicalEdge]] = defaultdict(list)
        self.in_nodes: dict[int, set[int]] = defaultdict(set)
        for (tail, head), indices in self.edges_by_pair.items():
            edge = PhysicalEdge(tail, head, tuple(indices))
            self.out_edges[tail].append(edge)
            self.in_nodes[head].add(tail)

        self.node_states: dict[int, list[tuple[float, tuple[int, ...]]]] = {}
        self.entropy_by_node: dict[int, float] = {}
        for node in self.nodes:
            self.node_states[node] = self._enumerate_node_states(node)
            self.entropy_by_node[node] = self._node_entropy(node)

        # Precompute flat arrays for Cython hot loops
        self._build_cython_arrays()

    def _enumerate_node_states(self, node: int) -> list[tuple[float, tuple[int, ...]]]:
        out_edges = self.out_edges.get(node, [])
        if not out_edges:
            return []
        states = []
        for combo in itertools.product(*(edge.state_indices for edge in out_edges)):
            prob = 1.0
            for state_index in combo:
                prob *= self.state_links[state_index].probability
            states.append((prob, tuple(combo)))
        return states

    def _node_entropy(self, node: int) -> float:
        entropy = 0.0
        for prob, _ in self.node_states.get(node, []):
            if prob > 0.0:
                entropy -= prob * math.log2(prob)
        return entropy

    def _build_cython_arrays(self) -> None:
        """Build flat numpy arrays used by the Cython solve_mtd_osp_cy."""
        N = len(self.nodes)

        # ---- joint node-state arrays (informed cost) ----
        node_ns_start = np.zeros(N, dtype=np.int64)
        node_ns_count = np.zeros(N, dtype=np.int64)
        ns_prob_l: list[float] = []
        ns_ls_start_l: list[int] = []
        ns_ls_count_l: list[int] = []
        ns_links_l: list[int] = []

        s_flat = 0
        l_flat = 0
        for node in self.nodes:
            pos = self.node_to_pos[node]
            states = self.node_states[node]
            node_ns_start[pos] = s_flat
            node_ns_count[pos] = len(states)
            for prob, indices in states:
                ns_prob_l.append(prob)
                ns_ls_start_l.append(l_flat)
                ns_ls_count_l.append(len(indices))
                for idx in indices:
                    ns_links_l.append(idx)
                    l_flat += 1
                s_flat += 1

        self.node_ns_start = node_ns_start
        self.node_ns_count = node_ns_count
        self.ns_prob       = np.array(ns_prob_l,     dtype=np.float64)
        self.ns_ls_start   = np.array(ns_ls_start_l, dtype=np.int64)
        self.ns_ls_count   = np.array(ns_ls_count_l, dtype=np.int64)
        self.ns_links      = np.array(ns_links_l,    dtype=np.int64)

        # Ensure link_head_pos is int64 for Cython
        self.link_head_pos_i64 = self.link_head_pos.astype(np.int64)

        # ---- out-edge arrays (uninformed cost) ----
        node_oe_start = np.zeros(N, dtype=np.int64)
        node_oe_count = np.zeros(N, dtype=np.int64)
        oe_head_pos_l: list[int] = []
        oe_ls_start_l: list[int] = []
        oe_ls_count_l: list[int] = []
        oe_link_prob_l: list[float] = []
        oe_links_l: list[int] = []

        e_flat = 0
        l_flat = 0
        for node in self.nodes:
            pos = self.node_to_pos[node]
            edges = self.out_edges.get(node, [])
            node_oe_start[pos] = e_flat
            node_oe_count[pos] = len(edges)
            for edge in edges:
                oe_head_pos_l.append(self.node_to_pos[edge.head])
                oe_ls_start_l.append(l_flat)
                oe_ls_count_l.append(len(edge.state_indices))
                for idx in edge.state_indices:
                    oe_link_prob_l.append(self.state_links[idx].probability)
                    oe_links_l.append(idx)
                    l_flat += 1
                e_flat += 1

        self.node_oe_start = node_oe_start
        self.node_oe_count = node_oe_count
        self.oe_head_pos   = np.array(oe_head_pos_l,  dtype=np.int64)
        self.oe_ls_start   = np.array(oe_ls_start_l,  dtype=np.int64)
        self.oe_ls_count   = np.array(oe_ls_count_l,  dtype=np.int64)
        self.oe_link_prob  = np.array(oe_link_prob_l,  dtype=np.float64)
        self.oe_links      = np.array(oe_links_l,      dtype=np.int64)

        # ---- predecessor arrays (Bellman-Ford queue propagation) ----
        node_pred_start = np.zeros(N, dtype=np.int64)
        node_pred_count = np.zeros(N, dtype=np.int64)
        pred_nodes_l: list[int] = []

        k_flat = 0
        for node in self.nodes:
            pos = self.node_to_pos[node]
            preds = self.in_nodes.get(node, set())
            node_pred_start[pos] = k_flat
            node_pred_count[pos] = len(preds)
            for pred in preds:
                pred_nodes_l.append(self.node_to_pos[pred])
                k_flat += 1

        self.node_pred_start = node_pred_start
        self.node_pred_count = node_pred_count
        self.pred_nodes      = np.array(pred_nodes_l, dtype=np.int64)

        # ---- entropy array ----
        self.entropy_arr = np.array(
            [self.entropy_by_node[node] for node in self.nodes], dtype=np.float64
        )

    def expected_edge_cost(self, edge: PhysicalEdge, link_costs: np.ndarray) -> float:
        return float(
            sum(
                self.state_links[state_index].probability * link_costs[state_index]
                for state_index in edge.state_indices
            )
        )


def _best_informed_state_link(
    network: StochasticNetwork,
    state_indices: tuple[int, ...],
    labels: dict[int, float],
    link_costs: np.ndarray,
) -> int:
    return min(
        state_indices,
        key=lambda idx: link_costs[idx] + labels[network.state_links[idx].head],
    )


def _informed_expected_cost(
    network: StochasticNetwork,
    node: int,
    labels: dict[int, float],
    link_costs: np.ndarray,
) -> float:
    if not network.out_edges.get(node):
        return math.inf
    cost = 0.0
    for prob, state_indices in network.node_states[node]:
        best = _best_informed_state_link(network, state_indices, labels, link_costs)
        cost += prob * (link_costs[best] + labels[network.state_links[best].head])
    return cost


def _best_uninformed_edge(
    network: StochasticNetwork,
    node: int,
    labels: dict[int, float],
    link_costs: np.ndarray,
) -> PhysicalEdge | None:
    edges = network.out_edges.get(node, [])
    if not edges:
        return None
    return min(
        edges,
        key=lambda edge: network.expected_edge_cost(edge, link_costs) + labels[edge.head],
    )


def _uninformed_expected_cost(
    network: StochasticNetwork,
    node: int,
    labels: dict[int, float],
    link_costs: np.ndarray,
) -> float:
    edge = _best_uninformed_edge(network, node, labels, link_costs)
    if edge is None:
        return math.inf
    return network.expected_edge_cost(edge, link_costs) + labels[edge.head]


def solve_mtd_osp(
    network: StochasticNetwork,
    destination: int,
    link_costs: np.ndarray,
    attention_cost: float,
    user_type: str,
    tolerance: float = 1e-11,
) -> MTDPolicy:
    if user_type not in {"AV", "RV"}:
        raise ValueError("user_type must be 'AV' or 'RV'")

    if _CYTHON_AVAILABLE:
        return _solve_mtd_osp_cython(network, destination, link_costs, attention_cost, user_type, tolerance)
    return _solve_mtd_osp_python(network, destination, link_costs, attention_cost, user_type, tolerance)


def _solve_mtd_osp_cython(
    network: StochasticNetwork,
    destination: int,
    link_costs: np.ndarray,
    attention_cost: float,
    user_type: str,
    tolerance: float,
) -> MTDPolicy:
    dest_pos = network.node_to_pos[destination]
    lc = np.ascontiguousarray(link_costs, dtype=np.float64)

    labels_arr, informed_arr, trans_mat = _cy.solve_mtd_osp_cy(
        dest_pos,
        network.link_count,
        lc,
        network.link_head_pos_i64,
        network.node_ns_start,
        network.node_ns_count,
        network.ns_prob,
        network.ns_ls_start,
        network.ns_ls_count,
        network.ns_links,
        network.node_oe_start,
        network.node_oe_count,
        network.oe_head_pos,
        network.oe_ls_start,
        network.oe_ls_count,
        network.oe_link_prob,
        network.oe_links,
        network.node_pred_start,
        network.node_pred_count,
        network.pred_nodes,
        network.entropy_arr,
        attention_cost,
        user_type == "AV",
        tolerance,
    )

    finite_positions = np.flatnonzero(np.isfinite(labels_arr))
    ordered_positions = finite_positions[np.argsort(labels_arr[finite_positions])[::-1]]
    return MTDPolicy(
        destination=destination,
        nodes=network.nodes,
        labels_arr=labels_arr,
        informed_arr=informed_arr.astype(np.uint8, copy=False),
        transition_matrix=trans_mat,
        entropy_arr=network.entropy_arr,
        ordered_positions=ordered_positions,
    )


def _solve_mtd_osp_python(
    network: StochasticNetwork,
    destination: int,
    link_costs: np.ndarray,
    attention_cost: float,
    user_type: str,
    tolerance: float,
) -> MTDPolicy:
    labels = {node: math.inf for node in network.nodes}
    labels[destination] = 0.0
    informed = {node: False for node in network.nodes}
    queue = deque(network.in_nodes.get(destination, set()))
    in_queue = set(queue)

    while queue:
        node = queue.popleft()
        in_queue.discard(node)
        if node == destination or not network.out_edges.get(node):
            continue

        informed_cost = _informed_expected_cost(network, node, labels, link_costs)
        if user_type == "AV":
            new_label = informed_cost
            new_informed = True
        else:
            informed_cost += attention_cost * network.entropy_by_node[node]
            uninformed_cost = _uninformed_expected_cost(network, node, labels, link_costs)
            new_informed = informed_cost < uninformed_cost - tolerance
            new_label = informed_cost if new_informed else uninformed_cost

        if new_label + tolerance < labels[node]:
            labels[node] = new_label
            informed[node] = new_informed
            for predecessor in network.in_nodes.get(node, set()):
                if predecessor not in in_queue:
                    queue.append(predecessor)
                    in_queue.add(predecessor)

    transition_by_node: dict[int, np.ndarray] = {}
    for node in network.nodes:
        transition_by_node[node] = _node_transition_probabilities(
            network,
            node,
            destination,
            labels,
            informed[node],
            link_costs,
            force_informed=(user_type == "AV"),
        )

    labels_arr = np.array([labels[node] for node in network.nodes], dtype=float)
    finite_positions = np.flatnonzero(np.isfinite(labels_arr))
    ordered_positions = finite_positions[np.argsort(labels_arr[finite_positions])[::-1]]
    informed_arr = np.array(
        [informed.get(node, False) for node in network.nodes], dtype=np.uint8
    )

    transition_matrix = np.vstack([transition_by_node[node] for node in network.nodes])

    return MTDPolicy(
        destination=destination,
        nodes=network.nodes,
        labels_arr=labels_arr,
        informed_arr=informed_arr,
        transition_matrix=transition_matrix,
        entropy_arr=network.entropy_arr,
        ordered_positions=ordered_positions,
        labels=labels,
        informed=informed,
        transition_by_node=transition_by_node,
        entropy_by_node=network.entropy_by_node,
    )


def _node_transition_probabilities(
    network: StochasticNetwork,
    node: int,
    destination: int,
    labels: dict[int, float],
    is_informed: bool,
    link_costs: np.ndarray,
    force_informed: bool,
) -> np.ndarray:
    trans = np.zeros(network.link_count, dtype=float)
    if node == destination or not network.out_edges.get(node):
        return trans

    if force_informed or is_informed:
        for prob, state_indices in network.node_states[node]:
            best = _best_informed_state_link(network, state_indices, labels, link_costs)
            trans[best] += prob
        return trans

    edge = _best_uninformed_edge(network, node, labels, link_costs)
    if edge is None:
        return trans
    for state_index in edge.state_indices:
        trans[state_index] = network.state_links[state_index].probability
    return trans


def _policy_transition_matrix(network: StochasticNetwork, policy: MTDPolicy) -> np.ndarray:
    """Return cached node->link transition matrix with row order matching network.nodes."""
    return policy.transition_matrix


def _policy_cached_arrays(network: StochasticNetwork, policy: MTDPolicy) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached (labels_arr, ordered_positions, informed_arr, entropy_arr)."""
    return policy.labels_arr, policy.ordered_positions, policy.informed_arr, policy.entropy_arr


def load_policy_flow(
    network: StochasticNetwork,
    policy: MTDPolicy,
    origin: int,
    demand: float,
    include_information_flow: bool,
) -> tuple[np.ndarray, np.ndarray]:
    node_demands = np.zeros(len(network.nodes), dtype=float)
    node_demands[network.node_to_pos[origin]] = demand
    return load_policy_node_demands(
        network, policy, node_demands, include_information_flow
    )


def load_policy_node_demands(
    network: StochasticNetwork,
    policy: MTDPolicy,
    node_demands: np.ndarray,
    include_information_flow: bool,
) -> tuple[np.ndarray, np.ndarray]:
    labels_arr, ordered_positions, informed_by_pos, entropy_by_pos = _policy_cached_arrays(
        network, policy
    )
    transition_matrix = _policy_transition_matrix(network, policy)

    if _CYTHON_AVAILABLE:
        flows_cy, mbar_cy, need_fallback = _cy.load_policy_node_demands_cy(
            np.ascontiguousarray(ordered_positions, dtype=np.int64),
            np.ascontiguousarray(node_demands, dtype=np.float64),
            np.ascontiguousarray(transition_matrix, dtype=np.float64),
            np.ascontiguousarray(labels_arr, dtype=np.float64),
            network.link_head_pos_i64,
            informed_by_pos,
            entropy_by_pos,
            include_information_flow,
            nondecrease_tol=LOAD_NONDECREASE_TOL,
        )
        if not need_fallback:
            return flows_cy, mbar_cy
        return load_policy_node_demands_fallback(
            network, policy, node_demands, include_information_flow
        )

    node_flow = node_demands.astype(float, copy=True)
    flows = np.zeros(network.link_count, dtype=float)
    mbar = np.zeros(network.link_count, dtype=float)

    for node_pos in ordered_positions:
        demand = node_flow[node_pos]
        if demand <= 1e-12:
            continue
        transition = transition_matrix[node_pos]
        active = np.flatnonzero(transition > 1e-14)
        if active.size == 0:
            continue

        # Trigger fallback only for clearly nondecreasing transitions.
        # A tiny numerical tie should not force solving a full linear system.
        if np.any(labels_arr[network.link_head_pos[active]] > labels_arr[node_pos] + LOAD_NONDECREASE_TOL):
            return load_policy_node_demands_fallback(
                network, policy, node_demands, include_information_flow
            )

        link_flows = demand * transition[active]
        flows[active] += link_flows
        np.add.at(node_flow, network.link_head_pos[active], link_flows)
        if include_information_flow and informed_by_pos[node_pos]:
            mbar[active] += link_flows * entropy_by_pos[node_pos]

    return flows, mbar


def load_policy_node_demands_fallback(
    network: StochasticNetwork,
    policy: MTDPolicy,
    node_demands: np.ndarray,
    include_information_flow: bool,
) -> tuple[np.ndarray, np.ndarray]:
    transition_matrix = _policy_transition_matrix(network, policy)
    source = node_demands.astype(float, copy=False) @ transition_matrix
    return load_policy_source(network, policy, source, include_information_flow)


def load_policy_source(
    network: StochasticNetwork,
    policy: MTDPolicy,
    source: np.ndarray,
    include_information_flow: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n = network.link_count
    transition_matrix = _policy_transition_matrix(network, policy)
    # Column j uses the transition row at head(link_j).
    dense_transition = transition_matrix[network.link_head_pos].T

    if n <= DENSE_FALLBACK_MAX_LINKS:
        matrix = np.eye(n, dtype=float) - dense_transition
        try:
            flows = np.linalg.solve(matrix, source)
        except np.linalg.LinAlgError:
            flows = np.linalg.lstsq(matrix, source, rcond=None)[0]
    else:
        sparse_transition = sparse.csc_matrix(dense_transition)
        matrix = sparse.eye(n, format="csc", dtype=float) - sparse_transition
        try:
            flows = spsolve(matrix, source)
        except Exception:
            flows = sparse.linalg.lsqr(matrix, source)[0]
    flows = np.asarray(flows, dtype=float).flatten()
    flows[flows < 1e-10] = 0.0

    mbar = np.zeros(network.link_count, dtype=float)
    if include_information_flow:
        _, _, informed_by_pos, entropy_by_pos = _policy_cached_arrays(network, policy)
        tail_informed = informed_by_pos[network.link_tail_pos].astype(bool, copy=False)
        mbar[tail_informed] = (
            flows[tail_informed] * entropy_by_pos[network.link_tail_pos[tail_informed]]
        )
    return flows, mbar


def batch_load_policy_demands(
    network: StochasticNetwork,
    policy: MTDPolicy,
    origins: list[int],
    include_information_flow: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit-demand flows for multiple origins under one policy.

    Returns:
        flow_matrix: shape (len(origins), n_links) — row i is the link-flow
                     vector for origins[i] with unit demand.
        mbar_vec:    shape (len(origins),) — total information flow per origin
                     (non-zero only when include_information_flow=True).

    Compared to calling load_policy_node_demands per origin, this avoids
    re-constructing the policy matrix and, when the fallback (linear-system)
    path is triggered, solves A @ F = B once instead of once per origin.
    """
    n_nodes = len(network.nodes)
    n_links = network.link_count
    k = len(origins)

    # Build all node-demand row vectors at once (k × n_nodes), one-hot per origin.
    demands_matrix = np.zeros((k, n_nodes), dtype=float)
    for i, org in enumerate(origins):
        demands_matrix[i, network.node_to_pos[org]] = 1.0

    labels_arr, ordered_positions, informed_by_pos, entropy_by_pos = \
        _policy_cached_arrays(network, policy)
    transition_matrix = _policy_transition_matrix(network, policy)

    # Check whether any origin would trigger the fallback (non-decreasing guard).
    # We do this cheaply for the full set by checking topological order per node.
    need_fallback = False
    for node_pos in ordered_positions:
        transition = transition_matrix[node_pos]
        active = np.flatnonzero(transition > 1e-14)
        if active.size == 0:
            continue
        if np.any(labels_arr[network.link_head_pos[active]] > labels_arr[node_pos] + LOAD_NONDECREASE_TOL):
            need_fallback = True
            break

    if not need_fallback:
        # --- Topological forward-pass (vectorised over origins) ---
        node_flow = demands_matrix.astype(float, copy=True)  # (k, n_nodes)
        flow_matrix = np.zeros((k, n_links), dtype=float)
        mbar_matrix = np.zeros((k, n_links), dtype=float)
        for node_pos in ordered_positions:
            demand_vec = node_flow[:, node_pos]  # shape (k,)
            if not np.any(demand_vec > 1e-12):
                continue
            transition = transition_matrix[node_pos]
            active = np.flatnonzero(transition > 1e-14)
            if active.size == 0:
                continue
            # link_flows: (k, |active|) = outer(demand_vec, transition[active])
            link_flows = np.outer(demand_vec, transition[active])
            flow_matrix[:, active] += link_flows
            np.add.at(node_flow.T, network.link_head_pos[active], link_flows.T)
            if include_information_flow and informed_by_pos[node_pos]:
                mbar_matrix[:, active] += link_flows * entropy_by_pos[node_pos]
        mbar_vec = mbar_matrix.sum(axis=1)
        return flow_matrix, mbar_vec

    # --- Fallback: batched linear-system solve ---
    # source_matrix: (k, n_links) = demands_matrix @ transition_matrix
    source_matrix = demands_matrix @ transition_matrix  # (k, n_links)
    dense_transition = transition_matrix[network.link_head_pos].T  # (n_links, n_links)

    n = n_links
    if n <= DENSE_FALLBACK_MAX_LINKS:
        A = np.eye(n, dtype=float) - dense_transition
        try:
            # Solve A @ F.T = source_matrix.T → F (k × n_links)
            F = np.linalg.solve(A, source_matrix.T).T
        except np.linalg.LinAlgError:
            F = np.linalg.lstsq(A, source_matrix.T, rcond=None)[0].T
    else:
        from scipy import sparse
        from scipy.sparse.linalg import spsolve
        sparse_A = sparse.eye(n, format="csc", dtype=float) - sparse.csc_matrix(dense_transition)
        F_list = [spsolve(sparse_A, source_matrix[i]) for i in range(k)]
        F = np.vstack(F_list)

    F = np.asarray(F, dtype=float)
    F[F < 1e-10] = 0.0

    mbar_vec = np.zeros(k, dtype=float)
    if include_information_flow:
        _, _, informed_by_pos_b, entropy_by_pos_b = _policy_cached_arrays(network, policy)
        tail_informed = informed_by_pos_b[network.link_tail_pos].astype(bool, copy=False)
        ent = entropy_by_pos_b[network.link_tail_pos[tail_informed]]
        mbar_vec = (F[:, tail_informed] * ent).sum(axis=1)

    return F, mbar_vec


def _solve_destination_policy(
    args: tuple[
        StochasticNetwork,
        int,
        np.ndarray,
        float,
        float,
        list[ODPair],
    ]
) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    (
        network,
        destination,
        link_costs,
        lambda_value,
        p_c,
        destination_ods,
    ) = args
    q = np.zeros(2 * network.link_count, dtype=float)
    av_costs: dict[str, float] = {}
    rv_costs: dict[str, float] = {}

    if p_c > 0.0:
        av_policy = solve_mtd_osp(
            network, destination, link_costs, attention_cost=0.0, user_type="AV"
        )
        av_node_demands = np.zeros(len(network.nodes), dtype=float)
        for od in destination_ods:
            av_demand = p_c * od.demand
            if av_demand <= 0.0:
                continue
            origin_pos = network.node_to_pos[od.origin]
            av_node_demands[origin_pos] += av_demand
            av_costs[f"{od.origin}-{od.destination}"] = float(av_policy.labels_arr[origin_pos])

        av_flow, _ = load_policy_node_demands(
            network, av_policy, av_node_demands, include_information_flow=False
        )
        q[: network.link_count] += av_flow

    if p_c < 1.0:
        rv_policy = solve_mtd_osp(
            network,
            destination,
            link_costs,
            attention_cost=lambda_value,
            user_type="RV",
        )
        rv_node_demands = np.zeros(len(network.nodes), dtype=float)
        for od in destination_ods:
            rv_demand = (1.0 - p_c) * od.demand
            if rv_demand <= 0.0:
                continue
            origin_pos = network.node_to_pos[od.origin]
            rv_node_demands[origin_pos] += rv_demand
            rv_costs[f"{od.origin}-{od.destination}"] = float(rv_policy.labels_arr[origin_pos])

        rv_flow, rv_mbar = load_policy_node_demands(
            network, rv_policy, rv_node_demands, include_information_flow=True
        )
        # First half stores physical link flows (AV + RV), second half stores RV information flow.
        q[: network.link_count] += rv_flow
        q[network.link_count :] += rv_mbar

    return q, av_costs, rv_costs


def mtdosp_assignment(
    state_links: list[StateLink],
    od_pairs: list[ODPair],
    grad: np.ndarray,
    lambda_value: float,
    p_c: float,
    network: StochasticNetwork | None = None,
    parallel: bool = False,
    max_workers: int | None = None,
    executor: concurrent.futures.Executor | None = None,
) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    if network is None:
        network = StochasticNetwork(state_links)
    link_costs = grad[: network.link_count]
    q = np.zeros(2 * network.link_count, dtype=float)
    av_costs: dict[str, float] = {}
    rv_costs: dict[str, float] = {}

    od_by_destination: dict[int, list[ODPair]] = defaultdict(list)
    for od in od_pairs:
        od_by_destination[od.destination].append(od)

    if parallel:
        args_iter = [
            (
                network,
                destination,
                link_costs,
                lambda_value,
                p_c,
                destination_ods,
            )
            for destination, destination_ods in od_by_destination.items()
        ]
        if executor is not None:
            result_iter = executor.map(_solve_destination_policy, args_iter)
            for q_dest, av_costs_dest, rv_costs_dest in result_iter:
                q += q_dest
                av_costs.update(av_costs_dest)
                rv_costs.update(rv_costs_dest)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as local_executor:
                result_iter = local_executor.map(_solve_destination_policy, args_iter)
                for q_dest, av_costs_dest, rv_costs_dest in result_iter:
                    q += q_dest
                    av_costs.update(av_costs_dest)
                    rv_costs.update(rv_costs_dest)
    else:
        for destination, destination_ods in od_by_destination.items():
            q_dest, av_costs_dest, rv_costs_dest = _solve_destination_policy(
                (
                    network,
                    destination,
                    link_costs,
                    lambda_value,
                    p_c,
                    destination_ods,
                )
            )
            q += q_dest
            av_costs.update(av_costs_dest)
            rv_costs.update(rv_costs_dest)

    return q, av_costs, rv_costs

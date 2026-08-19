# SPDX-License-Identifier: MIT
# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: nonecheck=False
# cython: cdivision=True

"""
Cython-accelerated hot inner loops for the MTD-OSP solver.

Data layout (all arrays precomputed once in StochasticNetwork):

  Joint node-state arrays (ns = node states):
    node_ns_start[node_pos]  -- start index into ns_prob / ns_ls_start
    node_ns_count[node_pos]  -- number of joint states for this node
    ns_prob[s]               -- marginal probability of joint state s
    ns_ls_start[s]           -- start index into ns_links for joint state s
    ns_ls_count[s]           -- number of state-link slots in joint state s
    ns_links[l]              -- state-link index at flat position l

  Out-edge arrays (oe = out edges / physical edges):
    node_oe_start[node_pos]  -- start index into oe_head_pos / oe_ls_start
    node_oe_count[node_pos]  -- number of out-edges for this node
    oe_head_pos[e]           -- head node_pos for out-edge e
    oe_ls_start[e]           -- start index into oe_links for edge e
    oe_ls_count[e]           -- number of state-link slots for edge e
    oe_link_prob[l]          -- probability of this state-link (for uninformed)
    oe_links[l]              -- state-link index at flat position l

  Predecessor arrays (pred):
    node_pred_start[node_pos]
    node_pred_count[node_pos]
    pred_nodes[k]            -- predecessor node_pos at flat position k

  link_head_pos[link_idx]    -- head node_pos of link link_idx
"""

import numpy as np
cimport numpy as np
from libc.math cimport INFINITY

np.import_array()

ctypedef np.float64_t F64
ctypedef np.int64_t  I64


# ---------------------------------------------------------------------------
# Informed expected cost: E[min_j { c_j + V(head_j) } | informed at node]
# ---------------------------------------------------------------------------

cdef inline double _informed_cost(
    Py_ssize_t node_pos,
    const F64[::1] link_costs,
    const F64[::1] labels,
    const I64[::1] link_head_pos,
    const I64[::1] node_ns_start,
    const I64[::1] node_ns_count,
    const F64[::1] ns_prob,
    const I64[::1] ns_ls_start,
    const I64[::1] ns_ls_count,
    const I64[::1] ns_links,
) nogil:
    cdef Py_ssize_t ns_start = node_ns_start[node_pos]
    cdef Py_ssize_t ns_cnt   = node_ns_count[node_pos]
    if ns_cnt == 0:
        return INFINITY

    cdef double total = 0.0
    cdef double best_val, val, prob
    cdef Py_ssize_t s, l, link_idx, ls_start, ls_cnt

    for s in range(ns_start, ns_start + ns_cnt):
        prob     = ns_prob[s]
        ls_start = ns_ls_start[s]
        ls_cnt   = ns_ls_count[s]
        best_val = INFINITY
        for l in range(ls_start, ls_start + ls_cnt):
            link_idx = ns_links[l]
            val = link_costs[link_idx] + labels[link_head_pos[link_idx]]
            if val < best_val:
                best_val = val
        total += prob * best_val

    return total


def informed_expected_cost_cy(
    Py_ssize_t node_pos,
    const F64[::1] link_costs,
    const F64[::1] labels,
    const I64[::1] link_head_pos,
    const I64[::1] node_ns_start,
    const I64[::1] node_ns_count,
    const F64[::1] ns_prob,
    const I64[::1] ns_ls_start,
    const I64[::1] ns_ls_count,
    const I64[::1] ns_links,
):
    """Python-callable wrapper for _informed_cost."""
    return _informed_cost(
        node_pos, link_costs, labels, link_head_pos,
        node_ns_start, node_ns_count,
        ns_prob, ns_ls_start, ns_ls_count, ns_links,
    )


# ---------------------------------------------------------------------------
# Uninformed expected cost: min_e { E[c_e] + V(head_e) }
# ---------------------------------------------------------------------------

cdef inline double _uninformed_cost_and_edge(
    Py_ssize_t node_pos,
    const F64[::1] link_costs,
    const F64[::1] labels,
    const I64[::1] node_oe_start,
    const I64[::1] node_oe_count,
    const I64[::1] oe_head_pos,
    const I64[::1] oe_ls_start,
    const I64[::1] oe_ls_count,
    const F64[::1] oe_link_prob,
    const I64[::1] oe_links,
    Py_ssize_t *best_edge_out,   # output: index of best edge (in oe flat array)
) nogil:
    cdef Py_ssize_t oe_start = node_oe_start[node_pos]
    cdef Py_ssize_t oe_cnt   = node_oe_count[node_pos]
    if oe_cnt == 0:
        best_edge_out[0] = -1
        return INFINITY

    cdef double best_cost = INFINITY
    cdef double edge_cost
    cdef Py_ssize_t e, l, link_idx, ls_start, ls_cnt
    cdef Py_ssize_t best_e = -1

    for e in range(oe_start, oe_start + oe_cnt):
        ls_start  = oe_ls_start[e]
        ls_cnt    = oe_ls_count[e]
        edge_cost = labels[oe_head_pos[e]]
        for l in range(ls_start, ls_start + ls_cnt):
            link_idx   = oe_links[l]
            edge_cost += oe_link_prob[l] * link_costs[link_idx]
        if edge_cost < best_cost:
            best_cost = edge_cost
            best_e    = e

    best_edge_out[0] = best_e
    return best_cost


# ---------------------------------------------------------------------------
# Transition probability vector – informed case
# ---------------------------------------------------------------------------

cdef void _transition_informed(
    Py_ssize_t node_pos,
    const F64[::1] link_costs,
    const F64[::1] labels,
    const I64[::1] link_head_pos,
    const I64[::1] node_ns_start,
    const I64[::1] node_ns_count,
    const F64[::1] ns_prob,
    const I64[::1] ns_ls_start,
    const I64[::1] ns_ls_count,
    const I64[::1] ns_links,
    F64[::1] trans,         # output, must be zeros, length = link_count
) nogil:
    cdef Py_ssize_t ns_start = node_ns_start[node_pos]
    cdef Py_ssize_t ns_cnt   = node_ns_count[node_pos]
    cdef double best_val, val, prob
    cdef Py_ssize_t s, l, link_idx, best_link, ls_start, ls_cnt

    for s in range(ns_start, ns_start + ns_cnt):
        prob     = ns_prob[s]
        ls_start = ns_ls_start[s]
        ls_cnt   = ns_ls_count[s]
        best_val  = INFINITY
        best_link = -1
        for l in range(ls_start, ls_start + ls_cnt):
            link_idx = ns_links[l]
            val = link_costs[link_idx] + labels[link_head_pos[link_idx]]
            if val < best_val:
                best_val  = val
                best_link = link_idx
        if best_link >= 0:
            trans[best_link] += prob


# ---------------------------------------------------------------------------
# Transition probability vector – uninformed case
# ---------------------------------------------------------------------------

cdef void _transition_uninformed(
    Py_ssize_t node_pos,
    const F64[::1] link_costs,
    const F64[::1] labels,
    const I64[::1] node_oe_start,
    const I64[::1] node_oe_count,
    const I64[::1] oe_head_pos,
    const I64[::1] oe_ls_start,
    const I64[::1] oe_ls_count,
    const F64[::1] oe_link_prob,
    const I64[::1] oe_links,
    F64[::1] trans,         # output, must be zeros, length = link_count
) nogil:
    cdef Py_ssize_t best_e = -1
    _uninformed_cost_and_edge(
        node_pos, link_costs, labels,
        node_oe_start, node_oe_count,
        oe_head_pos, oe_ls_start, oe_ls_count, oe_link_prob, oe_links,
        &best_e,
    )
    if best_e < 0:
        return

    cdef Py_ssize_t l, link_idx, ls_start = oe_ls_start[best_e], ls_cnt = oe_ls_count[best_e]
    for l in range(ls_start, ls_start + ls_cnt):
        link_idx       = oe_links[l]
        trans[link_idx] = oe_link_prob[l]


# ---------------------------------------------------------------------------
# Full solve_mtd_osp (Bellman-Ford) implemented in Cython
# ---------------------------------------------------------------------------

def solve_mtd_osp_cy(
    int destination_pos,
    int link_count,
    const F64[::1] link_costs,
    # node state (informed) arrays
    const I64[::1] link_head_pos,
    const I64[::1] node_ns_start,
    const I64[::1] node_ns_count,
    const F64[::1] ns_prob,
    const I64[::1] ns_ls_start,
    const I64[::1] ns_ls_count,
    const I64[::1] ns_links,
    # out-edge (uninformed) arrays
    const I64[::1] node_oe_start,
    const I64[::1] node_oe_count,
    const I64[::1] oe_head_pos,
    const I64[::1] oe_ls_start,
    const I64[::1] oe_ls_count,
    const F64[::1] oe_link_prob,
    const I64[::1] oe_links,
    # predecessor arrays
    const I64[::1] node_pred_start,
    const I64[::1] node_pred_count,
    const I64[::1] pred_nodes,
    # entropy per node_pos
    const F64[::1] entropy,
    # parameters
    double attention_cost,
    bint is_av,            # True => AV (always informed), False => RV
    double tolerance,
):
    """
    Returns (labels_arr, informed_arr, transition_matrix):
      labels_arr     : float64 ndarray, shape (N,) — travel cost from each node
      informed_arr   : bool ndarray, shape (N,)
      transition_mat : float64 ndarray, shape (N, link_count) — trans[node_pos, link_idx]
    """
    cdef Py_ssize_t N = node_ns_start.shape[0]

    cdef np.ndarray[F64, ndim=1] labels_np    = np.full(N, INFINITY, dtype=np.float64)
    cdef np.ndarray[np.uint8_t, ndim=1] informed_np = np.zeros(N, dtype=np.uint8)

    cdef F64[::1] labels   = labels_np
    cdef np.uint8_t[::1] informed_c = informed_np

    labels[destination_pos] = 0.0

    # --- initial queue: predecessors of destination ---
    from collections import deque as _deque
    queue    = _deque()
    in_queue = set()

    cdef Py_ssize_t k, pred_pos
    cdef Py_ssize_t ps = node_pred_start[destination_pos]
    cdef Py_ssize_t pc = node_pred_count[destination_pos]
    for k in range(ps, ps + pc):
        pred_pos = pred_nodes[k]
        queue.append(pred_pos)
        in_queue.add(pred_pos)

    # --- Bellman-Ford ---
    cdef Py_ssize_t node_pos, best_e
    cdef double ic, uc, new_label
    cdef bint new_informed

    while queue:
        node_pos = queue.popleft()
        in_queue.discard(node_pos)

        if node_pos == destination_pos or node_ns_count[node_pos] == 0:
            continue

        ic = _informed_cost(
            node_pos, link_costs, labels, link_head_pos,
            node_ns_start, node_ns_count,
            ns_prob, ns_ls_start, ns_ls_count, ns_links,
        )

        if is_av:
            new_label   = ic
            new_informed = 1
        else:
            ic += attention_cost * entropy[node_pos]
            uc = _uninformed_cost_and_edge(
                node_pos, link_costs, labels,
                node_oe_start, node_oe_count,
                oe_head_pos, oe_ls_start, oe_ls_count, oe_link_prob, oe_links,
                &best_e,
            )
            new_informed = 1 if (ic < uc - tolerance) else 0
            new_label    = ic if new_informed else uc

        if new_label + tolerance < labels[node_pos]:
            labels[node_pos]   = new_label
            informed_c[node_pos] = new_informed

            ps = node_pred_start[node_pos]
            pc = node_pred_count[node_pos]
            for k in range(ps, ps + pc):
                pred_pos = pred_nodes[k]
                if pred_pos not in in_queue:
                    queue.append(pred_pos)
                    in_queue.add(pred_pos)

    # --- Build transition matrix ---
    cdef np.ndarray[F64, ndim=2] trans_mat = np.zeros((N, link_count), dtype=np.float64)
    cdef F64[::1] trans_row

    for node_pos in range(N):
        if node_pos == destination_pos or node_ns_count[node_pos] == 0:
            continue
        trans_row = trans_mat[node_pos]
        if is_av or informed_c[node_pos]:
            _transition_informed(
                node_pos, link_costs, labels, link_head_pos,
                node_ns_start, node_ns_count,
                ns_prob, ns_ls_start, ns_ls_count, ns_links,
                trans_row,
            )
        else:
            _transition_uninformed(
                node_pos, link_costs, labels,
                node_oe_start, node_oe_count,
                oe_head_pos, oe_ls_start, oe_ls_count, oe_link_prob, oe_links,
                trans_row,
            )

    return labels_np, informed_np.astype(bool), trans_mat


def load_policy_node_demands_cy(
    const I64[::1] ordered_positions,
    const F64[::1] node_demands,
    const F64[:, ::1] transition_matrix,
    const F64[::1] labels,
    const I64[::1] link_head_pos,
    const np.uint8_t[::1] informed_by_pos,
    const F64[::1] entropy_by_pos,
    bint include_information_flow,
    double trans_eps=1e-14,
    double demand_eps=1e-12,
    double nondecrease_tol=1e-10,
):
    """
    Fast-path loader for node demands.

    Returns (flows, mbar, need_fallback).
    If need_fallback is True, caller should run linear-system fallback.
    """
    cdef Py_ssize_t n_links = transition_matrix.shape[1]
    cdef Py_ssize_t n_nodes = transition_matrix.shape[0]

    cdef np.ndarray[F64, ndim=1] node_flow_np = np.array(node_demands, dtype=np.float64, copy=True)
    cdef np.ndarray[F64, ndim=1] flows_np     = np.zeros(n_links, dtype=np.float64)
    cdef np.ndarray[F64, ndim=1] mbar_np      = np.zeros(n_links, dtype=np.float64)

    cdef F64[::1] node_flow = node_flow_np
    cdef F64[::1] flows     = flows_np
    cdef F64[::1] mbar      = mbar_np

    cdef Py_ssize_t oi, node_pos, link_idx, head_pos
    cdef double demand, p, link_flow, node_label, entropy
    cdef bint has_active

    if node_flow.shape[0] != n_nodes or labels.shape[0] != n_nodes:
        raise ValueError("node array length mismatch")
    if link_head_pos.shape[0] != n_links:
        raise ValueError("link_head_pos length mismatch")

    for oi in range(ordered_positions.shape[0]):
        node_pos = ordered_positions[oi]
        demand = node_flow[node_pos]
        if demand <= demand_eps:
            continue

        node_label = labels[node_pos]
        has_active = 0

        # First pass: detect active transitions and potential nondecreasing moves.
        for link_idx in range(n_links):
            p = transition_matrix[node_pos, link_idx]
            if p > trans_eps:
                has_active = 1
                head_pos = link_head_pos[link_idx]
                if labels[head_pos] > node_label + nondecrease_tol:
                    return flows_np, mbar_np, True

        if not has_active:
            continue

        if include_information_flow and informed_by_pos[node_pos] != 0:
            entropy = entropy_by_pos[node_pos]
            for link_idx in range(n_links):
                p = transition_matrix[node_pos, link_idx]
                if p <= trans_eps:
                    continue
                head_pos = link_head_pos[link_idx]
                link_flow = demand * p
                flows[link_idx] += link_flow
                node_flow[head_pos] += link_flow
                mbar[link_idx] += link_flow * entropy
        else:
            for link_idx in range(n_links):
                p = transition_matrix[node_pos, link_idx]
                if p <= trans_eps:
                    continue
                head_pos = link_head_pos[link_idx]
                link_flow = demand * p
                flows[link_idx] += link_flow
                node_flow[head_pos] += link_flow

    return flows_np, mbar_np, False

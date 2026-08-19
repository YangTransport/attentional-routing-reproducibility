# SPDX-License-Identifier: MIT
"""
BFW (Bilinear Frank-Wolfe) equilibrium solver for traffic assignment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


# Import from main module for type hints
from braess_common import BFWResult, ODPair, Policy, StateLink
from mtdosp_solver import StochasticNetwork, mtdosp_assignment


def objective(state_links: list[StateLink], q: np.ndarray, tolls: np.ndarray, lambda_value: float) -> float:
    """Calculate objective function: sum of link integrals + lambda * sum(mbar)"""
    n = len(state_links)
    x = q[:n]
    mbar = q[n:]
    link_part = sum(
        link.integral(flow, toll)
        for link, flow, toll in zip(state_links, x, tolls)
    )
    return float(link_part + lambda_value * np.sum(mbar))


def gradient(state_links: list[StateLink], q: np.ndarray, tolls: np.ndarray, lambda_value: float) -> np.ndarray:
    """Calculate gradient of objective function"""
    n = len(state_links)
    x = q[:n]
    grad_x = np.array([link.time(flow) for link, flow in zip(state_links, x)]) + tolls
    grad_m = np.full(n, lambda_value, dtype=float)
    return np.r_[grad_x, grad_m]


def hessian_diag(state_links: list[StateLink], q: np.ndarray) -> np.ndarray:
    """Calculate diagonal of Hessian matrix"""
    n = len(state_links)
    x = q[:n]
    return np.r_[np.array([link.derivative(flow) for link, flow in zip(state_links, x)]), np.zeros(n)]


def policy_cost(policy: Policy, grad: np.ndarray) -> float:
    """Calculate cost of a policy under current gradient"""
    n = policy.x.size
    return float(np.dot(grad[:n], policy.x) + np.dot(grad[n:], policy.mbar))


def linearized_assignment(
    policies: list[Policy],
    grad: np.ndarray,
    av_demand: float,
    rv_demand: float,
) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """
    Solve linearized assignment problem.

    Select AV-optimal and RV-optimal policies based on gradient,
    then allocate demand accordingly.

    Returns:
        - q_fw: Frank-Wolfe direction (combined flow)
        - av_costs: Cost of each policy for AV (link cost only)
        - rv_costs: Cost of each policy for RV (including information cost via mbar)
    """
    n = policies[0].x.size
    av_costs = {policy.name: float(np.dot(grad[:n], policy.x)) for policy in policies}
    rv_costs = {policy.name: policy_cost(policy, grad) for policy in policies}
    av_policy = min(policies, key=lambda policy: av_costs[policy.name])
    rv_policy = min(policies, key=lambda policy: rv_costs[policy.name])
    q_fw = np.zeros(2 * n, dtype=float)
    q_fw[:n] += av_demand * av_policy.x + rv_demand * rv_policy.x
    q_fw[n:] += rv_demand * rv_policy.mbar
    return q_fw, av_costs, rv_costs


def h_inner(a: np.ndarray, hdiag: np.ndarray, b: np.ndarray) -> float:
    """Inner product w.r.t. Hessian diagonal"""
    return float(np.dot(a * hdiag, b))


def bfw_auxiliary(
    q_current: np.ndarray,
    q_fw: np.ndarray,
    q_bfw_prev: np.ndarray,
    q_bfw_prev2: np.ndarray,
    d_bfw_prev: np.ndarray,
    d_bfw_prev2: np.ndarray,
    alpha_prev: float,
    hdiag: np.ndarray,
    iteration: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    BFW auxiliary variable and direction computation.

    Implements the bilinear acceleration scheme using previous two iterations.
    """
    d_fw = q_fw - q_current
    if iteration < 3:
        return q_fw, d_fw, 0.0, 0.0

    denom_mu = h_inner(d_bfw_prev2, hdiag, q_bfw_prev2 - q_bfw_prev)
    if abs(denom_mu) < 1e-14:
        return q_fw, d_fw, 0.0, 0.0
    mu = -h_inner(d_bfw_prev2, hdiag, d_fw) / denom_mu

    denom_nu = (alpha_prev - 1.0) * h_inner(d_bfw_prev, hdiag, d_bfw_prev)
    if abs(denom_nu) < 1e-14:
        return q_fw, d_fw, 0.0, 0.0
    nu = h_inner(d_bfw_prev, hdiag, d_fw + mu * alpha_prev * d_bfw_prev) / denom_nu

    denominator = 1.0 + mu + nu
    if denominator <= 1e-14 or mu < -1e-12 or nu < -1e-12:
        return q_fw, d_fw, 0.0, 0.0

    q_bfw = (q_fw + nu * q_bfw_prev + mu * q_bfw_prev2) / denominator
    d_bfw = q_bfw - q_current
    if np.any(q_bfw < -1e-9):
        return q_fw, d_fw, 0.0, 0.0
    return np.maximum(q_bfw, 0.0), d_bfw, mu, nu


def solve_bfw(
    state_links: list[StateLink],
    policies: list[Policy],
    total_demand: float,
    lambda_value: float,
    p_c: float,
    tolls: np.ndarray,
    max_iter: int,
    tolerance: float,
) -> BFWResult:
    """
    Solve BFW equilibrium problem.

    Args:
        state_links: List of network links with state information
        policies: List of choice policies (routes/strategies)
        total_demand: Total OD demand
        lambda_value: Weight on information cost (mbar)
        p_c: Proportion of AV (connected autonomous vehicles)
        tolls: Toll for each link
        max_iter: Maximum iterations
        tolerance: Relative gap threshold for convergence

    Returns:
        BFWResult with equilibrium solution
    """
    av_demand = p_c * total_demand
    rv_demand = (1.0 - p_c) * total_demand
    n = len(state_links)

    # Braess-like tiny networks are usually faster with scalar/original routines,
    # while larger networks benefit from vectorized kernels.
    if n <= 32:
        def objective_fn(q_vec: np.ndarray) -> float:
            return objective(state_links, q_vec, tolls, lambda_value)

        def gradient_fn(q_vec: np.ndarray) -> np.ndarray:
            return gradient(state_links, q_vec, tolls, lambda_value)

        def hessian_diag_fn(q_vec: np.ndarray) -> np.ndarray:
            return hessian_diag(state_links, q_vec)

        def assignment_fn(grad_vec: np.ndarray) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
            return linearized_assignment(policies, grad_vec, av_demand, rv_demand)
    else:
        free_flow_time = np.array([link.free_flow_time for link in state_links], dtype=float)
        b = np.array([link.b for link in state_links], dtype=float)
        power = np.array([link.power for link in state_links], dtype=float)
        capacity = np.array([link.capacity for link in state_links], dtype=float)
        positive_capacity = capacity > 0.0

        policy_names = [policy.name for policy in policies]
        policy_x_mat = np.vstack([policy.x for policy in policies])
        policy_m_mat = np.vstack([policy.mbar for policy in policies])

        def objective_fn(q_vec: np.ndarray) -> float:
            x = q_vec[:n]
            mbar = q_vec[n:]
            link_part = free_flow_time * x + tolls * x
            nonlinear = np.zeros(n, dtype=float)
            if np.any(positive_capacity):
                nonlinear[positive_capacity] = (
                    free_flow_time[positive_capacity]
                    * b[positive_capacity]
                    * np.power(x[positive_capacity], power[positive_capacity] + 1.0)
                    / (np.power(capacity[positive_capacity], power[positive_capacity]) * (power[positive_capacity] + 1.0))
                )
            return float(np.sum(link_part + nonlinear) + lambda_value * np.sum(mbar))

        def gradient_fn(q_vec: np.ndarray) -> np.ndarray:
            x = q_vec[:n]
            grad_x = free_flow_time.copy()
            if np.any(positive_capacity):
                grad_x[positive_capacity] *= (
                    1.0
                    + b[positive_capacity]
                    * np.power(x[positive_capacity] / capacity[positive_capacity], power[positive_capacity])
                )
            grad_x += tolls
            grad_m = np.full(n, lambda_value, dtype=float)
            return np.r_[grad_x, grad_m]

        def hessian_diag_fn(q_vec: np.ndarray) -> np.ndarray:
            x = q_vec[:n]
            hess_x = np.zeros(n, dtype=float)
            valid = positive_capacity & ((x > 0.0) | (power >= 1.0))
            if np.any(valid):
                hess_x[valid] = (
                    free_flow_time[valid]
                    * b[valid]
                    * power[valid]
                    * np.power(x[valid] / capacity[valid], power[valid] - 1.0)
                    / capacity[valid]
                )
            return np.r_[hess_x, np.zeros(n, dtype=float)]

        def assignment_fn(grad_vec: np.ndarray) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
            grad_x = grad_vec[:n]
            grad_m = grad_vec[n:]
            av_vals = policy_x_mat @ grad_x
            rv_vals = av_vals + policy_m_mat @ grad_m

            av_idx = int(np.argmin(av_vals))
            rv_idx = int(np.argmin(rv_vals))

            q_fw = np.zeros(2 * n, dtype=float)
            q_fw[:n] += av_demand * policy_x_mat[av_idx] + rv_demand * policy_x_mat[rv_idx]
            q_fw[n:] += rv_demand * policy_m_mat[rv_idx]

            av_costs = {name: float(val) for name, val in zip(policy_names, av_vals)}
            rv_costs = {name: float(val) for name, val in zip(policy_names, rv_vals)}
            return q_fw, av_costs, rv_costs

    q, _, _ = assignment_fn(gradient_fn(np.zeros(2 * n, dtype=float)))

    q_bfw_prev = q.copy()
    q_bfw_prev2 = q.copy()
    d_bfw_prev = np.zeros_like(q)
    d_bfw_prev2 = np.zeros_like(q)
    alpha_prev = 0.0
    best_lower_bound = -math.inf
    final_gap = math.inf
    av_costs: dict[str, float] = {}
    rv_costs: dict[str, float] = {}

    for iteration in range(1, max_iter + 1):
        grad = gradient_fn(q)
        q_fw, av_costs, rv_costs = assignment_fn(grad)
        current_obj = objective_fn(q)
        best_lower_bound = max(best_lower_bound, current_obj + float(np.dot(grad, q_fw - q)))
        if math.isfinite(best_lower_bound) and abs(best_lower_bound) > 1e-12:
            final_gap = max(0.0, (current_obj - best_lower_bound) / abs(best_lower_bound))
        else:
            final_gap = math.inf
        if final_gap <= tolerance:
            break

        hdiag = hessian_diag_fn(q)
        q_bfw, d_bfw, _, _ = bfw_auxiliary(
            q,
            q_fw,
            q_bfw_prev,
            q_bfw_prev2,
            d_bfw_prev,
            d_bfw_prev2,
            alpha_prev,
            hdiag,
            iteration,
        )

        def line_obj(alpha: float) -> float:
            return objective_fn(q + alpha * d_bfw)

        alpha = minimize_scalar(
            line_obj,
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-12, "maxiter": 200},
        ).x
        q = q + alpha * d_bfw
        q[q < 1e-12] = 0.0

        q_bfw_prev2 = q_bfw_prev
        q_bfw_prev = q_bfw
        d_bfw_prev2 = d_bfw_prev
        d_bfw_prev = d_bfw
        alpha_prev = alpha

    return BFWResult(
        lambda_value=lambda_value,
        p_c=p_c,
        q=q,
        objective=objective_fn(q),
        relative_gap=final_gap,
        iterations=iteration,
        policy_costs_av=av_costs,
        policy_costs_rv=rv_costs,
    )


def solve_bfw_mtdosp(
    state_links: list[StateLink],
    od_pairs: list[ODPair],
    lambda_value: float,
    p_c: float,
    tolls: np.ndarray,
    max_iter: int,
    tolerance: float,
) -> BFWResult:
    network = StochasticNetwork(state_links)
    n = len(state_links)
    free_flow_time = np.array([link.free_flow_time for link in state_links], dtype=float)
    b = np.array([link.b for link in state_links], dtype=float)
    power = np.array([link.power for link in state_links], dtype=float)
    capacity = np.array([link.capacity for link in state_links], dtype=float)
    positive_capacity = capacity > 0.0

    def objective_vec(q_vec: np.ndarray) -> float:
        x = q_vec[:n]
        mbar = q_vec[n:]
        link_part = free_flow_time * x + tolls * x
        nonlinear = np.zeros(n, dtype=float)
        if np.any(positive_capacity):
            nonlinear[positive_capacity] = (
                free_flow_time[positive_capacity]
                * b[positive_capacity]
                * np.power(x[positive_capacity], power[positive_capacity] + 1.0)
                / (np.power(capacity[positive_capacity], power[positive_capacity]) * (power[positive_capacity] + 1.0))
            )
        return float(np.sum(link_part + nonlinear) + lambda_value * np.sum(mbar))

    def gradient_vec(q_vec: np.ndarray) -> np.ndarray:
        x = q_vec[:n]
        grad_x = free_flow_time.copy()
        if np.any(positive_capacity):
            grad_x[positive_capacity] *= (
                1.0
                + b[positive_capacity]
                * np.power(x[positive_capacity] / capacity[positive_capacity], power[positive_capacity])
            )
        grad_x += tolls
        grad_m = np.full(n, lambda_value, dtype=float)
        return np.r_[grad_x, grad_m]

    def hessian_diag_vec(q_vec: np.ndarray) -> np.ndarray:
        x = q_vec[:n]
        hess_x = np.zeros(n, dtype=float)
        valid = positive_capacity & ((x > 0.0) | (power >= 1.0))
        if np.any(valid):
            hess_x[valid] = (
                free_flow_time[valid]
                * b[valid]
                * power[valid]
                * np.power(x[valid] / capacity[valid], power[valid] - 1.0)
                / capacity[valid]
            )
        return np.r_[hess_x, np.zeros(n, dtype=float)]

    q, _, _ = mtdosp_assignment(
        state_links,
        od_pairs,
        gradient_vec(np.zeros(2 * n, dtype=float)),
        lambda_value,
        p_c,
        network=network,
    )

    q_bfw_prev = q.copy()
    q_bfw_prev2 = q.copy()
    d_bfw_prev = np.zeros_like(q)
    d_bfw_prev2 = np.zeros_like(q)
    alpha_prev = 0.0
    best_lower_bound = -math.inf
    final_gap = math.inf
    av_costs: dict[str, float] = {}
    rv_costs: dict[str, float] = {}

    for iteration in range(1, max_iter + 1):
        grad = gradient_vec(q)
        q_fw, av_costs, rv_costs = mtdosp_assignment(
            state_links, od_pairs, grad, lambda_value, p_c, network=network
        )
        current_obj = objective_vec(q)
        best_lower_bound = max(
            best_lower_bound, current_obj + float(np.dot(grad, q_fw - q))
        )
        if math.isfinite(best_lower_bound) and abs(best_lower_bound) > 1e-12:
            final_gap = max(0.0, (current_obj - best_lower_bound) / abs(best_lower_bound))
        else:
            final_gap = math.inf
        if final_gap <= tolerance:
            break

        hdiag = hessian_diag_vec(q)
        q_bfw, d_bfw, _, _ = bfw_auxiliary(
            q,
            q_fw,
            q_bfw_prev,
            q_bfw_prev2,
            d_bfw_prev,
            d_bfw_prev2,
            alpha_prev,
            hdiag,
            iteration,
        )

        def line_obj(alpha: float) -> float:
            return objective_vec(q + alpha * d_bfw)

        alpha = minimize_scalar(
            line_obj,
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-12, "maxiter": 200},
        ).x
        q = q + alpha * d_bfw
        q[q < 1e-12] = 0.0

        q_bfw_prev2 = q_bfw_prev
        q_bfw_prev = q_bfw
        d_bfw_prev2 = d_bfw_prev
        d_bfw_prev = d_bfw
        alpha_prev = alpha

    return BFWResult(
        lambda_value=lambda_value,
        p_c=p_c,
        q=q,
        objective=objective_vec(q),
        relative_gap=final_gap,
        iterations=iteration,
        policy_costs_av=av_costs,
        policy_costs_rv=rv_costs,
    )

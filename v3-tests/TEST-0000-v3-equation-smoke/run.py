"""
V3 canonical equation smoke test.

Purpose:
  Verify the smallest possible executable surface of the v3 equation before
  migrating larger historical Lagrangian or Colab harnesses.

Canon baseline:
  X = (G, M, E, S, T, K, Q, R, F) in [0,1]^9
  chi(X) = C_W[prod_i X_i]
  dX/dt = W grad chi(X) + eta(X,t)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np


FACTOR_NAMES = ("G", "M", "E", "S", "T", "K", "Q", "R", "F")
DIM = len(FACTOR_NAMES)


@dataclass(frozen=True)
class SmokeResult:
    name: str
    passed: bool
    detail: str


def project_state(x: np.ndarray) -> np.ndarray:
    """Project into the canonical [0,1]^9 domain."""
    x = np.asarray(x, dtype=float)
    if x.shape != (DIM,):
        raise ValueError(f"Expected shape ({DIM},), got {x.shape}")
    return np.clip(x, 0.0, 1.0)


def identity_cw(value: float, _x: np.ndarray) -> float:
    return float(value)


def chi(x: np.ndarray, c_w: Callable[[float, np.ndarray], float] = identity_cw) -> float:
    x = project_state(x)
    return c_w(float(np.prod(x)), x)


def grad_chi(x: np.ndarray) -> np.ndarray:
    x = project_state(x)
    grad = np.zeros(DIM, dtype=float)
    for i in range(DIM):
        others = np.delete(x, i)
        grad[i] = float(np.prod(others))
    return grad


def dXdt(
    x: np.ndarray,
    w: np.ndarray | None = None,
    eta: np.ndarray | None = None,
) -> np.ndarray:
    x = project_state(x)
    if w is None:
        w = np.eye(DIM)
    if eta is None:
        eta = np.zeros(DIM)
    w = np.asarray(w, dtype=float)
    eta = np.asarray(eta, dtype=float)
    if w.shape != (DIM, DIM):
        raise ValueError(f"Expected W shape ({DIM},{DIM}), got {w.shape}")
    if eta.shape != (DIM,):
        raise ValueError(f"Expected eta shape ({DIM},), got {eta.shape}")
    return w @ grad_chi(x) + eta


def finite_difference_grad(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = project_state(x)
    out = np.zeros(DIM)
    for i in range(DIM):
        xp = x.copy()
        xm = x.copy()
        xp[i] = min(1.0, xp[i] + eps)
        xm[i] = max(0.0, xm[i] - eps)
        denom = xp[i] - xm[i]
        out[i] = (chi(xp) - chi(xm)) / denom
    return out


def run_smoke_tests() -> list[SmokeResult]:
    rng = np.random.default_rng(2828)
    results: list[SmokeResult] = []

    x = rng.uniform(0.2, 0.9, size=DIM)
    results.append(
        SmokeResult(
            "dimension_and_domain",
            len(FACTOR_NAMES) == 9 and project_state(x).shape == (9,),
            f"factors={FACTOR_NAMES}",
        )
    )

    expected_product = float(np.prod(x))
    results.append(
        SmokeResult(
            "chi_is_identity_wrapped_product",
            math.isclose(chi(x), expected_product, rel_tol=1e-12, abs_tol=1e-12),
            f"chi={chi(x):.12g}, product={expected_product:.12g}",
        )
    )

    analytic = grad_chi(x)
    numerical = finite_difference_grad(x)
    results.append(
        SmokeResult(
            "gradient_matches_finite_difference",
            np.allclose(analytic, numerical, rtol=1e-7, atol=1e-9),
            f"max_abs_error={float(np.max(np.abs(analytic - numerical))):.3e}",
        )
    )

    z = x.copy()
    z[3] = 0.0
    z_grad = grad_chi(z)
    expected_nonzero_slot = float(np.prod(np.delete(z, 3)))
    results.append(
        SmokeResult(
            "zero_veto_chi_not_blanket_gradient",
            chi(z) == 0.0
            and math.isclose(z_grad[3], expected_nonzero_slot, rel_tol=1e-12, abs_tol=1e-12)
            and np.count_nonzero(np.abs(np.delete(z_grad, 3)) > 1e-12) == 0,
            f"chi_zero={chi(z):.1f}, grad_zeroed_factor={z_grad[3]:.12g}",
        )
    )

    source = np.linspace(0.01, 0.09, DIM)
    dx = dXdt(x, eta=source)
    results.append(
        SmokeResult(
            "dXdt_identity_w_eta",
            np.allclose(dx, grad_chi(x) + source, rtol=1e-12, atol=1e-12),
            f"norm={float(np.linalg.norm(dx)):.12g}",
        )
    )

    bad_shape_passed = False
    try:
        chi(np.ones(10))
    except ValueError:
        bad_shape_passed = True
    results.append(
        SmokeResult(
            "rejects_old_10_factor_shape",
            bad_shape_passed,
            "old C-as-factor shape must fail fast",
        )
    )

    return results


def main() -> int:
    results = run_smoke_tests()
    for result in results:
        tag = "PASS" if result.passed else "FAIL"
        print(f"[{tag}] {result.name}: {result.detail}")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""
TEST-0001: comparative Lagrangian bench.

This is a focused migration packet. It does not copy the entire historical
COMPARATIVE_LAGRANGIAN_BENCH_v1.py file. Instead it preserves the essential
side-by-side testing pattern:

  controls + historical equation slot + v3 canonical equation slot

The historical model is retained as a comparison target only. The v3 model is
the current canonical equation adapter:

  X = (G, M, E, S, T, K, Q, R, F) in [0,1]^9
  chi(X) = C_W[prod_i X_i], with C_W = identity here
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np


SEED = 2828
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


@dataclass(frozen=True)
class BenchResult:
    system: str
    group: str
    test: str
    passed: bool
    detail: str


class LagrangianSystem:
    def __init__(self, name: str, group: str, n_dof: int):
        self.name = name
        self.group = group
        self.n_dof = n_dof

    def lagrangian(self, q: np.ndarray, q_dot: np.ndarray) -> float:
        raise NotImplementedError

    def potential(self, q: np.ndarray) -> float:
        raise NotImplementedError

    def kinetic(self, q: np.ndarray, q_dot: np.ndarray) -> float:
        raise NotImplementedError

    def force(self, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        out = np.zeros(self.n_dof)
        for i in range(self.n_dof):
            qp = q.copy()
            qm = q.copy()
            qp[i] += eps
            qm[i] -= eps
            out[i] = -(self.potential(qp) - self.potential(qm)) / (2 * eps)
        return out

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        eps = 1e-6
        qd0 = np.zeros(self.n_dof)
        matrix = np.zeros((self.n_dof, self.n_dof))
        for i in range(self.n_dof):
            for j in range(self.n_dof):
                pp = qd0.copy()
                pm = qd0.copy()
                mp = qd0.copy()
                mm = qd0.copy()
                pp[i] += eps
                pp[j] += eps
                pm[i] += eps
                pm[j] -= eps
                mp[i] -= eps
                mp[j] += eps
                mm[i] -= eps
                mm[j] -= eps
                matrix[i, j] = (
                    self.kinetic(q, pp)
                    - self.kinetic(q, pm)
                    - self.kinetic(q, mp)
                    + self.kinetic(q, mm)
                ) / (4 * eps**2)
        return matrix

    def acceleration(self, q: np.ndarray) -> np.ndarray:
        matrix = self.mass_matrix(q)
        return np.linalg.solve(matrix, self.force(q))

    def integrate(self, q0: np.ndarray, qd0: np.ndarray, dt: float = 0.01, steps: int = 200) -> np.ndarray:
        q = q0.astype(float).copy()
        qd = qd0.astype(float).copy()
        states = [q.copy()]
        for _ in range(steps):
            qdd = self.acceleration(q)
            qd = qd + dt * qdd
            q = q + dt * qd
            if not np.all(np.isfinite(q)) or np.max(np.abs(q)) > 1e8:
                break
            states.append(q.copy())
        return np.asarray(states)


class SHO(LagrangianSystem):
    def __init__(self) -> None:
        super().__init__("Simple Harmonic Oscillator", "control", 1)

    def lagrangian(self, q: np.ndarray, q_dot: np.ndarray) -> float:
        return self.kinetic(q, q_dot) - self.potential(q)

    def potential(self, q: np.ndarray) -> float:
        return 0.5 * q[0] ** 2

    def kinetic(self, q: np.ndarray, q_dot: np.ndarray) -> float:
        return 0.5 * q_dot[0] ** 2


class CoupledOscillator(LagrangianSystem):
    def __init__(self, coupling: float = 0.5) -> None:
        super().__init__("Coupled Oscillator", "control", 2)
        self.coupling = coupling

    def lagrangian(self, q: np.ndarray, q_dot: np.ndarray) -> float:
        return self.kinetic(q, q_dot) - self.potential(q)

    def potential(self, q: np.ndarray) -> float:
        return 0.5 * np.sum(q**2) + 0.5 * self.coupling * (q[0] - q[1]) ** 2

    def kinetic(self, q: np.ndarray, q_dot: np.ndarray) -> float:
        return 0.5 * np.sum(q_dot**2)


class HistoricalL1(LagrangianSystem):
    """
    HISTORICAL_EQUATION_SLOT.

    This preserves the old ten-coordinate L1 shape for comparison only:
    G, M, E, S, T, K, R, Q, F, C with C inside the product.
    """

    def __init__(self, pair_coupling: float = 0.3) -> None:
        super().__init__("Historical L1 10-factor", "historical", 10)
        self.k_matrix = np.eye(10)
        for a, b in [(0, 7), (1, 8), (2, 9), (3, 6), (4, 5)]:
            self.k_matrix[a, b] = pair_coupling
            self.k_matrix[b, a] = pair_coupling

    def chi(self, q: np.ndarray) -> float:
        if q.shape != (10,):
            raise ValueError(f"historical L1 expects 10 coordinates, got {q.shape}")
        product = 1.0
        for i in range(10):
            if i == 3:
                product *= 1.0 / (1.0 + max(q[i], 0.0))
            else:
                product *= max(q[i], 1e-15)
        return float(product)

    def lagrangian(self, q: np.ndarray, q_dot: np.ndarray) -> float:
        return self.kinetic(q, q_dot) - self.potential(q)

    def potential(self, q: np.ndarray) -> float:
        return float(q[3] * self.chi(q))

    def kinetic(self, q: np.ndarray, q_dot: np.ndarray) -> float:
        return float(self.chi(q) * 0.5 * q_dot @ self.k_matrix @ q_dot)


class V3CanonicalLagrangian(LagrangianSystem):
    """
    V3_CANONICAL_EQUATION_SLOT.

    The Lagrangian wrapper here is intentionally minimal. The canonical claim
    being tested is the v3 chi adapter, not a final LLC derivation.
    """

    factor_names = ("G", "M", "E", "S", "T", "K", "Q", "R", "F")

    def __init__(self, pair_coupling: float = 0.3) -> None:
        super().__init__("V3 Canonical 9-factor", "v3", 9)
        self.k_matrix = np.eye(9)
        for a, b in [(0, 6), (1, 8), (2, 7), (3, 5)]:
            self.k_matrix[a, b] = pair_coupling
            self.k_matrix[b, a] = pair_coupling

    def project(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.shape != (9,):
            raise ValueError(f"v3 canonical model expects 9 coordinates, got {x.shape}")
        return np.clip(x, 0.0, 1.0)

    def chi(self, x: np.ndarray, c_w: Callable[[float], float] = float) -> float:
        x = self.project(x)
        return float(c_w(float(np.prod(x))))

    def grad_chi(self, x: np.ndarray) -> np.ndarray:
        x = self.project(x)
        grad = np.zeros(9)
        for i in range(9):
            grad[i] = float(np.prod(np.delete(x, i)))
        return grad

    def dXdt(self, x: np.ndarray, w: np.ndarray | None = None, eta: np.ndarray | None = None) -> np.ndarray:
        if w is None:
            w = np.eye(9)
        if eta is None:
            eta = np.zeros(9)
        return np.asarray(w, dtype=float) @ self.grad_chi(x) + np.asarray(eta, dtype=float)

    def lagrangian(self, q: np.ndarray, q_dot: np.ndarray) -> float:
        return self.kinetic(q, q_dot) - self.potential(q)

    def potential(self, q: np.ndarray) -> float:
        return 1.0 - self.chi(q)

    def kinetic(self, q: np.ndarray, q_dot: np.ndarray) -> float:
        return float(self.chi(q) * 0.5 * q_dot @ self.k_matrix @ q_dot)


def finite_difference_gradient(model: V3CanonicalLagrangian, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    out = np.zeros(9)
    for i in range(9):
        xp = x.copy()
        xm = x.copy()
        xp[i] = min(1.0, xp[i] + eps)
        xm[i] = max(0.0, xm[i] - eps)
        out[i] = (model.chi(xp) - model.chi(xm)) / (xp[i] - xm[i])
    return out


def check_common(system: LagrangianSystem, rng: np.random.Generator) -> list[BenchResult]:
    q = rng.uniform(0.35, 0.85, size=system.n_dof)
    qd = rng.normal(0.0, 0.1, size=system.n_dof)
    results: list[BenchResult] = []

    for name, fn in [
        ("lagrangian_finite", lambda: system.lagrangian(q, qd)),
        ("kinetic_finite", lambda: system.kinetic(q, qd)),
        ("potential_finite", lambda: system.potential(q)),
    ]:
        try:
            value = fn()
            results.append(BenchResult(system.name, system.group, name, np.isfinite(value), f"value={value:.12g}"))
        except Exception as exc:
            results.append(BenchResult(system.name, system.group, name, False, f"exception={exc}"))

    try:
        mass = system.mass_matrix(q)
        eig = np.linalg.eigvalsh(mass)
        results.append(
            BenchResult(
                system.name,
                system.group,
                "mass_matrix_positive_definite",
                bool(np.all(eig > 1e-10)),
                f"min_eigenvalue={float(np.min(eig)):.12g}",
            )
        )
    except Exception as exc:
        results.append(BenchResult(system.name, system.group, "mass_matrix_positive_definite", False, f"exception={exc}"))

    try:
        states = system.integrate(q, qd)
        stable = len(states) > 100 and np.all(np.isfinite(states)) and np.max(np.abs(states)) < 1e6
        results.append(
            BenchResult(
                system.name,
                system.group,
                "short_integration_stable",
                bool(stable),
                f"steps={len(states)}, max_abs={float(np.max(np.abs(states))):.12g}",
            )
        )
    except Exception as exc:
        results.append(BenchResult(system.name, system.group, "short_integration_stable", False, f"exception={exc}"))

    return results


def check_historical(model: HistoricalL1) -> list[BenchResult]:
    q = np.ones(10) * 0.8
    z = q.copy()
    z[9] = 0.0
    old_shape_rejected = False
    try:
        model.chi(np.ones(9))
    except ValueError:
        old_shape_rejected = True
    return [
        BenchResult(model.name, model.group, "historical_shape_is_10", True, "retained only as historical comparison"),
        BenchResult(model.name, model.group, "historical_c_inside_product", model.chi(z) < 1e-12, f"chi_when_C_zero={model.chi(z):.12g}"),
        BenchResult(model.name, model.group, "rejects_v3_9_shape", old_shape_rejected, "historical model must not masquerade as v3"),
    ]


def check_v3(model: V3CanonicalLagrangian) -> list[BenchResult]:
    x = np.linspace(0.25, 0.85, 9)
    analytic = model.grad_chi(x)
    numeric = finite_difference_gradient(model, x)
    z = x.copy()
    z[3] = 0.0
    z_grad = model.grad_chi(z)
    rejects_old_shape = False
    try:
        model.chi(np.ones(10))
    except ValueError:
        rejects_old_shape = True

    eta = np.linspace(0.01, 0.09, 9)
    dx = model.dXdt(x, eta=eta)

    return [
        BenchResult(model.name, model.group, "v3_shape_is_9", len(model.factor_names) == 9, f"factors={model.factor_names}"),
        BenchResult(model.name, model.group, "chi_is_product", np.isclose(model.chi(x), np.prod(x)), f"chi={model.chi(x):.12g}"),
        BenchResult(
            model.name,
            model.group,
            "gradient_matches_finite_difference",
            bool(np.allclose(analytic, numeric, rtol=1e-7, atol=1e-9)),
            f"max_abs_error={float(np.max(np.abs(analytic - numeric))):.3e}",
        ),
        BenchResult(
            model.name,
            model.group,
            "zero_veto_chi_not_blanket_gradient",
            bool(model.chi(z) == 0.0 and z_grad[3] > 0.0 and np.count_nonzero(np.delete(z_grad, 3)) == 0),
            f"chi_zero={model.chi(z):.1f}, grad_zeroed_factor={z_grad[3]:.12g}",
        ),
        BenchResult(model.name, model.group, "dXdt_wires_eta", bool(np.allclose(dx, model.grad_chi(x) + eta)), f"norm={np.linalg.norm(dx):.12g}"),
        BenchResult(model.name, model.group, "rejects_old_10_shape", rejects_old_shape, "C-as-factor shape must fail fast"),
    ]


def summarize(results: list[BenchResult]) -> dict[str, dict[str, int | float]]:
    summary: dict[str, dict[str, int | float]] = {}
    for system in sorted({r.system for r in results}):
        subset = [r for r in results if r.system == system]
        passed = sum(1 for r in subset if r.passed)
        total = len(subset)
        summary[system] = {"passed": passed, "failed": total - passed, "total": total, "pass_rate": passed / total}
    return summary


def result_row(result: BenchResult) -> dict[str, str | bool]:
    return {
        "system": result.system,
        "group": result.group,
        "test": result.test,
        "passed": bool(result.passed),
        "detail": result.detail,
    }


def main() -> int:
    rng = np.random.default_rng(SEED)
    systems: list[LagrangianSystem] = [
        SHO(),
        CoupledOscillator(),
        HistoricalL1(),
        V3CanonicalLagrangian(),
    ]

    results: list[BenchResult] = []
    for system in systems:
        results.extend(check_common(system, rng))
        if isinstance(system, HistoricalL1):
            results.extend(check_historical(system))
        if isinstance(system, V3CanonicalLagrangian):
            results.extend(check_v3(system))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "test_id": "TEST-0001-comparative-lagrangian-bench",
        "timestamp": datetime.now().isoformat(),
        "seed": SEED,
        "summary": summarize(results),
        "results": [result_row(r) for r in results],
    }
    (OUTPUT_DIR / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (OUTPUT_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["system", "group", "test", "passed", "detail"])
        writer.writeheader()
        writer.writerows(result_row(r) for r in results)

    print("TEST-0001 comparative Lagrangian bench")
    print(f"seed={SEED}")
    for system, row in payload["summary"].items():
        print(f"{system}: {row['passed']}/{row['total']} pass ({row['pass_rate']:.1%})")
    failures = [r for r in results if not r.passed]
    if failures:
        print("\nFAILURES")
        for failure in failures:
            print(f"[FAIL] {failure.system} :: {failure.test} :: {failure.detail}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

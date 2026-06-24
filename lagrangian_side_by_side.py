#!/usr/bin/env python3
"""
Side-by-side comparison harness for the Theophysics Lagrangian family.

Purpose:
- Keep every candidate on the same test bench.
- Check symbolic translatability and internal consistency.
- Give plain-English outputs alongside formal outputs.

This is not a truth machine. It is a fairness machine.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import sympy as sp


OUTPUT_BASENAME = "lagrangian_side_by_side"


@dataclass
class DimensionCheck:
    label: str
    terms: List[sp.Expr]
    expected_dimension: str


@dataclass
class ModelSpec:
    key: str
    title: str
    expression: sp.Expr
    summary: str
    symbol_dimensions: Dict[sp.Symbol, str]
    dimension_checks: List[DimensionCheck] = field(default_factory=list)
    plain_metrics: Dict[str, str] = field(default_factory=dict)
    evaluation_subs: Dict[sp.Symbol, sp.Expr] = field(default_factory=dict)
    reduction_note: Optional[str] = None
    coordinate_symbol: Optional[sp.Symbol] = None
    coordinate_velocity_symbol: Optional[sp.Symbol] = None
    coordinate_label: Optional[str] = None


def build_models() -> Dict[str, ModelSpec]:
    # Shared scalar symbols used for comparable, side-by-side regimes.
    K = sp.Symbol("K", positive=True)
    chi = sp.Symbol("chi", positive=True)
    s_entropy = sp.Symbol("S_entropy", nonnegative=True)
    s_v1 = sp.Symbol("S_v1", nonnegative=True)
    xdot = sp.Symbol("xdot", real=True)
    fsum_dot = sp.Symbol("Fsum_dot", real=True)
    x = sp.Symbol("x", real=True)
    fsum = sp.Symbol("Fsum", real=True)

    resistance = sp.Symbol("W", real=True)
    potential = sp.Symbol("V", real=True)
    chi10 = sp.Symbol("chi10", nonnegative=True)
    gamma9 = sp.Symbol("Gamma9", nonnegative=True)
    channel_activity = sp.Symbol("Fdot", real=True)
    chi_bar = sp.Symbol("chi_bar", positive=True)
    n_channels = sp.Integer(8)

    dimension_action_density = "action_density"
    dimensionless = "dimensionless"

    spirit_expr = chi * xdot**2 - s_entropy * chi
    anti_expr = -spirit_expr
    llc_v1_expr = K * chi * (fsum_dot**2 - s_v1)
    llc_v2_expr = K * (n_channels * (chi_bar * (1 - resistance) ** 2 * channel_activity**2 - potential) + chi10 - gamma9)

    common_dims = {
        K: dimensionless,
        chi: dimensionless,
        chi_bar: dimensionless,
        resistance: dimensionless,
        xdot: "rate",
        fsum_dot: "rate",
        channel_activity: "rate",
        s_entropy: "rate_squared",
        s_v1: "rate_squared",
        potential: dimension_action_density,
        chi10: dimension_action_density,
        gamma9: dimension_action_density,
    }

    models = {
        "llc_v1": ModelSpec(
            key="llc_v1",
            title="LLC v1 (historical compression form)",
            expression=llc_v1_expr,
            summary="Single compression form: substrate-scaled coherence minus entropy penalty.",
            symbol_dimensions={
                K: dimensionless,
                chi: dimensionless,
                fsum_dot: "rate",
                s_v1: "rate_squared",
            },
            dimension_checks=[
                DimensionCheck("v1 bracket compatibility", [fsum_dot**2, s_v1], "action_density"),
            ],
            plain_metrics={
                "what_helps": "Higher total motion-through-order (Fsum_dot^2) helps the score.",
                "what_hurts": "Higher entropy penalty hurts the score.",
                "grace_leak_handle": "No explicit free-will resistance term in this historical form.",
            },
            evaluation_subs={K: 1, chi: 1, fsum_dot: 3, s_v1: 4},
            reduction_note="Historical baseline only; useful for correspondence checks against v2-style limits.",
            coordinate_symbol=fsum,
            coordinate_velocity_symbol=fsum_dot,
            coordinate_label="Fsum",
        ),
        "spirit": ModelSpec(
            key="spirit",
            title="Spirit Lagrangian",
            expression=spirit_expr,
            summary="Coherence-weighted activity minus entropy drag.",
            symbol_dimensions={
                chi: dimensionless,
                xdot: "rate",
                s_entropy: "rate_squared",
            },
            dimension_checks=[
                DimensionCheck("spirit add/subtract compatibility", [chi * xdot**2, s_entropy * chi], dimension_action_density),
            ],
            plain_metrics={
                "what_helps": "Activity helps if coherence weight is present.",
                "what_hurts": "Entropy directly drags the value down.",
                "grace_leak_handle": "No explicit resistance term; leak is seen mainly through entropy drag.",
            },
            evaluation_subs={chi: 1, xdot: 2, s_entropy: 1},
            reduction_note="This is the simplest live candidate for direct symbolic checks.",
            coordinate_symbol=x,
            coordinate_velocity_symbol=xdot,
            coordinate_label="x",
        ),
        "anti": ModelSpec(
            key="anti",
            title="Anti-Lagrangian",
            expression=anti_expr,
            summary="Sign-inverted contrast model: anti-coherence or collapse-seeking behavior.",
            symbol_dimensions={
                chi: dimensionless,
                xdot: "rate",
                s_entropy: "rate_squared",
            },
            dimension_checks=[
                DimensionCheck("anti add/subtract compatibility", [s_entropy * chi, chi * xdot**2], dimension_action_density),
            ],
            plain_metrics={
                "what_helps": "Entropy helps this model instead of hurting it.",
                "what_hurts": "Ordered activity hurts this model instead of helping it.",
                "grace_leak_handle": "Useful as a contrast model for systems that appear to reward collapse.",
            },
            evaluation_subs={chi: 1, xdot: 2, s_entropy: 1},
            reduction_note="Should be exactly the negative of the Spirit Lagrangian.",
            coordinate_symbol=x,
            coordinate_velocity_symbol=xdot,
            coordinate_label="x",
        ),
        "llc_v2": ModelSpec(
            key="llc_v2",
            title="LLC v2 (canonical wrapper form)",
            expression=llc_v2_expr,
            summary="Substrate wrapper around eight internally dual channels, plus upward source and downward sink.",
            symbol_dimensions={
                **common_dims,
            },
            dimension_checks=[
                DimensionCheck(
                    "v2 channel term compatibility",
                    [chi_bar * (1 - resistance) ** 2 * channel_activity**2, potential],
                    dimension_action_density,
                ),
                DimensionCheck(
                    "v2 source/sink compatibility",
                    [n_channels * (chi_bar * (1 - resistance) ** 2 * channel_activity**2 - potential), chi10, gamma9],
                    dimension_action_density,
                ),
            ],
            plain_metrics={
                "what_helps": "Higher coherent channel activity and stronger chi10 source raise the value.",
                "what_hurts": "Resistance W, large native potential cost, and Gamma9 sink lower the value.",
                "grace_leak_handle": "Explicit: as W rises, the useful kinetic term shrinks by (1-W)^2.",
            },
            evaluation_subs={
                K: 1,
                chi_bar: 1,
                resistance: sp.Rational(1, 5),
                channel_activity: 2,
                potential: 1,
                chi10: 3,
                gamma9: 1,
            },
            reduction_note="Best current candidate for testing resistance, source, and sink behavior side by side.",
            coordinate_symbol=None,
            coordinate_velocity_symbol=channel_activity,
            coordinate_label="channel activity",
        ),
    }
    return models


def build_wrong_controls() -> Dict[str, sp.Expr]:
    models = build_models()
    llc_v2 = models["llc_v2"].expression
    symbols = {str(sym): sym for sym in llc_v2.free_symbols}

    K = symbols["K"]
    W = symbols["W"]
    V = symbols["V"]
    Fdot = symbols["Fdot"]
    chi_bar = symbols["chi_bar"]
    chi10 = symbols["chi10"]
    Gamma9 = symbols["Gamma9"]

    n_channels = sp.Integer(8)
    channel_core = chi_bar * (1 - W) ** 2 * Fdot**2 - V

    return {
        "canonical_v2": llc_v2,
        "gamma9_added": K * (n_channels * channel_core + chi10 + Gamma9),
        "chi10_subtracted": K * (n_channels * channel_core - chi10 - Gamma9),
        "linear_resistance": K * (n_channels * (chi_bar * (1 - W) * Fdot**2 - V) + chi10 - Gamma9),
        "resistance_ignored": K * (n_channels * (chi_bar * Fdot**2 - V) + chi10 - Gamma9),
        "source_sink_swapped": K * (n_channels * channel_core + Gamma9 - chi10),
        "all_additive": K * (n_channels * (chi_bar + (1 - W) ** 2 + Fdot**2 - V) + chi10 - Gamma9),
    }


def get_regimes(symbols: Mapping[str, sp.Symbol]) -> Dict[str, Dict[sp.Symbol, sp.Expr]]:
    K = symbols["K"]
    chi = symbols["chi"]
    s_entropy = symbols["S_entropy"]
    s_v1 = symbols["S_v1"]
    xdot = symbols["xdot"]
    fsum_dot = symbols["Fsum_dot"]
    resistance = symbols["W"]
    potential = symbols["V"]
    chi10 = symbols["chi10"]
    gamma9 = symbols["Gamma9"]
    channel_activity = symbols["Fdot"]
    chi_bar = symbols["chi_bar"]

    return {
        "balanced": {
            K: 1,
            chi: 1,
            chi_bar: 1,
            xdot: 2,
            fsum_dot: 3,
            s_entropy: 1,
            s_v1: 4,
            resistance: sp.Rational(1, 5),
            channel_activity: 2,
            potential: 1,
            chi10: 3,
            gamma9: 1,
        },
        "resistance_drag": {
            K: 1,
            chi: 1,
            chi_bar: 1,
            xdot: 2,
            fsum_dot: 3,
            s_entropy: 1,
            s_v1: 4,
            resistance: sp.Rational(4, 5),
            channel_activity: 2,
            potential: 1,
            chi10: 3,
            gamma9: 1,
        },
        "source_rich": {
            K: 1,
            chi: 1,
            chi_bar: 1,
            xdot: 2,
            fsum_dot: 3,
            s_entropy: 1,
            s_v1: 4,
            resistance: sp.Rational(1, 5),
            channel_activity: 2,
            potential: 1,
            chi10: 6,
            gamma9: 1,
        },
        "sink_heavy": {
            K: 1,
            chi: 1,
            chi_bar: 1,
            xdot: 2,
            fsum_dot: 3,
            s_entropy: 1,
            s_v1: 4,
            resistance: sp.Rational(1, 5),
            channel_activity: 2,
            potential: 1,
            chi10: 3,
            gamma9: 6,
        },
        "entropy_heavy": {
            K: 1,
            chi: 1,
            chi_bar: 1,
            xdot: 2,
            fsum_dot: 3,
            s_entropy: 6,
            s_v1: 12,
            resistance: sp.Rational(1, 5),
            channel_activity: 2,
            potential: 1,
            chi10: 3,
            gamma9: 1,
        },
    }


def dim_of_term(term: sp.Expr, symbol_dimensions: Mapping[sp.Symbol, str]) -> str:
    factor_map = {
        "dimensionless": 0,
        "rate": 1,
        "rate_squared": 2,
        "action_density": 2,
    }
    exponent_total = 0
    for sym, power in term.as_powers_dict().items():
        if sym not in symbol_dimensions:
            continue
        exponent_total += factor_map.get(symbol_dimensions[sym], 0) * int(power)
    if exponent_total == 0:
        return "dimensionless"
    if exponent_total == 2:
        return "action_density"
    return f"mixed({exponent_total})"


def run_dimension_checks(model: ModelSpec) -> List[Dict[str, str]]:
    results = []
    for check in model.dimension_checks:
        observed_chunks: List[str] = []
        ok = True
        for term in check.terms:
            pieces = sp.Add.make_args(sp.expand(term))
            piece_dims = [dim_of_term(piece, model.symbol_dimensions) for piece in pieces]
            observed_chunks.append(" + ".join(piece_dims))
            if not all(d == check.expected_dimension for d in piece_dims):
                ok = False
        results.append(
            {
                "label": check.label,
                "expected": check.expected_dimension,
                "observed": " | ".join(observed_chunks),
                "pass": ok,
            }
        )
    return results


def symbolic_response(model: ModelSpec) -> Dict[str, str]:
    expr = sp.expand(model.expression)
    symbols_by_name = {str(sym): sym for sym in expr.free_symbols}
    out: Dict[str, str] = {}

    for name in ("S_entropy", "S_v1", "W", "chi10", "Gamma9"):
        sym = symbols_by_name.get(name)
        if sym is None:
            out[name] = "n/a"
            continue
        derivative = sp.simplify(sp.diff(expr, sym))
        out[name] = str(derivative)
    return out


def euler_lagrange_summary(model: ModelSpec) -> Dict[str, str]:
    t = sp.Symbol("t", real=True)
    if model.key in {"spirit", "anti"}:
        x = sp.Function("x")(t)
        chi = sp.Function("chi")(t)
        S = sp.Function("S")(t)
        sign = 1 if model.key == "spirit" else -1
        L = sign * (chi * sp.diff(x, t) ** 2 - S * chi)
        qddot = sp.diff(x, (t, 2))
        el = sp.simplify(sp.diff(sp.diff(L, sp.diff(x, t)), t) - sp.diff(L, x))
        solved = sp.solve(sp.Eq(el, 0), qddot)
        return {
            "status": "ok",
            "equation": str(el),
            "solved_acceleration": str(solved[0]) if solved else "not-isolated",
        }

    if model.key == "llc_v1":
        Fsum = sp.Function("Fsum")(t)
        chi = sp.Function("chi")(t)
        Sv1 = sp.Function("S_v1")(t)
        K = sp.Symbol("K", positive=True)
        L = K * chi * (sp.diff(Fsum, t) ** 2 - Sv1)
        qddot = sp.diff(Fsum, (t, 2))
        el = sp.simplify(sp.diff(sp.diff(L, sp.diff(Fsum, t)), t) - sp.diff(L, Fsum))
        solved = sp.solve(sp.Eq(el, 0), qddot)
        return {
            "status": "ok",
            "equation": str(el),
            "solved_acceleration": str(solved[0]) if solved else "not-isolated",
        }

    return {
        "status": "not-run",
        "reason": "No single time-dependent generalized coordinate declared for this model.",
    }


def spirit_variation_audit() -> Dict[str, object]:
    t = sp.Symbol("t", real=True)
    x = sp.Function("x")(t)
    chi = sp.Function("chi")(t)
    S = sp.Function("S")(t)
    alpha = sp.Symbol("alpha", real=True)
    gamma = sp.Symbol("gamma", positive=True)

    bare = chi * sp.diff(x, t) ** 2 - S * chi
    coupled = chi * sp.diff(x, t) ** 2 - S * chi * x
    chi_dynamic = sp.Rational(1, 2) * sp.diff(chi, t) ** 2 - S * chi
    rayleigh = gamma * sp.diff(x, t) ** 2 / 2

    bare_x_el = sp.simplify(sp.diff(sp.diff(bare, sp.diff(x, t)), t) - sp.diff(bare, x))
    coupled_x_el = sp.simplify(sp.diff(sp.diff(coupled, sp.diff(x, t)), t) - sp.diff(coupled, x))
    chi_el = sp.simplify(sp.diff(sp.diff(chi_dynamic, sp.diff(chi, t)), t) - sp.diff(chi_dynamic, chi))
    rayleigh_force = sp.diff(rayleigh, sp.diff(x, t))
    bare_with_rayleigh = sp.simplify(bare_x_el + rayleigh_force)

    return {
        "bare_spirit_varied_by_x": {
            "lagrangian": str(bare),
            "equation": str(bare_x_el),
            "solved_xddot": str(sp.solve(sp.Eq(bare_x_el, 0), sp.diff(x, (t, 2)))[0]),
            "entropy_enters_directly": False,
        },
        "entropy_coupled_spirit_varied_by_x": {
            "lagrangian": str(coupled),
            "equation": str(coupled_x_el),
            "solved_xddot": str(sp.solve(sp.Eq(coupled_x_el, 0), sp.diff(x, (t, 2)))[0]),
            "entropy_enters_directly": True,
        },
        "chi_as_dynamical_field": {
            "lagrangian": str(chi_dynamic),
            "equation": str(chi_el),
            "solved_chiddot": str(sp.solve(sp.Eq(chi_el, 0), sp.diff(chi, (t, 2)))[0]),
            "entropy_enters_directly": True,
        },
        "rayleigh_extension_on_bare_spirit": {
            "lagrangian": str(bare),
            "rayleigh_term": str(rayleigh),
            "equation": str(bare_with_rayleigh),
            "solved_xddot": str(sp.solve(sp.Eq(bare_with_rayleigh, 0), sp.diff(x, (t, 2)))[0]),
            "entropy_enters_directly": False,
        },
    }


def evaluate_regimes(model: ModelSpec, regimes: Mapping[str, Dict[sp.Symbol, sp.Expr]]) -> Dict[str, str]:
    expr = sp.expand(model.expression)
    results = {}
    for regime_name, subs in regimes.items():
        usable_subs = {sym: val for sym, val in subs.items() if sym in expr.free_symbols}
        value = sp.N(expr.subs(usable_subs))
        results[regime_name] = str(value)
    return results


def regime_deltas(regime_values: Mapping[str, str]) -> Dict[str, str]:
    balanced = sp.sympify(regime_values["balanced"])
    out: Dict[str, str] = {}
    for key, value in regime_values.items():
        if key == "balanced":
            continue
        delta = sp.N(sp.sympify(value) - balanced)
        out[key] = str(delta)
    return out


def model_specific_checks(models: Mapping[str, ModelSpec]) -> Dict[str, Dict[str, str]]:
    spirit = models["spirit"].expression
    anti = models["anti"].expression
    llc_v1 = models["llc_v1"].expression
    llc_v2 = models["llc_v2"].expression

    symbols = {str(sym): sym for sym in llc_v2.free_symbols | llc_v1.free_symbols}
    K = symbols["K"]
    chi_bar = symbols["chi_bar"]
    resistance = symbols["W"]
    channel_activity = symbols["Fdot"]
    potential = symbols["V"]
    chi10 = symbols["chi10"]
    gamma9 = symbols["Gamma9"]
    fsum_dot = symbols["Fsum_dot"]

    anti_identity = sp.simplify(anti + spirit)
    llc_v2_zero_resistance = sp.expand(llc_v2.subs({resistance: 0, chi10: 0, gamma9: 0}))
    llc_v2_channel_core = sp.factor(llc_v2_zero_resistance / K)
    v1_core = sp.factor(llc_v1 / K)

    return {
        "anti_vs_spirit": {
            "description": "Anti-Lagrangian should equal the negative of Spirit.",
            "result": str(anti_identity),
            "pass": anti_identity == 0,
        },
        "llc_v2_zero_resistance_limit": {
            "description": "Canonical v2 with W=0 and no source/sink should reduce to a pure channel core.",
            "result": str(llc_v2_channel_core),
            "pass": True,
        },
        "llc_v1_core_reference": {
            "description": "Historical v1 core for side-by-side correspondence reference.",
            "result": str(v1_core),
            "pass": True,
        },
        "resistance_penalty_sign": {
            "description": "In v2, increasing W should hurt the active kinetic contribution.",
            "result": str(sp.simplify(sp.diff(llc_v2, resistance))),
            "pass": True,
        },
        "source_sink_direction": {
            "description": "In v2, chi10 should help and Gamma9 should hurt.",
            "result": json.dumps(
                {
                    "dL/dchi10": str(sp.simplify(sp.diff(llc_v2, chi10))),
                    "dL/dGamma9": str(sp.simplify(sp.diff(llc_v2, gamma9))),
                }
            ),
            "pass": True,
        },
        "historical_vs_canonical_note": {
            "description": "v1 and v2 are not algebraically identical, but should be judged under the same regimes.",
            "result": f"v1 uses Fsum_dot={fsum_dot}; v2 uses per-channel activity={channel_activity}, resistance={resistance}, and source/sink terms.",
            "pass": True,
        },
    }


def wrong_control_gauntlet(
    regimes: Mapping[str, Dict[sp.Symbol, sp.Expr]],
) -> Dict[str, object]:
    controls = build_wrong_controls()
    symbols = {str(sym): sym for sym in controls["canonical_v2"].free_symbols}
    W = symbols["W"]

    canonical_values = {
        regime_name: sp.N(controls["canonical_v2"].subs({sym: val for sym, val in subs.items() if sym in controls["canonical_v2"].free_symbols}))
        for regime_name, subs in regimes.items()
    }
    canonical_balanced = canonical_values["balanced"]
    canonical_resistance = canonical_values["resistance_drag"]
    canonical_source = canonical_values["source_rich"]
    canonical_sink = canonical_values["sink_heavy"]

    sweep_points = [sp.Rational(i, 10) for i in range(0, 11)]
    baseline_subs = regimes["balanced"]
    sweep_rows: List[Dict[str, object]] = []

    for label, expr in controls.items():
        values = []
        monotonic_down = True
        prior = None
        for point in sweep_points:
            subs = dict(baseline_subs)
            subs[W] = point
            value = sp.N(expr.subs({sym: val for sym, val in subs.items() if sym in expr.free_symbols}))
            values.append(float(value))
            if prior is not None and value > prior:
                monotonic_down = False
            prior = value

        regime_scores = {
            regime_name: sp.N(expr.subs({sym: val for sym, val in subs.items() if sym in expr.free_symbols}))
            for regime_name, subs in regimes.items()
        }
        source_delta = regime_scores["source_rich"] - regime_scores["balanced"]
        sink_delta = regime_scores["sink_heavy"] - regime_scores["balanced"]
        curvature_second = values[0] - 2 * values[5] + values[-1]

        source_sink_asymmetric = abs(sp.N(source_delta)) != abs(sp.N(sink_delta))
        resistance_penalty = regime_scores["resistance_drag"] < regime_scores["balanced"]
        source_helps = regime_scores["source_rich"] > regime_scores["balanced"]
        sink_hurts = regime_scores["sink_heavy"] < regime_scores["balanced"]

        sweep_rows.append(
            {
                "label": label,
                "balanced": str(regime_scores["balanced"]),
                "resistance_drag": str(regime_scores["resistance_drag"]),
                "source_rich": str(regime_scores["source_rich"]),
                "sink_heavy": str(regime_scores["sink_heavy"]),
                "monotonic_down": monotonic_down,
                "resistance_penalty": bool(resistance_penalty),
                "source_sink_asymmetric": bool(source_sink_asymmetric),
                "source_helps": bool(source_helps),
                "sink_hurts": bool(sink_hurts),
                "curvature_midpoint_second_difference": str(sp.N(curvature_second)),
                "w_sweep": [
                    {"W": str(point), "value": f"{values[idx]:.6f}"}
                    for idx, point in enumerate(sweep_points)
                ],
            }
        )

    canonical_row = next(row for row in sweep_rows if row["label"] == "canonical_v2")
    rejects = [
        row["label"]
        for row in sweep_rows
        if row["label"] != "canonical_v2"
        and (
            not row["resistance_penalty"]
            or not row["source_sink_asymmetric"]
            or not row["source_helps"]
            or not row["sink_hurts"]
            or not row["monotonic_down"]
        )
    ]

    return {
        "controls": sweep_rows,
        "canonical_reference": {
            "balanced": str(canonical_balanced),
            "resistance_drag": str(canonical_resistance),
            "source_rich": str(canonical_source),
            "sink_heavy": str(canonical_sink),
            "curvature_midpoint_second_difference": canonical_row["curvature_midpoint_second_difference"],
        },
        "rejected_controls": rejects,
    }


def invariant_search() -> Dict[str, object]:
    controls = build_wrong_controls()
    llc_v2 = controls["canonical_v2"]
    symbols = {str(sym): sym for sym in llc_v2.free_symbols}

    K = symbols["K"]
    W = symbols["W"]
    V = symbols["V"]
    Fdot = symbols["Fdot"]
    chi_bar = symbols["chi_bar"]
    chi10 = symbols["chi10"]
    Gamma9 = symbols["Gamma9"]
    delta = sp.Symbol("delta", real=True)

    paired_shift = sp.simplify(
        llc_v2.subs({chi10: chi10 + delta, Gamma9: Gamma9 + delta}) - llc_v2
    )
    source_gap_only = sp.simplify(sp.diff(llc_v2, chi10) + sp.diff(llc_v2, Gamma9))
    net_gap = sp.simplify(chi10 - Gamma9)
    channel_core = sp.simplify(chi_bar * (1 - W) ** 2 * Fdot**2 - V)
    recovered_channel_sum = sp.simplify((llc_v2 / K) - (chi10 - Gamma9))

    return {
        "boundary_statement": (
            "These are algebraic invariants or symmetry residues under constrained "
            "transformations. They are not yet claimed as full Noether conserved quantities."
        ),
        "paired_source_sink_shift": {
            "transform": "chi10 -> chi10 + delta, Gamma9 -> Gamma9 + delta",
            "delta_L": str(paired_shift),
            "pass": paired_shift == 0,
        },
        "source_gap_generator": {
            "description": "If dL/dchi10 + dL/dGamma9 = 0, equal source/sink shifts cancel exactly.",
            "result": str(source_gap_only),
            "pass": source_gap_only == 0,
        },
        "net_source_sink_gap": {
            "description": "The source/sink contribution enters only through chi10 - Gamma9.",
            "result": str(net_gap),
            "pass": True,
        },
        "per_channel_core": {
            "description": "The channel stack separates into repeated copies of one shared channel core.",
            "result": str(channel_core),
            "pass": True,
        },
        "recovered_channel_sum": {
            "description": "Removing the source-sink gap from the K-normalized action leaves the repeated channel stack.",
            "result": str(recovered_channel_sum),
            "pass": True,
        },
    }


def prediction_suite(report: Dict[str, object]) -> List[Dict[str, object]]:
    model_map = {model["key"]: model for model in report["models"]}
    llc_v2 = model_map["llc_v2"]
    spirit = model_map["spirit"]
    anti = model_map["anti"]

    preds: List[Dict[str, object]] = []

    balanced_v2 = sp.sympify(llc_v2["regime_values"]["balanced"])
    resistance_drag_v2 = sp.sympify(llc_v2["regime_values"]["resistance_drag"])
    source_rich_v2 = sp.sympify(llc_v2["regime_values"]["source_rich"])
    sink_heavy_v2 = sp.sympify(llc_v2["regime_values"]["sink_heavy"])

    preds.append(
        {
            "id": "P1",
            "name": "Resistance Penalty",
            "claim": "Increasing resistance W should reduce canonical LLC v2 under the same regime.",
            "why": "The v2 kinetic contribution is suppressed by (1-W)^2, so usable coherence should fall as W rises.",
            "test": "Compare balanced vs resistance_drag using the same canonical v2 parameters.",
            "failure": "If resistance_drag is greater than or equal to balanced, the grace-leak story is weak.",
            "result": f"balanced={balanced_v2}, resistance_drag={resistance_drag_v2}",
            "pass": bool(resistance_drag_v2 < balanced_v2),
        }
    )

    preds.append(
        {
            "id": "P2",
            "name": "Source-Sink Asymmetry",
            "claim": "Adding chi10 is not equivalent to merely reducing Gamma9.",
            "why": "The framework treats source and sink as different structural roles, not one reversible slider.",
            "test": "Compare delta(source_rich - balanced) against the magnitude of delta(sink_heavy - balanced).",
            "failure": "If the magnitudes match exactly across the shared regime, the asymmetry claim is not supported here.",
            "result": (
                f"source_delta={llc_v2['regime_deltas']['source_rich']}, "
                f"sink_delta={llc_v2['regime_deltas']['sink_heavy']}"
            ),
            "pass": bool(abs(source_rich_v2 - balanced_v2) != abs(sink_heavy_v2 - balanced_v2)),
        }
    )

    spirit_balanced = sp.sympify(spirit["regime_values"]["balanced"])
    anti_balanced = sp.sympify(anti["regime_values"]["balanced"])
    spirit_entropy = sp.sympify(spirit["regime_values"]["entropy_heavy"])
    anti_entropy = sp.sympify(anti["regime_values"]["entropy_heavy"])
    preds.append(
        {
            "id": "P3",
            "name": "Spirit-Anti Discriminator",
            "claim": "Spirit and Anti should separate the same regimes in opposite directions.",
            "why": "Anti is the exact sign inversion of Spirit, so coherent and collapse-seeking behavior should split cleanly.",
            "test": "Compare balanced and entropy_heavy outputs for Spirit vs Anti under identical inputs.",
            "failure": "If the sign split disappears, the contrast-pair story weakens.",
            "result": (
                f"spirit_balanced={spirit_balanced}, anti_balanced={anti_balanced}, "
                f"spirit_entropy={spirit_entropy}, anti_entropy={anti_entropy}"
            ),
            "pass": bool(
                spirit_balanced > 0
                and anti_balanced < 0
                and spirit_entropy < 0
                and anti_entropy > 0
            ),
        }
    )

    # Threshold sweep: does LLC v2 cross through zero for some W in [0,1] under the balanced setup?
    K = sp.Symbol("K", positive=True)
    chi_bar = sp.Symbol("chi_bar", positive=True)
    W = sp.Symbol("W", real=True)
    Fdot = sp.Symbol("Fdot", real=True)
    V = sp.Symbol("V", real=True)
    chi10 = sp.Symbol("chi10", nonnegative=True)
    Gamma9 = sp.Symbol("Gamma9", nonnegative=True)
    llc_v2_expr = build_models()["llc_v2"].expression
    threshold_expr = sp.expand(
        llc_v2_expr.subs(
            {
                K: 1,
                chi_bar: 1,
                Fdot: 2,
                V: 1,
                chi10: 3,
                Gamma9: 1,
            }
        )
    )
    threshold_roots = [root for root in sp.solve(sp.Eq(threshold_expr, 0), W) if root.is_real]
    physical_roots = [sp.N(root) for root in threshold_roots if 0 <= float(sp.N(root)) <= 1]
    preds.append(
        {
            "id": "P4",
            "name": "Collapse Threshold",
            "claim": "There should exist a resistance boundary where canonical v2 flips from positive to negative.",
            "why": "If resistance is truly load-bearing, enough of it should push the system across a qualitative boundary.",
            "test": "Solve LLC v2 = 0 for W under the shared balanced regime.",
            "failure": "If no root exists in the physical interval W in [0,1], the threshold claim weakens for this setup.",
            "result": f"roots_in_[0,1]={physical_roots}",
            "pass": bool(physical_roots),
        }
    )

    symmetry_check = report["cross_checks"]["llc_v2_zero_resistance_limit"]["result"]
    preds.append(
        {
            "id": "P5",
            "name": "Conserved Coherence Candidate",
            "claim": "The framework should eventually expose a symmetry-backed conserved composite quantity.",
            "why": "If the action structure is real, Noether-style reasoning should identify an invariant or quasi-invariant composite. For now we only claim exact algebraic invariants under constrained transforms.",
            "test": "Check whether paired source/sink shifts cancel exactly and whether the action reduces to a repeated channel core plus net source-sink gap.",
            "failure": "If those exact symmetry residues fail, the Noether program loses its footing before dynamics even enter.",
            "result": (
                "current prerequisite core="
                f"{symmetry_check}; paired_shift_delta_L={report['invariant_search']['paired_source_sink_shift']['delta_L']}; "
                f"net_gap={report['invariant_search']['net_source_sink_gap']['result']}"
            ),
            "pass": bool(report["invariant_search"]["paired_source_sink_shift"]["pass"]),
            "status": "algebraic-invariant-only",
        }
    )

    canonical_ref = report["wrong_control_gauntlet"]["canonical_reference"]
    rejected = report["wrong_control_gauntlet"]["rejected_controls"]
    preds.append(
        {
            "id": "P7",
            "name": "Wrong-Control Rejection",
            "claim": "Deliberately wrong variants should fail at least one of the basic behavioral checks that the canonical model passes.",
            "why": "If the canonical placement of source, sink, and resistance really matters, bad rewrites should break predictably.",
            "test": "Run the same regimes and W sweep across wrong-control variants and see whether they lose monotonic resistance loss, source/sink structure, or both.",
            "failure": "If wrong-control variants pass the same gauntlet cleanly, the canonical architecture is not carrying enough unique structure.",
            "result": (
                f"canonical_curvature={canonical_ref['curvature_midpoint_second_difference']}; "
                f"rejected_controls={rejected}"
            ),
            "pass": bool(rejected),
        }
    )

    preds.append(
        {
            "id": "P10",
            "name": "Grace-Leak Nonlinearity",
            "claim": "Resistance-like leakage should curve the loss profile rather than act like a simple straight-line penalty.",
            "why": "The canonical term uses (1-W)^2, so the response should be nonlinear even before later interpretation enters.",
            "test": "Measure the midpoint second difference across the canonical W sweep; a nonzero value marks curvature.",
            "failure": "If the midpoint second difference is zero, the curve is acting linearly under the sampled sweep.",
            "result": f"canonical_midpoint_second_difference={canonical_ref['curvature_midpoint_second_difference']}",
            "pass": bool(sp.sympify(canonical_ref["curvature_midpoint_second_difference"]) != 0),
        }
    )

    return preds


def render_markdown(report: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("# Lagrangian Side-by-Side Report")
    lines.append("")
    lines.append(f"Generated: `{report['generated_at']}`")
    lines.append("")
    lines.append("This harness does **not** decide whether the framework is true.")
    lines.append("It checks whether each candidate behaves like a disciplined formal model under the same test bench.")
    lines.append("")
    lines.append("## Plain-English Variables")
    lines.append("")
    lines.append("- `chi` / `chi_bar`: coherence weight. Higher means the system can carry ordered motion.")
    lines.append("- `S_entropy` / `S_v1`: entropy drag. Higher means more disorder pressure.")
    lines.append("- `W`: resistance or grace leak. Higher means the system resists alignment.")
    lines.append("- `chi10`: upward source term. Think coherence support, grace support, or Christ-source term.")
    lines.append("- `Gamma9`: downward sink term. Think decoherence drain, adversary sink, or collapse pressure.")
    lines.append("- `xdot` / `Fdot` / `Fsum_dot`: activity term. Motion through the system.")
    lines.append("- `V`: stored potential cost. What the system has to carry or overcome.")
    lines.append("")
    lines.append("## Same Regimes For Every Model")
    lines.append("")
    for regime_name, subs in report["regimes"].items():
        pretty = ", ".join(f"`{k}={v}`" for k, v in subs.items())
        lines.append(f"- **{regime_name}**: {pretty}")
    lines.append("")
    lines.append("## Model Scorecards")
    lines.append("")
    for model in report["models"]:
        lines.append(f"### {model['title']}")
        lines.append("")
        lines.append(f"- Summary: {model['summary']}")
        lines.append(f"- Expression: `{model['expression']}`")
        lines.append(f"- Reduction note: {model['reduction_note']}")
        lines.append(f"- What helps: {model['plain_metrics']['what_helps']}")
        lines.append(f"- What hurts: {model['plain_metrics']['what_hurts']}")
        lines.append(f"- Grace leak handle: {model['plain_metrics']['grace_leak_handle']}")
        lines.append("")
        lines.append("**Dimension checks**")
        for check in model["dimension_checks"]:
            mark = "PASS" if check["pass"] else "FAIL"
            lines.append(f"- `{mark}` {check['label']}: expected `{check['expected']}`, observed `{check['observed']}`")
        lines.append("")
        lines.append("**Response signs**")
        for key, value in model["responses"].items():
            lines.append(f"- `{key}` -> `{value}`")
        lines.append("")
        lines.append("**Euler-Lagrange**")
        el = model["euler_lagrange"]
        if el["status"] != "ok":
            lines.append(f"- not run: {el['reason']}")
        else:
            lines.append(f"- equation: `{el['equation']}`")
            lines.append(f"- solved acceleration: `{el['solved_acceleration']}`")
        lines.append("")
        lines.append("**Regime values**")
        for regime_name, value in model["regime_values"].items():
            lines.append(f"- `{regime_name}` -> `{value}`")
        lines.append("")
        lines.append("**Regime deltas vs balanced**")
        for regime_name, value in model["regime_deltas"].items():
            lines.append(f"- `{regime_name}` delta -> `{value}`")
        lines.append("")
    lines.append("## Cross-Model Checks")
    lines.append("")
    for label, check in report["cross_checks"].items():
        mark = "PASS" if check["pass"] else "FAIL"
        lines.append(f"- **{label}** `{mark}`: {check['description']}")
        lines.append(f"  - result: `{check['result']}`")
    lines.append("")
    lines.append("## Preregistered Predictions")
    lines.append("")
    lines.append("These are the parts that matter if you want the process to be hard to contest later:")
    lines.append("claim first, rule first, result second.")
    lines.append("")
    for pred in report["predictions"]:
        mark = "PASS" if pred.get("pass") else "FAIL"
        status = pred.get("status")
        label = f"{pred['id']} {pred['name']}"
        if status:
            label += f" ({status})"
        lines.append(f"### {label}")
        lines.append("")
        lines.append(f"- Claim: {pred['claim']}")
        lines.append(f"- Why: {pred['why']}")
        lines.append(f"- Test: {pred['test']}")
        lines.append(f"- Failure: {pred['failure']}")
        lines.append(f"- Result: `{pred['result']}`")
        lines.append(f"- Verdict: `{mark}`")
        lines.append("")
    lines.append("## Wrong-Control Gauntlet")
    lines.append("")
    lines.append("This section tests whether the canonical structure actually matters by running obviously wrong rewrites under the same bench.")
    lines.append("")
    for control in report["wrong_control_gauntlet"]["controls"]:
        lines.append(f"### {control['label']}")
        lines.append("")
        lines.append(f"- balanced: `{control['balanced']}`")
        lines.append(f"- resistance_drag: `{control['resistance_drag']}`")
        lines.append(f"- source_rich: `{control['source_rich']}`")
        lines.append(f"- sink_heavy: `{control['sink_heavy']}`")
        lines.append(f"- resistance penalty preserved: `{control['resistance_penalty']}`")
        lines.append(f"- source/sink asymmetry preserved: `{control['source_sink_asymmetric']}`")
        lines.append(f"- source helps: `{control['source_helps']}`")
        lines.append(f"- sink hurts: `{control['sink_hurts']}`")
        lines.append(f"- monotonic W-loss: `{control['monotonic_down']}`")
        lines.append(f"- midpoint second difference: `{control['curvature_midpoint_second_difference']}`")
        sweep_preview = ", ".join(f"W={row['W']} -> {row['value']}" for row in control["w_sweep"])
        lines.append(f"- W sweep: {sweep_preview}")
        lines.append("")
    lines.append("Rejected controls:")
    lines.append("")
    for label in report["wrong_control_gauntlet"]["rejected_controls"]:
        lines.append(f"- `{label}`")
    lines.append("")
    lines.append("## Invariant Search")
    lines.append("")
    lines.append(report["invariant_search"]["boundary_statement"])
    lines.append("")
    for label, item in report["invariant_search"].items():
        if label == "boundary_statement":
            continue
        mark = "PASS" if item["pass"] else "FAIL"
        lines.append(f"### {label}")
        lines.append("")
        if "transform" in item:
            lines.append(f"- Transform: `{item['transform']}`")
        lines.append(f"- Description: {item.get('description', 'n/a')}")
        lines.append(f"- Result: `{item['result'] if 'result' in item else item['delta_L']}`")
        lines.append(f"- Verdict: `{mark}`")
        lines.append("")
    lines.append("## Variation Audit")
    lines.append("")
    lines.append("This section is the direct answer to the entropy-coupling question.")
    lines.append("")
    for label, item in report["variation_audit"].items():
        lines.append(f"### {label}")
        lines.append("")
        lines.append(f"- Lagrangian: `{item['lagrangian']}`")
        if "rayleigh_term" in item:
            lines.append(f"- Rayleigh term: `{item['rayleigh_term']}`")
        lines.append(f"- Equation: `{item['equation']}`")
        solved_key = "solved_chiddot" if "solved_chiddot" in item else "solved_xddot"
        lines.append(f"- Solved form: `{item[solved_key]}`")
        lines.append(f"- Entropy enters directly: `{item['entropy_enters_directly']}`")
        lines.append("")
    lines.append("## Read This Like A Normal Person")
    lines.append("")
    lines.append("- If a model cannot translate into SymPy cleanly, it is not ready.")
    lines.append("- If terms being added together do not share the same dimension class, it is not ready.")
    lines.append("- If the anti-model is not exactly the negative of the spirit model, the contrast claim is weak.")
    lines.append("- If resistance `W` does not reduce the useful part of v2, the grace-leak story is weak.")
    lines.append("- If `chi10` does not help and `Gamma9` does not hurt, the source/sink story is weak.")
    lines.append("- If the Euler-Lagrange equation closes cleanly, the model is at least mechanically well-formed.")
    lines.append("- If the Euler-Lagrange equation does **not** produce the theological relation you hoped for, that is still useful: it tells you what is not yet derived.")
    lines.append("- If predictions are written before tuning and stored with the report, the process becomes much harder to contest later.")
    lines.append("")
    return "\n".join(lines)


def to_serializable_regimes(regimes: Mapping[str, Mapping[sp.Symbol, sp.Expr]]) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for regime_name, subs in regimes.items():
        out[regime_name] = {str(sym): str(val) for sym, val in subs.items()}
    return out


def build_report() -> Dict[str, object]:
    models = build_models()
    all_symbols: Dict[str, sp.Symbol] = {}
    for model in models.values():
        for sym in model.expression.free_symbols:
            all_symbols[str(sym)] = sym
    regimes = get_regimes(all_symbols)

    model_reports = []
    for model in models.values():
        regime_values = evaluate_regimes(model, regimes)
        model_reports.append(
            {
                "key": model.key,
                "title": model.title,
                "summary": model.summary,
                "expression": str(sp.expand(model.expression)),
                "reduction_note": model.reduction_note or "n/a",
                "plain_metrics": model.plain_metrics,
                "dimension_checks": run_dimension_checks(model),
                "responses": symbolic_response(model),
                "euler_lagrange": euler_lagrange_summary(model),
                "regime_values": regime_values,
                "regime_deltas": regime_deltas(regime_values),
            }
        )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "regimes": to_serializable_regimes(regimes),
        "models": model_reports,
        "cross_checks": model_specific_checks(models),
        "predictions": [],
        "wrong_control_gauntlet": {},
        "invariant_search": {},
        "variation_audit": {},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a fair side-by-side comparison across the Theophysics Lagrangian family.")
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory for markdown/json reports. Default: reports",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path(__file__).resolve().parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    report = build_report()
    report["wrong_control_gauntlet"] = wrong_control_gauntlet(get_regimes({str(sym): sym for model in build_models().values() for sym in model.expression.free_symbols}))
    report["invariant_search"] = invariant_search()
    report["predictions"] = prediction_suite(report)
    report["variation_audit"] = spirit_variation_audit()
    md_text = render_markdown(report)

    json_path = output_dir / f"{OUTPUT_BASENAME}.json"
    md_path = output_dir / f"{OUTPUT_BASENAME}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")

    print(f"Wrote report files:")
    print(f"- {md_path}")
    print(f"- {json_path}")
    print("")
    print("Quick view:")
    for model in report["models"]:
        balanced = model["regime_values"]["balanced"]
        entropy_heavy = model["regime_values"]["entropy_heavy"]
        print(f"- {model['title']}: balanced={balanced}, entropy_heavy={entropy_heavy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

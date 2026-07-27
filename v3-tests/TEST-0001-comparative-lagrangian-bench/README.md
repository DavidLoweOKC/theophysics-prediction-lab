# TEST-0001: Comparative Lagrangian Bench

## Purpose

This packet is the first side-by-side test after the v3 equation smoke test.

It asks:

```text
Can the historical Lagrangian bench pattern run with a v3 canonical equation sibling beside the old equation?
```

This is a focused migration bench, not the full historical `COMPARATIVE_LAGRANGIAN_BENCH_v1.py` port.

## Systems Compared

```text
controls:
  Simple Harmonic Oscillator
  Coupled Oscillator

historical:
  Historical L1 10-factor

v3:
  V3 Canonical 9-factor
```

The historical model is retained only as `HISTORICAL_EQUATION_SLOT`. It keeps the old ten-coordinate shape with `C` inside the product so the old evidence can be compared without being silently rewritten.

The v3 model is marked as `V3_CANONICAL_EQUATION_SLOT` and uses:

```text
X = (G, M, E, S, T, K, Q, R, F) in [0,1]^9
chi(X) = C_W[prod_i X_i]
dX/dt = W grad chi(X) + eta(X,t)
```

For this packet, `C_W` is identity.

## Shared Checks

Each system receives the same common bench checks where applicable:

1. Lagrangian value is finite.
2. Kinetic value is finite.
3. Potential value is finite.
4. Mass matrix is positive definite.
5. Short integration remains finite and bounded.

The historical and v3 systems then receive their equation-slot checks:

```text
historical:
  old ten-factor shape retained
  C-inside-product behavior remains historical
  nine-factor v3 shape is rejected

v3:
  nine-factor domain
  chi is product
  analytic gradient matches finite differences
  zero-veto applies to chi without erasing the whole gradient
  dX/dt wires W, grad chi, and eta
  old ten-factor shape is rejected
```

## Result

Run on 2026-07-27:

```text
Coupled Oscillator: 5/5 pass
Historical L1 10-factor: 8/8 pass
Simple Harmonic Oscillator: 5/5 pass
V3 Canonical 9-factor: 11/11 pass
```

## How To Run

From this folder:

```powershell
python -m py_compile run.py
python run.py
```

Generated artifacts:

```text
outputs/results.json
outputs/summary.csv
outputs/bench_output_20260727.txt
```

## Claim Boundary

This packet demonstrates that the v3 canonical equation adapter can sit beside the historical L1 model in a shared Lagrangian comparison harness. It does not prove the final Lowe Coherence Lagrangian, does not close the Lagrangian-to-product bridge, and does not prove Law 5 or Law 9 reproduction.

## Next Step

The next migration should port a larger portion of the original historical bench or the Family Lagrangian workbench pattern, preserving the side-by-side structure:

```text
controls + historical equation + v3 canonical equation + scenario model
```

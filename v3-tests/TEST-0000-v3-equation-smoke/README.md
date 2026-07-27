# TEST-0000: V3 Equation Smoke Test

## Purpose

This is the smallest executable test for the v3 Master Equation baseline. It is not a full physics validation, a Lean proof, or a scenario benchmark. It answers one prior question:

```text
After changing the canonical equation, does the Python equation slot behave correctly?
```

This test should be run before migrating larger historical Python or Colab harnesses.

## Canon Baseline Tested

```text
X = (G, M, E, S, T, K, Q, R, F) in [0,1]^9
chi(X) = C_W[prod_i X_i]
dX/dt = W grad chi(X) + eta(X,t)
```

Current test assumptions:

```text
C_W = identity
W = identity unless supplied
eta = zero unless supplied
X, chi, grad chi are dimensionless
dX/dt, W, eta carry s^-1 in interpreted dynamics
```

## What This Test Checks

The smoke test verifies:

1. The canonical state has exactly nine factors.
2. `chi(X)` equals the identity-wrapped product of those nine factors.
3. The analytic gradient agrees with a finite-difference gradient.
4. The zero-veto is stated precisely: if one factor is zero, `chi = 0`, but the gradient is not treated as a blanket zero.
5. `dX/dt = W grad chi + eta` is wired correctly.
6. Old ten-factor shapes fail fast.

## What This Test Does Not Claim

This test does not prove global convergence, physical realism, empirical prediction, or theological interpretation. It only verifies the executable v3 equation adapter before larger comparison benches are migrated.

## How To Run

From this folder:

```powershell
python -m py_compile run.py
python run.py
```

Expected result:

```text
[PASS] dimension_and_domain
[PASS] chi_is_identity_wrapped_product
[PASS] gradient_matches_finite_difference
[PASS] zero_veto_chi_not_blanket_gradient
[PASS] dXdt_identity_w_eta
[PASS] rejects_old_10_factor_shape
```

## Evidence Status

```text
Defined: yes
Formally proven: no
Numerically demonstrated: yes, for the smoke-test invariants
Empirically observed: no
Bridge interpretation: no
```

## Next Test

The next test should be the comparative Lagrangian bench:

```text
controls + historical equation + v3 canonical equation
```

Applied-domain tests, such as family or house scenarios, should use the Family Lagrangian template rule and report results side by side.

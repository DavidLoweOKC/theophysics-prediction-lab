# Claim

The v3 canonical equation adapter is executable and internally coherent for the basic product-gradient dynamics:

```text
X = (G, M, E, S, T, K, Q, R, F) in [0,1]^9
chi(X) = C_W[prod_i X_i]
dX/dt = W grad chi(X) + eta(X,t)
```

## Test Standard

The claim passes this smoke test if:

- the implementation accepts exactly nine canonical factors;
- `chi` equals the identity-wrapped product when `C_W` is identity;
- the analytic gradient matches finite differences;
- zero-veto behavior is precise for `chi` without incorrectly erasing the whole gradient;
- `dX/dt` combines `W`, `grad chi`, and `eta` correctly;
- old ten-factor equation shapes are rejected.

## Claim Boundary

This is a Python implementation check only. It is not a Lean theorem, not an empirical result, and not a full Lagrangian benchmark.

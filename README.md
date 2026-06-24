# Theophysics Prediction Lab

This repository freezes a first-pass prediction bundle for the Theophysics
Lagrangian / Master Equation work.

The point of this repo is not to claim that the framework is already proven.
The point is to make the process harder to contest:

- define predictions before later interpretation
- run side-by-side tests under the same regime
- record hashes for the bundle and code
- keep the artifact set small and inspectable

## What is in here

- `lagrangian_side_by_side.py`
  - symbolic and numeric comparison harness
- `notarize_prediction_bundle.py`
  - hash/manifest generator for the frozen report bundle
- `reports/lagrangian_side_by_side.md`
  - human-readable test report
- `reports/lagrangian_side_by_side.json`
  - machine-readable report output
- `reports/prediction_set_v1.md`
  - preregistered prediction statements
- `reports/prediction_registry_v1.md`
  - short human-readable registry of the current prediction results
- `reports/lean4_verification_layer.md`
  - site-facing explanation of why Lean 4 and Python play different roles
- `reports/prediction_bundle_20260624_101636.manifest.json`
  - frozen manifest with SHA256 values
- `reports/prediction_bundle_20260624_101636.manifest.sha256`
  - SHA256 for the manifest itself
- `reports/prediction_bundle_20260624_101636.next-steps.txt`
  - suggested public timestamping layers

## What this currently supports

- formal side-by-side testing across shared regimes
- symbolic checks for sign and reduction behavior
- a computed resistance threshold in the current canonical test bench
- a frozen bundle that can be published before later empirical follow-up

## What this does not claim

- that the framework is empirically confirmed
- that every theological interpretation has been established
- that a formal pass alone proves truth

## Suggested next moves

1. Publish this repo as the frozen prediction record.
2. Add OpenTimestamps or Rekor logging for the manifest.
3. Build empirical comparison harnesses against outside baselines.
4. Add plots and regime sweeps for threshold behavior.

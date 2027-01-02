# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Set the release version with `uv version X.Y.Z`, record the release here, and
tag the merged commit `vX.Y.Z`. Pushing the matching tag builds and publishes
that version.

## [Unreleased]

## [0.2.0] - 2027-01-02

- Require Python 3.14 or later. Python 3.13 users can stay on 0.1.2.
- Require NumPy 2.3.2, pandas 2.3.3 and SciPy 1.16.1 or later. The data extra requires PyArrow 22 or later.

## 0.1.2 - 2026-12-20

### Changed

- The minimum supported versions are Python 3.13, NumPy 2.1, pandas 2.2.3
  and SciPy 1.15.3. The plot and data extras require Matplotlib 3.10.7
  and PyArrow 18 or newer, respectively.
- `fsm` and `fsm_batch` reuse centered sums of squares for
  `marginal_var_sum`. On 300 units and five covariates, median allocation
  time fell from 814 ms to 17 ms across five seeds on an Apple silicon Mac.
  All assignments matched. The default selection criterion is unchanged.
- `perm_test` computes ranks once for all assignments under the no-effect null.

### Fixed

- `perm_test` removes common offsets before computing zero-sum mean
  contrasts. Two-arm no-effect tests compare integer outcomes using exact
  fractions, including for Python integers stored in object arrays.
  With outcomes 1 through 8 shifted by `2**52`, version 0.1.1
  missed the exact two-sided p-value by up to 0.543. The corrected test
  matches direct counts for all 70 balanced assignments. For floating
  contrasts near zero, the tie tolerance uses the lower median absolute
  deviation from the null across draws, including the observed statistic.
- `ess_rand` removes each outcome column's baseline before comparing
  variances. Adding `2**52` to the outcomes in the regression test now
  leaves the effective sample size at 6.829. It fell to 6.366 in 0.1.1.

## 0.1.1 - 2026-11-02

### Fixed

- Include past group members when scoring batch allocations with
  `dopt_average`, `dopt_pc` and `marginal_var_sum`. Use a shared principal
  component projection for past and incoming units in `dopt_pc`.
- Compute dispersion from centered values to avoid cancellation when covariates
  have a large common offset and standardization is disabled.
- Preserve mixed-type group labels in allocation results.
- Reject nonpositive or nonfinite `eps` and unknown tie-breaking rules.

## 0.1.0 - 2026-10-15

### Added

- `fsm` and `fsm_batch`: the Finite Selection Model with all eleven selection
  functions of the R package FSM, reproducing its allocations exactly given the
  same selection order.
- `som` (SCOMARS, global percentage, randomized chunk) and `crd`.
- `perm_test`, `ess_rand`, `ess_model`, `tasmd`, `tasmd_rand`, `make_sq_inter`,
  `asmd` and `love_plot`.
- The Lalonde (Dehejia–Wahba NSW) data, rebuilt from the NBER source.
- R parity fixtures, the suite that checks them, and a weekly workflow that
  regenerates them from a fresh R install.

### Fixed

- Impute missing potential outcomes for general two-group nulls even at zero tau.
- Apply the Monte Carlo p-value correction to sampled reference assignments;
  expose exact enumeration explicitly.
- Reject unsupported rank-test nulls and invalid inference inputs, and clarify
  that multi-group tests use the sharp no-effect null.
- Keep numerical tie handling relative to the observed statistic's scale.

[Unreleased]: https://github.com/finite-sample/finite-selection/commits/main

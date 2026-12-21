---
name: wasserstein-over-wasserstein
description: >-
  Use wasserstein-over-wasserstein to compare corpora through token hidden states, compare
  samples of point clouds with DSW or VSW, construct nested couplings for
  hierarchical flow matching, or compute a Gromov-Wasserstein third lower
  bound from within-space distance matrices.
---

# Compare collections of measures with Wasserstein over Wasserstein

Install with `python -m pip install wasserstein-over-wasserstein`. Import the API from `wasserstein_over_wasserstein`. Each sample is a cloud of shape `(points, features)`. Pass batches of shape `(samples, points, features)` or lists of clouds for varying point counts. Use `MetaMeasure` for outer or per-cloud weights. See the [solver guide](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md) for executable recipes.

## Select the operation

- **SOL-style token comparison:** Compute hidden states from the same frozen encoder and layer for each corpus, remove padding, and pass one token cloud per document to `dsw(x, y, slices=64, seed=7)`. Reproduce the paper's preprocessing and estimator settings when comparing its reported scores.
- **Point-cloud two-sample comparison:** Use `dsw` or `vsw` for a distance. For a p-value, use the distance as a statistic, permute whole clouds according to the sampling design, and reuse the slicing seed. OT-NNA is a separate baseline with a different scale.
- **Hierarchical flow matching:** Use `hierarchical_wasserstein(x, y, return_plan=True, return_inner_plans=True)` with inner and outer OT solvers. Draw `(i, j)` from the outer plan, then draw point indices from the unit-mass conditional plan `inner_plans[i, j]`. Use the pair's displacement as the straight Euclidean flow target.
- **Reference distance or speed:** Start with exact WoW on small batches. Use `bures_diag`, `bures_full`, `sliced`, or a shared-reference `InnerCost("linear", reference=...)` to build an outer cost matrix more cheaply. Proxy methods give outer plans. Solve conditional OT on chosen pairs when point couplings are needed.
- **Gromov–Wasserstein bound:** Call `tlb(Cx, Cy)` with two square within-space distance matrices, one for each space. The default returns exact `TLB₂`.

## Check the result

- `distance` is the square root of `squared_cost`. State which one you report.
- Check that plan row and column sums match the normalized weights. Conditional plans have unit mass.
- Check `converged` and the marginal errors for entropic OT. For sparse solvers, account for the restricted support. Keep the seed and slice budget fixed when comparing inputs or methods.

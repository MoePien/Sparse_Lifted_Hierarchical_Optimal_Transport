# Wasserstein over Wasserstein solver guide

Install with `python -m pip install wasserstein-over-wasserstein`. The library compares two collections of empirical measures. Each sample is a 2D array of points or embeddings with shape `(points, dimensions)`. The two collections can have different sample counts, and each sample can have a different point count. All samples share the final feature dimension. A single cloud can be wrapped in a one-element list.

| Task | API | Output |
|---|---|---|
| Compare corpora using token embeddings | `dsw` | Distance between the two corpora |
| Compare real and generated cloud collections | `dsw` or `vsw` | A distance usable as a two-sample statistic |
| Couple batches for hierarchical flow matching | `hierarchical_wasserstein` with both plan flags | Cloud coupling and conditional point couplings |
| Evaluate empirical WoW exactly | `hierarchical_wasserstein` with its exact defaults | Exact empirical distance |
| Approximate the inner cloud cost | `InnerCost` or a proxy name passed as `inner` | Outer transport under the proxy cost |
| Compare two distance matrices | `tlb` | The unfused GW third lower bound with default settings |

## Compare token embeddings across two corpora

Use the **same frozen encoder, hidden layer, and token filtering rule** for both corpora. Strip padding using the attention mask. Each document contributes a cloud of token hidden states, and documents and their tokens have uniform weights at their respective levels by default. This is the token-cloud construction behind SOL. The example uses DSW on synthetic stand-ins for hidden states. Use the SOL package for the paper's encoder preprocessing, dimension scaling, quantile integration, and projection schedule. [SOL paper](https://arxiv.org/abs/2610.06513) · [`sol-metric` on PyPI](https://pypi.org/project/sol-metric/)

```python
import numpy as np
from wasserstein_over_wasserstein import dsw

rng = np.random.default_rng(7)
reference_tokens = [rng.normal(size=(length, 16)) for length in (8, 12, 9)]
candidate_tokens = [cloud + 0.2 for cloud in reference_tokens]

score = dsw(reference_tokens, candidate_tokens, slices=64, quantiles=32, seed=7)
print(score.distance)
assert np.isclose(dsw(reference_tokens, reference_tokens, seed=7).distance, 0)
```

Keep encoder settings, slicing settings, and seed fixed across models you compare. Use `MetaMeasure` to change the weight of each document or each token.

## Build nested couplings for hierarchical flow matching

The outer plan has shape `(source_clouds, target_clouds)`. The inner plan at `(i, j)` is a conditional coupling with shape `(source_points_i, target_points_j)` and unit total mass. Sample a cloud pair from the outer plan and a point pair from its conditional plan. In Euclidean coordinates, the sampled pair supplies a straight interpolation and a displacement target for flow matching. The training loop consumes these pairs. [Generalized Wasserstein Flow Matching](https://arxiv.org/abs/2605.08424)

```python
import numpy as np
from wasserstein_over_wasserstein import hierarchical_wasserstein

rng = np.random.default_rng(7)
source = rng.normal(size=(4, 8, 3))
target = source[::-1] + 0.25
result = hierarchical_wasserstein(
    source, target, inner="exact", outer="exact",
    return_plan=True, return_inner_plans=True,
)

outer = result.plan
assert result.converged
np.testing.assert_allclose(outer.sum(axis=1), 0.25)
np.testing.assert_allclose(outer.sum(axis=0), 0.25)

i, j = np.unravel_index(rng.choice(outer.size, p=outer.ravel()), outer.shape)
conditional = result.inner_plans[i, j]
np.testing.assert_allclose(conditional.sum(axis=1), 0.125)
np.testing.assert_allclose(conditional.sum(axis=0), 0.125)
a, b = np.unravel_index(
    rng.choice(conditional.size, p=conditional.ravel()), conditional.shape,
)
t = 0.5
position = (1 - t) * source[i, a] + t * target[j, b]
velocity = target[j, b] - source[i, a]
```

For soft couplings choose `OTSolver("sinkhorn", epsilon=...)` at either level. Choose `support` for unregularized OT on sliced edges or `sinkslot` for entropic OT with a sliced coupling as its KL reference. Sparse plans use SciPy CSR or PyTorch COO. Work with their nonzero entries when possible. The conditional plan multiplied by `outer[i, j]` gives that cloud pair's contribution to the joint plan.

## Compare two samples of point clouds

DSW compares the distribution of whole shapes without evaluating exact OT for every cloud pair. In the ModelNet-10 study it took about 0.25 s for batches of 10 shapes with 500 points per shape, compared with about 8.5 s for OT-NNA on the study CPU. DSW returns a distance. To obtain a p-value, use it as a statistic in a permutation test with exchangeability under the null. Permute **whole clouds**, keeping group sizes and the projection seed fixed. This example assumes independently sampled clouds. [DSW point cloud study, §5.3](https://arxiv.org/html/2509.22138v2#S5.SS3)

```python
import numpy as np
from wasserstein_over_wasserstein import dsw

def dsw_two_sample(first, second, *, permutations=99, seed=7):
    pool = list(first) + list(second)
    split = len(first)
    rng = np.random.default_rng(seed + 1)

    def statistic(order):
        x = [pool[i] for i in order[:split]]
        y = [pool[i] for i in order[split:]]
        return dsw(x, y, slices=64, quantiles=32, seed=seed).squared_cost

    observed = statistic(np.arange(len(pool)))
    exceedances = sum(
        statistic(rng.permutation(len(pool))) >= observed
        for _ in range(permutations)
    )
    return observed, (1 + exceedances) / (1 + permutations)

rng = np.random.default_rng(7)
real = rng.normal(size=(8, 24, 3))
generated = rng.normal(loc=0.25, size=(8, 24, 3))
statistic, p_value = dsw_two_sample(real, generated)
print(statistic, p_value)
assert 0.01 <= p_value <= 1
```

The minimum reportable p-value with 99 random permutations is 0.01. Choose the permutation budget before testing. For paired or grouped samples, use a permutation scheme that respects the pairing or groups.

## Choose a solver or ground cost

```python
import numpy as np
from wasserstein_over_wasserstein import InnerCost, OTSolver, hierarchical_wasserstein, vsw

rng = np.random.default_rng(7)
x = rng.normal(size=(3, 8, 2))
y = x[::-1] + 0.25

exact = hierarchical_wasserstein(x, y)
entropic = hierarchical_wasserstein(
    x, y, inner="exact", outer=OTSolver("sinkhorn", epsilon=0.5),
)
restricted = hierarchical_wasserstein(x, y, inner="support", outer="support", seed=7)
lifted = hierarchical_wasserstein(
    x, y, inner="exact", outer=OTSolver("sinkslot", epsilon=0.5, slices=16), seed=7,
)
assert exact.converged
print(entropic.converged, restricted.converged, lifted.converged)

for inner in ("bures_diag", "bures_full", "sliced", InnerCost("linear", reference=x[0])):
    print(hierarchical_wasserstein(x, y, inner=inner, seed=7).distance)

vertical = vsw(x, y, slices=64, features=128, seed=7)
print(vertical.distance)
```

- **Exact.** Use as a reference. Comparing $N$ clouds per side requires $N^2$ inner OT problems. Cost construction considers $n^2$ point pairs per inner problem for clouds of size $n$.
- **Bures, sliced, and linear proxies.** Use `bures_diag` for means and marginal standard deviations, or `bures_full` to include covariance. Diagonal Bures, sliced quantile embeddings, and shared-reference linearized Wasserstein each turn cost construction into one embedding per cloud followed by batched squared Euclidean distances. These choices give an outer plan. To obtain point couplings for proxy-matched pairs, solve separate inner OT problems on those pairs.
- **Entropic and sparse solvers.** Check `result.converged` and the marginal errors `result.outer.marginal_error` and `result.inner_marginal_error`. Epsilon uses the same units as the supplied cost. `result.outer.cost` is the transport term and `result.outer.objective` includes the KL regularizer.
- **DSW and VSW.** Both return `distance` and `squared_cost`. `return_plan=True` gives an average lifted outer coupling. Increase slices to reduce Monte Carlo error. Their numerical values are on the scale of their own distance.
- **Weights.** Supply outer masses and per-cloud masses with `MetaMeasure(clouds, weights=..., point_weights=...)`. Plans have total mass one. PyTorch outputs follow the input tensor device. Exact and support OT choose couplings on the CPU and differentiate costs with the chosen coupling fixed.

## SinkSLOT and sparse acceleration

Sparse outer solvers use DSW to propose cloud edges and evaluate inner costs only on those edges. Sparse inner solvers use point projections. You can also supply your own outer coupling with `outer_prior`, or use the standalone solver with a matrix or a callable that evaluates selected edges.

```python
import numpy as np
from wasserstein_over_wasserstein import OTSolver, sliced_plan, solve_ot

rng = np.random.default_rng(7)
a = rng.normal(size=(24, 3))
b = a + rng.normal(0, 0.15, a.shape)
prior = sliced_plan(a, b, slices=16, seed=7)
ot = solve_ot(lambda i, j: ((a[i] - b[j]) ** 2).sum(axis=-1),
              solver=OTSolver("sinkslot", epsilon=0.5, tol=1e-5, max_iter=4000), prior=prior)
assert ot.converged
```

Entropic solvers report `cost` for the transport term and `objective` for the KL-regularized value. Hierarchical `squared_cost` uses the transport terms. Check `converged` and `marginal_error` when choosing epsilon and the iteration limit. Sparse plans use SciPy CSR or PyTorch COO.

CPU calculations use compiled NumPy and SciPy routines plus the optional C extension for sparse graph construction, edge scoring, and SinkSLOT reductions. The existing `exact_wow` and `sparse_wow` uniform-cloud APIs still work, including `return_point_assignment=True`. [Original SinkSLOT walkthrough](https://moepien.github.io/blog/sliced-wow/) · [Plan illustration](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/benchmarks/dsw-plan.svg) · [Earlier native benchmark](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/benchmarks/native-results.json)

To build the optional C extension with a local compiler, install from source with `python -m pip install --no-binary wasserstein-over-wasserstein wasserstein-over-wasserstein`. To install the development version, use `python -m pip install git+https://github.com/MoePien/wasserstein-over-wasserstein.git`.

## Choose a gradient for entropic OT

Float32 and float64 tensors preserve their device. Sinkhorn, SinkSLOT, slicing, and proxy costs accept CUDA tensors. PyTorch full Bures adds a small diagonal jitter for Cholesky factorization.

The default keeps the plan fixed during backpropagation. Use this for flow matching pairs and for the regularized objective with fixed marginals and reference coupling. For a converged solve, the derivative of that objective with respect to each cost entry is the corresponding optimal plan entry. In the hierarchical API, `result.outer.objective` is the regularized **outer** objective. [Envelope gradient example in POT](https://pythonot.github.io/auto_examples/backends/plot_Sinkhorn_gradients.html)

Set `differentiate_plan=True` for a plan-dependent loss or the full derivative of the transport-only term `cost = sum(plan * cost_matrix)`. Unrolling differentiates the finite iteration sequence and uses memory proportional to the number of iterations. With the default fixed plan, the transport-only term uses the plan as a fixed weight matrix.

```python
import torch
from wasserstein_over_wasserstein import OTSolver, solve_ot

cost = torch.tensor([[0.2, 1.0], [0.6, 0.0]], requires_grad=True)
fixed = solve_ot(cost, solver=OTSolver("sinkhorn", epsilon=0.5))
assert fixed.converged
gradient, = torch.autograd.grad(fixed.objective, cost)
torch.testing.assert_close(gradient, fixed.plan)

unrolled = solve_ot(
    cost, solver=OTSolver("sinkhorn", epsilon=0.5, differentiate_plan=True),
)
plan_gradient, = torch.autograd.grad(unrolled.plan[0, 0], cost)
assert torch.isfinite(plan_gradient).all()
assert torch.count_nonzero(plan_gradient) > 0
```

## Compare pairwise distance matrices with TLB

Pass one square within-space distance matrix per input. The spaces may have different sizes. `a` and `b` weight both rows and their distance distributions. The default computes the exact unfused `TLB₂` for the supplied distance entries. Passing a sliced solver gives a sliced comparison of row distributions. [Gromov–Wasserstein slicing paper](https://arxiv.org/abs/2508.02364)

```python
import numpy as np
from wasserstein_over_wasserstein import dsw, tlb

x = [[0, 1], [1, 0]]
y = [[0, 3], [3, 0]]
bound = tlb(x, y, return_plan=True)
np.testing.assert_allclose(bound.squared_cost, 2)
np.testing.assert_allclose(bound.plan.sum(axis=1), 0.5)
approximation = tlb(x, y, solver=dsw, slices=64, seed=7)
print(bound.distance, approximation.distance)
```

## Python Optimal Transport (POT)

Install the `pot` extra for the adapter. `POTSolver()` uses POT's exact dense OT solver. `POTSolver(reg=0.5)` uses its Sinkhorn solver with KL regularization. Pass either as `inner` or `outer` to `hierarchical_wasserstein`, or as `solver` to `solve_ot`. This passes NumPy arrays or PyTorch tensors directly to POT. The default holds the coupling fixed for gradients. Use `differentiate_plan=True` with positive regularization to differentiate the plan. [POT solver reference](https://pythonot.github.io/all.html#ot.solve)

```python
import numpy as np
import ot
from wasserstein_over_wasserstein import POTSolver, hierarchical_wasserstein, solve_ot

x = np.array([[0.0], [2.0]])
y = np.array([[0.5], [2.5]])
cost = ot.dist(x, y, metric="sqeuclidean")
first = solve_ot(cost, solver=POTSolver())
np.testing.assert_allclose(first.plan, ot.emd(ot.unif(len(x)), ot.unif(len(y)), cost))

source = [x, x + 3]
target = [y, y + 3]
result = hierarchical_wasserstein(
    source, target, inner=POTSolver(), outer=POTSolver(reg=0.5), return_plan=True,
)
assert result.converged
np.testing.assert_allclose(result.plan.sum(axis=0), [0.5, 0.5], atol=1e-6)
```

Squared Euclidean costs from `ot.dist` can also be passed to any built-in `solve_ot` solver. For averaging multiple fitted Gaussian mixtures, see [POT's Gaussian mixture OT barycenter example](https://pythonot.github.io/auto_examples/barycenters/plot_gmm_barycenter.html). A barycenter constructs an average distribution. A WoW computation compares two collections and can recover their couplings.

## Benchmark details

For two batches of 10 ModelNet-10 shapes with 500 points per shape, the DSW paper reported about **0.25 s for DSW** and **8.5 s for OT-NNA** on its CPU. [Point cloud experiment, §5.3](https://arxiv.org/html/2509.22138v2#S5.SS3)

Each comparison uses **8 clouds of 24 points in 2D**, with six perturbation levels per family. Times are single-threaded CPU medians with NumPy/SciPy and include the outer plan. Agreement is mean relative error in squared cost for OT solvers and Spearman rank correlation (ρ) for proxies and sliced distances. [Full results](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/benchmarks/hierarchy-results.json)

| Method (inner / outer) | Gaussian mixtures (ms) | Warped Gaussians (ms) | Agreement with exact WoW (Gaussian / warped) |
|---|---:|---:|---|
| Exact / exact | 6.52 | 5.41 | Reference |
| Support / support | 16.37 | 20.99 | 7.2% / 8.1% error |
| Exact / SinkSLOT | 16.94 | 5.62 | 9.1% / 24.6% error |
| SinkSLOT / SinkSLOT | 116.26 | 367.44 | 40.4% / 59.6% error |
| Sinkhorn / Sinkhorn | 210.72 | 135.79 | 98.8% / 106.7% error |
| Bures, sliced, or linear proxy / exact | 0.52–3.74 | 0.49–3.61 | ρ = 1.00 / 1.00 for all four proxies |
| DSW | 1.14 | 1.08 | ρ = 1.00 / 1.00 |
| VSW | 1.84 | 1.76 | ρ = 1.00 / 0.83 |

With ε = 0.5, SinkSLOT at both levels missed the marginal tolerance of 3 × 10⁻⁵ in 10 of 12 comparisons after 800 iterations. In a separate benchmark with 64–128 clouds, the C extension sped up the original support-restricted solver by 1.23–1.61×. [Native results](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/benchmarks/native-results.json)

**32D Gaussian mixtures.** With 48 clouds of 64 points per side, exact WoW took **1,825 ms**. Keeping the inner solver exact and using 32 outer support slices took **460 ms (4.0× faster)** with **8.5%** mean relative squared-cost error. With 24 outer SinkSLOT slices and ε = 2, the median was **368 ms (5.0× faster)** with **12.2%** error, and all four comparisons reached the marginal tolerance of 3 × 10⁻⁵. The 8-slice runs had roughly 94% cost error. [Full 32D results](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/benchmarks/hierarchy-high-dim-results.json)

**Scaling and sample complexity.** For $N$ clouds per side and $n$ points per cloud, exact WoW evaluates $N^2$ inner problems with $n^2$ point costs each. With uniform outer weights, $L$ slices propose at most $LN$ cloud pairs. For bounded laws in $d>4$, the expected squared $W_2$ distance to the population has a generic $O(n^{-2/d})$ bound. The VSW paper bounds the expected squared VSW distance to the population by $O(N^{-1/2}+n^{-1})$ under its compact-domain assumptions and reports similar slopes from $d=2$ to $100$. With the quantile grid or Fourier basis fixed, quadrupling the number of independent slices halves the Monte Carlo standard error of the squared sliced estimate. A 24-point cloud gives full Bures a sample covariance of rank at most 23. [Empirical Wasserstein rates](https://arxiv.org/abs/1312.2128) · [DSW, Appendix C](https://arxiv.org/html/2509.22138v2) · [VSW, §3.3](https://arxiv.org/html/2610.20743v1)

To reproduce, install with `python -m pip install -e ".[benchmark]"` and run `python benchmarks/hierarchy.py`. Add `--high-dim` for the 32D benchmark.

## Upgrade from sparse-wow

Install `wasserstein-over-wasserstein` for current releases and import `wasserstein_over_wasserstein`. The new distribution also provides the original top-level `sparse_wow` imports. If both distributions are installed, use `wasserstein_over_wasserstein` to select the current release. [Original sparse-wow releases](https://pypi.org/project/sparse-wow/)

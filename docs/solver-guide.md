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

## Choose a gradient for entropic OT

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

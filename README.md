# Wasserstein over Wasserstein

`wasserstein-over-wasserstein` computes Wasserstein over Wasserstein distances and transport plans, with faster sliced and sparse solvers. Compare **collections of point clouds or token embeddings** by treating each sample as a distribution of points.

- **Compare text corpora at the token level.** Represent each document by the hidden states of its tokens under a shared encoder, then compare the two collections with Double-Sliced Wasserstein (DSW). [SOL paper](https://arxiv.org/abs/2610.06513) · [SOL on PyPI](https://pypi.org/project/sol-metric/)
- **Build couplings for hierarchical flow matching.** Match source and target clouds, then match the points within each paired cloud. [Generalized Wasserstein Flow Matching](https://arxiv.org/abs/2605.08424)
- **Compare real and generated point clouds.** Use DSW as a fast alternative to OT nearest-neighbor accuracy (OT-NNA), or calibrate DSW as a two-sample statistic with permutations. [Point cloud study, §5.3](https://arxiv.org/html/2509.22138v2#S5.SS3)

## Quick start

```sh
python -m pip install wasserstein-over-wasserstein
```

```python
import numpy as np
from wasserstein_over_wasserstein import dsw

rng = np.random.default_rng(7)
reference = rng.normal(size=(8, 24, 3))
candidate = reference + rng.normal(0, 0.15, reference.shape)
print(dsw(reference, candidate, slices=64, seed=7).distance)
```

Upgrading from [`sparse-wow`](https://pypi.org/project/sparse-wow/)? Install `wasserstein-over-wasserstein` for current releases. The new distribution also provides the original top-level `sparse_wow` imports. If both distributions are installed, use `wasserstein_over_wasserstein` to select the current release.

Arrays have shape `(samples, points, dimensions)`. Pass a list of arrays for samples with different point counts, or use `MetaMeasure` to supply weights. Use `hierarchical_wasserstein(..., return_plan=True, return_inner_plans=True)` with OT solvers at both levels to get nested couplings. [Solver guide and runnable recipes](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md)

## Solver options

| Option | Use |
|---|---|
| `exact`, `sinkhorn`, `support`, `sinkslot` | Either OT level. `support` minimizes cost on sliced edges. `sinkslot` additionally uses the sliced coupling as its KL reference. |
| `bures_diag`, `bures_full` | Inner Gaussian proxies fitted with diagonal or full covariance. |
| `sliced`, `InnerCost("linear", reference=cloud)` | Inner sliced-Wasserstein quantile or linearized Wasserstein barycentric embeddings. |
| `dsw(x, y, seed=7)`, `vsw(x, y, seed=7)` | Direct sliced distances. With `return_plan=True`, they also return the mean of the lifted outer slice plans. |

Diagonal Bures, sliced Wasserstein, and linearized Wasserstein embed each cloud once. The full outer cost matrix then comes from a batched squared Euclidean distance calculation, saving an inner transport solve per cloud pair.

### SinkSLOT and sparse acceleration

Sparse outer solvers use DSW to propose cloud edges and evaluate inner costs only on those edges. Sparse inner solvers use point projections. You can also supply your own outer coupling with `outer_prior`, or use the standalone solver with a matrix or a callable that evaluates selected edges.

```python
from wasserstein_over_wasserstein import OTSolver, sliced_plan, solve_ot

a, b = reference[0], candidate[0]
prior = sliced_plan(a, b, slices=16, seed=7)
ot = solve_ot(lambda i, j: ((a[i] - b[j]) ** 2).sum(axis=-1),
              solver=OTSolver("sinkslot", epsilon=0.5, tol=1e-5, max_iter=4000), prior=prior)
assert ot.converged
```

Entropic solvers report `cost` for the transport term and `objective` for the KL-regularized value. Hierarchical `squared_cost` uses the transport terms. Check `converged` and `marginal_error` when choosing epsilon and the iteration limit. Sparse plans use SciPy CSR or PyTorch COO.

CPU calculations use compiled NumPy and SciPy routines plus the optional C extension for sparse graph construction, edge scoring, and SinkSLOT reductions. The existing `exact_wow` and `sparse_wow` uniform-cloud APIs still work, including `return_point_assignment=True`. [Original SinkSLOT walkthrough](https://moepien.github.io/blog/sliced-wow/) · [Plan illustration](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/benchmarks/dsw-plan.svg) · [Earlier native benchmark](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/benchmarks/native-results.json)

To build the optional C extension with a local compiler, install from source with `python -m pip install --no-binary wasserstein-over-wasserstein wasserstein-over-wasserstein`. To install the development version, use `python -m pip install git+https://github.com/MoePien/wasserstein-over-wasserstein.git`.

### Gromov–Wasserstein third lower bound

`tlb` takes the two within-space pairwise distance matrices. Each row becomes a 1D distance distribution. The same optional mass vector weights both its atoms and the outer rows.

```python
from wasserstein_over_wasserstein import dsw, tlb

source_distances = [[0, 1], [1, 0]]
target_distances = [[0, 3], [3, 0]]
bound = tlb(source_distances, target_distances, return_plan=True).distance
sliced = tlb(source_distances, target_distances, solver=dsw, slices=64, seed=7)
```

The default computes the unfused `TLB₂` with exact 1D inner transport and exact outer OT. Pass options such as `outer="sinkslot"` to the default solver. A custom `solver` receives the two `MetaMeasure` objects and all solver options, and determines the returned result. The GW lower-bound guarantee applies to the exact TLB. [Piening and Beinert, *A Novel Sliced Fused Gromov–Wasserstein Distance*, Eqs. (12–15)](https://arxiv.org/abs/2508.02364)

### PyTorch

Install `wasserstein-over-wasserstein[torch]` or use your existing PyTorch install. Float32 and float64 tensors keep their device. Sinkhorn, SinkSLOT, slicing, and proxy costs work on CUDA tensors. Exact and support OT choose the coupling on the CPU and differentiate the cost with that coupling fixed.

**Detach the plan by default.** Use detached plans for flow matching pairs. For a converged entropic solve with fixed weights and reference, `result.outer.objective` gives the envelope gradient with respect to the cost matrix while holding the plan fixed. Set `differentiate_plan=True` when the loss depends on the plan itself or you need the full derivative of the transport-only cost. That option backpropagates through the iterations and uses more memory. PyTorch full Bures adds a small diagonal jitter for Cholesky factorization. [Gradient example](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md#choose-a-gradient-for-entropic-ot)

### Python Optimal Transport (POT)

Use `POTSolver()` for exact dense OT or `POTSolver(reg=0.5)` for POT's KL-regularized Sinkhorn at either level. Install `wasserstein-over-wasserstein[pot]` to use the adapter. POT also provides tools for averaging distributions, including Gaussian mixture models. [Interoperability examples](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md#python-optimal-transport-pot) · [POT's GMM barycenter example](https://pythonot.github.io/auto_examples/barycenters/plot_gmm_barycenter.html)

### Small benchmarks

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

## For coding agents

The [solver guide](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md) covers inputs, return values, and checks for transport plans and test statistics. Context7 indexes the docs under [`/moepien/wasserstein-over-wasserstein`](https://context7.com/moepien/wasserstein-over-wasserstein). Install the optional [Agent Skill](https://github.com/MoePien/wasserstein-over-wasserstein/tree/main/skills/wasserstein-over-wasserstein) with this command.

```sh
npx skills add MoePien/wasserstein-over-wasserstein --skill wasserstein-over-wasserstein
```

## Citation

If you use this library in research, please cite both papers it builds on. The flow matching paper evaluates the nested transport and approximation methods, and the DSW paper develops double slicing for meta-measures.

- Moritz Piening, Richard Duong, and Gabriele Steidl. NeurIPS 2026. [*Generalized Wasserstein Flow Matching: Nested Couplings for Point Cloud Generation*](https://arxiv.org/abs/2605.08424).
- Moritz Piening and Robert Beinert. ICLR 2026. [*Slicing Wasserstein over Wasserstein via Functional Optimal Transport*](https://proceedings.iclr.cc/paper_files/paper/2026/hash/88549904b871acbd676fb7c81581b0c2-Abstract-Conference.html).

Please also cite the paper for any of these methods you use.

- **Token-level corpus comparison with SOL.** Gregor Kornhardt, Moritz Piening, Jannis Chemseddine, and Gabriele Steidl. To appear at ICLR 2027. [*SOL: Measuring Gaps between Text Distributions by Double Sliced Wasserstein Metrics*](https://arxiv.org/abs/2610.06513) · [`sol-metric` on PyPI](https://pypi.org/project/sol-metric/).
- **VSW.** Elaheh Akbari, Ahmadreza Moradipari, Kyungtae Han, Hamed Pirsiavash, Yikun Bai, Rocio Diaz Martin, and Soheil Kolouri. arXiv:2610.20743, 2026. [*Vertical Sliced Wasserstein Distances for Meta-Measures*](https://arxiv.org/abs/2610.20743).
- **SinkSLOT.** Ian Hsieh, Soumya Snigdha Kundu, Tom Vercauteren, and Reuben Dorent. arXiv:2608.28262, 2026. [*SinkSLOT: Sinkhorn via Sparse Lifted Optimal Transport*](https://arxiv.org/abs/2608.28262).
- **TLB and sliced TLB.** Moritz Piening and Robert Beinert. AAAI 2026. [*A Novel Sliced Fused Gromov–Wasserstein Distance*](https://arxiv.org/abs/2508.02364).
- **Linearized Wasserstein.** Wei Wang, Dejan Slepčev, Saurav Basu, John A. Ozolek, and Gustavo K. Rohde. IJCV 2013. [*A Linear Optimal Transportation Framework for Quantifying and Visualizing Variations in Sets of Images*](https://pmc.ncbi.nlm.nih.gov/articles/PMC3667970/).

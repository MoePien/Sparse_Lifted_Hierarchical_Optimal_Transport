# Wasserstein over Wasserstein

`sparse-wow` compares collections of empirical measures with independently configurable inner and outer optimal transport. It also implements Double-Sliced Wasserstein (DSW) and Vertical Sliced Wasserstein (VSW).

```sh
python -m pip install git+https://github.com/MoePien/Sparse_Lifted_Hierarchical_Optimal_Transport.git
```

For a published release, use `python -m pip install sparse-wow`. The portable PyPI wheel uses NumPy and SciPy. To build the optional C extension from source, use `python -m pip install --no-binary sparse-wow sparse-wow` with a C compiler.

```python
import numpy as np
from sparse_wow import OTSolver, hierarchical_wasserstein

rng = np.random.default_rng(7)
x = rng.normal(size=(8, 24, 2))
y = x[::-1] + rng.normal(0, 0.15, x.shape)

result = hierarchical_wasserstein(
    x, y, inner="exact", outer=OTSolver("sinkslot", epsilon=0.5, slices=16),
    seed=7, return_plan=True, return_inner_plans=True,
)
print(result.distance, result.converged)
outer_plan = result.plan
point_plans = result.inner_plans  # keyed by positive outer edges (i, j)
```

Arrays have shape `(clouds, points, dimensions)`. Use `MetaMeasure(clouds, weights=..., point_weights=...)` for weighted inputs and pass a list of clouds for varying point counts. Conditional point plans carry unit mass. Multiply each by its outer edge mass for the corresponding joint coupling.

| Option | Use |
|---|---|
| `exact`, `sinkhorn`, `support`, `sinkslot` | Either OT level. `support` minimizes cost on sliced edges. `sinkslot` additionally uses the sliced coupling as its KL reference. |
| `bures_diag`, `bures_full` | Inner Gaussian proxies fitted with diagonal or full covariance. |
| `sliced`, `InnerCost("linear", reference=cloud)` | Inner sliced-Wasserstein quantile or linearized Wasserstein barycentric embeddings. These and diagonal Bures use squared Euclidean pairwise costs. |
| `dsw(x, y, seed=7)`, `vsw(x, y, seed=7)` | Direct sliced distances. With `return_plan=True`, they also return the mean of the lifted outer slice plans. |

### SinkSLOT and sparse acceleration

Sparse outer solvers use DSW to propose cloud edges and evaluate inner costs only on those edges. Sparse inner solvers use point projections. You can also supply your own outer coupling with `outer_prior`, or use the standalone solver with a matrix or a callable that evaluates selected edges.

```python
from sparse_wow import sliced_plan, solve_ot

a, b = x[0], y[0]
prior = sliced_plan(a, b, slices=16, seed=7)
ot = solve_ot(lambda i, j: ((a[i] - b[j]) ** 2).sum(axis=-1),
              solver=OTSolver("sinkslot", epsilon=0.1), prior=prior)
```

Entropic solvers report `cost` for the transport term and `objective` for the KL-regularized value. Hierarchical `squared_cost` uses the transport terms. Check `converged` and `marginal_error` when choosing epsilon and the iteration limit. Sparse plans use SciPy CSR or PyTorch COO.

CPU calculations use compiled NumPy and SciPy routines plus the optional C extension for sparse graph construction, edge scoring, and SinkSLOT reductions. The existing `exact_wow` and `sparse_wow` uniform-cloud APIs still work, including `return_point_assignment=True`. [Original SinkSLOT walkthrough](https://moepien.github.io/blog/sliced-wow/) · [Plan illustration](https://github.com/MoePien/Sparse_Lifted_Hierarchical_Optimal_Transport/blob/main/benchmarks/dsw-plan.svg) · [Earlier native benchmark](https://github.com/MoePien/Sparse_Lifted_Hierarchical_Optimal_Transport/blob/main/benchmarks/native-results.json)

### Gromov–Wasserstein third lower bound

`tlb` takes the two within-space pairwise distance matrices. Each row becomes a 1D distance distribution. The same optional mass vector weights both its atoms and the outer rows.

```python
from sparse_wow import dsw, tlb

bound = tlb(source_distances, target_distances, return_plan=True).distance
sliced = tlb(source_distances, target_distances, solver=dsw, slices=64, seed=7)
```

The default computes the unfused `TLB₂` with exact 1D inner transport and exact outer OT. Pass options such as `outer="sinkslot"` to the default solver. A custom `solver` receives the two `MetaMeasure` objects and all solver options, and determines the returned result. The GW lower-bound guarantee applies to the exact TLB. [Piening and Beinert, *A Novel Sliced Fused Gromov–Wasserstein Distance*, Eqs. (12–15)](https://arxiv.org/abs/2508.02364)

### PyTorch

Install the `torch` extra or use your existing PyTorch install. Float32 and float64 tensors keep their device. Sinkhorn, SinkSLOT, slicing, and proxy costs work on CUDA tensors. Exact and support OT solve on the CPU and differentiate the cost through the chosen coupling. By default, entropic plan gradients are held fixed. Use `result.outer.objective` as a regularized loss or pass `differentiate_plan=True` to an `OTSolver` to backpropagate through its iterations. PyTorch full Bures adds a small diagonal jitter for Cholesky factorization.

### Small benchmarks

Each comparison uses **8 clouds of 24 points in 2D**, with six perturbation levels per family. Times are single-threaded CPU medians with NumPy/SciPy and include the outer plan. Agreement is mean relative error in squared cost for OT solvers and Spearman rank correlation (ρ) for proxies and sliced distances. [Full results](https://github.com/MoePien/Sparse_Lifted_Hierarchical_Optimal_Transport/blob/main/benchmarks/hierarchy-results.json)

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

With ε = 0.5, SinkSLOT at both levels missed the marginal tolerance of 3 × 10⁻⁵ in 10 of 12 comparisons after 800 iterations. In a separate benchmark with 64–128 clouds, the C extension sped up the original support-restricted solver by 1.23–1.61×. [Native results](https://github.com/MoePien/Sparse_Lifted_Hierarchical_Optimal_Transport/blob/main/benchmarks/native-results.json)

**Scaling and sample complexity.** For $N$ clouds per side and $n$ points per cloud, exact WoW evaluates $N^2$ inner problems with $n^2$ point costs each. With uniform outer weights, $L$ slices propose at most $LN$ cloud pairs. For bounded laws in $d>4$, the expected squared $W_2$ distance to the population has a generic $O(n^{-2/d})$ bound. The VSW paper bounds the expected squared VSW distance to the population by $O(N^{-1/2}+n^{-1})$ under its compact-domain assumptions and reports similar slopes from $d=2$ to $100$. With the quantile grid or Fourier basis fixed, quadrupling the number of independent slices halves the Monte Carlo standard error of the squared sliced estimate. A 24-point cloud gives full Bures a sample covariance of rank at most 23. [Empirical Wasserstein rates](https://arxiv.org/abs/1312.2128) · [DSW, Appendix C](https://arxiv.org/html/2509.22138v2) · [VSW, §3.3](https://arxiv.org/html/2610.20743v1)

To reproduce, install with `python -m pip install -e ".[benchmark]"` and run `python benchmarks/hierarchy.py`.

## Citation

If you use this library in research, please cite both papers it builds on. The flow matching paper evaluates the nested transport and approximation methods, and the DSW paper develops double slicing for meta-measures.

- Moritz Piening, Richard Duong, and Gabriele Steidl. NeurIPS 2026. [*Generalized Wasserstein Flow Matching: Nested Couplings for Point Cloud Generation*](https://arxiv.org/abs/2605.08424).
- Moritz Piening and Robert Beinert. ICLR 2026. [*Slicing Wasserstein over Wasserstein via Functional Optimal Transport*](https://proceedings.iclr.cc/paper_files/paper/2026/hash/88549904b871acbd676fb7c81581b0c2-Abstract-Conference.html).

Please also cite the paper for any of these methods you use.

- **VSW.** Elaheh Akbari, Ahmadreza Moradipari, Kyungtae Han, Hamed Pirsiavash, Yikun Bai, Rocio Diaz Martin, and Soheil Kolouri. arXiv:2610.20743, 2026. [*Vertical Sliced Wasserstein Distances for Meta-Measures*](https://arxiv.org/abs/2610.20743).
- **SinkSLOT.** Ian Hsieh, Soumya Snigdha Kundu, Tom Vercauteren, and Reuben Dorent. arXiv:2608.28262, 2026. [*SinkSLOT: Sinkhorn via Sparse Lifted Optimal Transport*](https://arxiv.org/abs/2608.28262).
- **TLB and sliced TLB.** Moritz Piening and Robert Beinert. AAAI 2026. [*A Novel Sliced Fused Gromov–Wasserstein Distance*](https://arxiv.org/abs/2508.02364).
- **Linearized Wasserstein.** Wei Wang, Dejan Slepčev, Saurav Basu, John A. Ozolek, and Gustavo K. Rohde. IJCV 2013. [*A Linear Optimal Transportation Framework for Quantifying and Visualizing Variations in Sets of Images*](https://pmc.ncbi.nlm.nih.gov/articles/PMC3667970/).

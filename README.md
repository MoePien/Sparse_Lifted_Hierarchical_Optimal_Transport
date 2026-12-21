# Wasserstein over Wasserstein

Compare two collections of **point clouds or token embeddings**. Wasserstein over Wasserstein matches samples across collections and points within each matched pair. Use the exact solvers for nested transport plans, or use slicing to compare collections quickly.

- **Compare text corpora at the token level.** Embed each document's tokens with a shared encoder, then compare the resulting document clouds with Double-Sliced Wasserstein (DSW). [SOL paper](https://arxiv.org/abs/2610.06513) · [SOL on PyPI](https://pypi.org/project/sol-metric/)
- **Build couplings for hierarchical flow matching.** Sample cloud pairs and their point matches to train a generative flow. [Generalized Wasserstein Flow Matching](https://arxiv.org/abs/2605.08424)
- **Compare real and generated point clouds.** In the ModelNet-10 study, DSW took **0.25 s** versus **8.5 s** for OT nearest-neighbor accuracy (OT-NNA). [Point cloud study, §5.3](https://arxiv.org/html/2509.22138v2#S5.SS3) · [Two-sample test recipe](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md#compare-two-samples-of-point-clouds)

## Quick start

Requires Python 3.10 or later.

```sh
python -m pip install wasserstein-over-wasserstein
```

```python
import numpy as np
from wasserstein_over_wasserstein import dsw, hierarchical_wasserstein

rng = np.random.default_rng(7)
reference = rng.normal(size=(8, 24, 3))
candidate = reference + rng.normal(0, 0.15, reference.shape)
print("Distance to itself:", dsw(reference, reference, slices=64, seed=7).distance)
print("Distance to perturbed clouds:", dsw(reference, candidate, slices=64, seed=7).distance)

result = hierarchical_wasserstein(
    reference, candidate, return_plan=True, return_inner_plans=True,
)
cloud_plan, point_plans = result.plan, result.inner_plans
```

The first distance is zero and the perturbation gives a positive distance. The default exact solve returns an `(8, 8)` cloud coupling. For every cloud pair `(i, j)` that transports positive mass, `point_plans[i, j]` gives a `(24, 24)` point coupling.

Inputs have shape `(samples, points, dimensions)`. Pass a list of arrays if the point counts vary, or use `MetaMeasure` to supply weights. [Solver guide and runnable recipes](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md)

## Solver options

| Option | Use |
|---|---|
| `exact`, `sinkhorn`, `support`, `sinkslot` | Either OT level. `support` minimizes cost on sliced edges. `sinkslot` additionally uses the sliced coupling as its KL reference. |
| `bures_diag`, `bures_full` | Inner Gaussian proxies fitted with diagonal or full covariance. |
| `sliced`, `InnerCost("linear", reference=cloud)` | Inner sliced-Wasserstein quantile or linearized Wasserstein barycentric embeddings. |
| `dsw(x, y, seed=7)`, `vsw(x, y, seed=7)` | Direct sliced distances. With `return_plan=True`, they also return the mean of the lifted outer slice plans. |

Diagonal Bures, sliced Wasserstein, and linearized Wasserstein embed each cloud once. The full outer cost matrix then comes from a batched squared Euclidean distance calculation, saving an inner transport solve per cloud pair.

### SinkSLOT and sparse acceleration

SinkSLOT uses a sliced coupling to choose which edges to evaluate and as the reference for entropic OT. At the outer level this can skip most inner solves. Supply your own coupling with `outer_prior`, or use `solve_ot` with precomputed costs or a callable that computes selected edges. [SinkSLOT example and convergence checks](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md#sinkslot-and-sparse-acceleration) · [Original SinkSLOT walkthrough](https://moepien.github.io/blog/sliced-wow/)

The PyPI wheel uses NumPy and SciPy. A source build with a compiler can also use the optional C kernels. Install with `python -m pip install --no-binary wasserstein-over-wasserstein wasserstein-over-wasserstein`.

### Gromov–Wasserstein third lower bound

`tlb(Cx, Cy)` accepts one within-space distance matrix per input. It applies exact 1D WoW by default for the unfused GW third lower bound. Pass a 1D WoW solver such as `solver=dsw` to compare the row distributions by slicing. [TLB example](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md#compare-pairwise-distance-matrices-with-tlb)

### PyTorch

Install `wasserstein-over-wasserstein[torch]`. Sinkhorn, SinkSLOT, slicing, and proxy costs accept CUDA tensors. Exact and support solvers choose their couplings on the CPU. Entropic plans are detached by default. Use `result.outer.objective` for the regularized loss or `differentiate_plan=True` when the loss depends on the plan. [Gradient conventions and example](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md#choose-a-gradient-for-entropic-ot)

### Python Optimal Transport (POT)

Use `POTSolver()` for exact dense OT or `POTSolver(reg=0.5)` for POT's KL-regularized Sinkhorn at either level. Install `wasserstein-over-wasserstein[pot]` to use the adapter. POT also provides tools for averaging distributions, including Gaussian mixture models. [Interoperability examples](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md#python-optimal-transport-pot) · [POT's GMM barycenter example](https://pythonot.github.io/auto_examples/barycenters/plot_gmm_barycenter.html)

## Benchmarks

- **Small 2D batches.** For 8 clouds per collection and 24 points per cloud, exact WoW took **5.4–6.5 ms** across Gaussian mixtures and warped Gaussians. The four inner proxies with exact outer OT took **0.49–3.74 ms** and ranked the six perturbation levels in the same order as exact WoW. DSW took about **1.1 ms** with the same rank agreement.
- **Larger 32D batches.** For 48 clouds per collection and 64 points per cloud, exact WoW took **1,825 ms**. Keeping the inner solve exact and using outer SinkSLOT took **368 ms** with **12.2%** mean relative squared-cost error. Outer support OT took **460 ms** with **8.5%** error.
- **Scaling.** Exact WoW evaluates all `N²` cloud pairs, and high-dimensional empirical Wasserstein estimates can need many points per cloud. With uniform weights, `L` outer slices propose at most `LN` pairs. DSW and VSW estimate sliced distances. The slice count controls projection error.

Timings are single-threaded CPU medians. [Full table, sample complexity, and reproduction](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md#benchmark-details)

Current releases use the new PyPI name. The original top-level `sparse_wow` imports also work. [Migration details](https://github.com/MoePien/wasserstein-over-wasserstein/blob/main/docs/solver-guide.md#upgrade-from-sparse-wow)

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

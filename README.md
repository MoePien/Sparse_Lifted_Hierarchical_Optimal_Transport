# Sparse Lifted Hierarchical Optimal Transport

Compare two batches of point clouds and find which clouds and points match. The Python library provides exact Wasserstein over Wasserstein (WoW) and a faster approximation that uses sliced transport plans to decide which pairs to consider.

## Quick start

```sh
python -m pip install git+https://github.com/MoePien/Sparse_Lifted_Hierarchical_Optimal_Transport.git
```

```python
import numpy as np
from sparse_wow import exact_wow, sparse_wow

rng = np.random.default_rng(7)
source = rng.normal(size=(16, 64, 3))
target = source[::-1] + rng.normal(0, 0.15, source.shape)

result = sparse_wow(source, target, seed=7, return_point_assignment=True)
print(result.distance, result.squared_cost)

matched = target[result.assignment[:, None], result.point_assignment]
midpoint = (source + matched) / 2

reference = exact_wow(source, target)
```

Both batches have shape `(clouds, points, dimensions)` and uniform weights. Use more `outer_slices` or `inner_slices` to consider more candidate pairs. Set `inner_slices=None` to solve point matching exactly for each candidate cloud pair.

## Examples and benchmarks

- [Blog walkthrough](https://moepien.github.io/blog/sliced-wow/) and [how slicing gives a transport plan](benchmarks/dsw-plan.svg).
- [Growing circles](benchmarks/circles.svg) and [warped circles](benchmarks/warped-circles.svg), interpolated by moving matched points linearly.
- [Scaling and random baselines](benchmarks/scaling.svg) with [raw results](benchmarks/results.json). To reproduce from a checkout, install with `python -m pip install -e ".[benchmark]"` and run `python benchmarks/run.py`, then `python benchmarks/plot.py`.

## Citation

This library has no accompanying paper. If you use it for scientific research, please cite the two papers it builds on.

- Ian Hsieh, Soumya Snigdha Kundu, Tom Vercauteren, and Reuben Dorent. [*SinkSLOT: Sinkhorn via Sparse Lifted Optimal Transport*](https://arxiv.org/abs/2608.28262). arXiv:2608.28262, 2026.
- Moritz Piening and Robert Beinert. [*Slicing Wasserstein over Wasserstein via Functional Optimal Transport*](https://proceedings.iclr.cc/paper_files/paper/2026/hash/88549904b871acbd676fb7c81581b0c2-Abstract-Conference.html). ICLR, 2026.

## Optimizers
- [Adam the original](https://arxiv.org/pdf/1412.6980)
- [AdamW](https://arxiv.org/pdf/1711.05101)
- [ASMGrad](https://arxiv.org/pdf/1904.09237)
- [Lion](https://arxiv.org/pdf/2302.06675)
- [LARS/LAMB](https://arxiv.org/pdf/1708.03888)
- [AdaHessian](https://arxiv.org/pdf/2006.00719)
- [Lookahead](https://arxiv.org/pdf/1907.08610)
- [Sharpness aware](https://arxiv.org/pdf/2010.01412)

## On performance
- [Comparison of SOTA optimizers (2025-09-22)](https://arxiv.org/pdf/2509.18396)
- [Benchmarking Deep Learning Optimizers (2020-07-03)](https://arxiv.org/pdf/2007.01547)

## Seeded evaluation utilities

The paper seeded-evaluation rerun is maintained here after first being staged in
`/work/finale/drafts/multiseed_rerun`.

```bash
uv run --extra gradient-filtering python experiments/gradient_filtering/run_multiseed.py --seeds 0,1,2,3,4 --device cuda
uv run --extra gradient-filtering python experiments/gradient_filtering/analyze_pairwise_statistics.py
```

`run_multiseed.py` reuses tuned hyperparameters from the benchmark output and
writes resumable raw, aggregate, and report artifacts. `analyze_pairwise_statistics.py`
computes the non-XOR stratified rank-sum comparisons used by the filtering
paper section.



```
In the @oscillate.py  file implement a custom torch optimizer. It should work as follows
1. Take the gradient of all parameters as a flat 1D vector `grad`
2. If the flag is set in optimizer's constructor, apply RMSProp normalization to it, otherwise continue without that.
3. Store the new value of `grad` in a history buffer of `N` entries (N is a constructor parameter), which will be filled with identical values on the first iteration. Note that order of elements in history is not important so just have a rolling buffer with a single pointer resetting upon overflow. Aside from H, we will store a tensor for time of size `N` initialized to 0.
4. Take the history H and compute H^T @ H (this is a hermitian matrix of size NxN), and compute it's eigenvalues and eigenvectors.
5. Use that to compute singular values of H and right singular vectors of H, in order of decreasing singular values (note that this is similar to PCA except there is no centering step)
6. Let `p` be the first right singular vector scaled by first eigenvalue, and `q` be the second right singular vector scaled by second eigenvalue. Project all H onto P and Q and denote resulting dot products as `H @ p` and `H @ q`.
7. Take NUFFT of those two time series as a function of time. Use `TorchKbNufft`.
8. Take a step in the direction of `p` times learning rate. Advance time by learning rate (note that yes, you advance time by constant. This is going to change later so you must still use NUFFT).
9. Finally, see @utils.py file for an implementation of recorder. Record all intermediate values:
	- parameters
	- gradient
	- scaled gradient
	- eigenvalues
	- eigenvectors
	- singular values
	- p
	- q
	- NUFFT results
	- learning rate
	- step

Once you implement this optimizer, give an example of using it for the following dummy landscapes:
- A quadratic bowl (of 2 parameters)
- A saddle point (x^2 - y^2 + 0.001 * (x^2 + y^2)^2)
- A noisy quadratic bowl
- A noisy saddle point
- A negative 2D Gaussian
Use plotly to visualize the trajectory of the optimizer in the parameter space as a 3D plot of f(x, y).
```

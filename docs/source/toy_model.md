# Sampling a two-dimensional Gaussian

This tutorial follows `examples/toy_model.py`, which combines a fixed-dimensional prior, a log likelihood, an ensemble move, and parallel tempering.

## Target distribution

The likelihood is a zero-mean Gaussian in $\theta=(x,y)$ with covariance

$$
\Sigma = \begin{bmatrix}1 & 1/2 \\ 1/2 & 1/2\end{bmatrix}.
$$

```{literalinclude} ../../examples/toy_model.py
:language: python
:start-at: cov =
:end-at: cov_inv =
```

Both parameters have independent uniform priors on $[-3,3)$. Consequently, the posterior is proportional to this Gaussian **inside the prior bounds** and zero outside them. It is a truncated Gaussian. 
```{literalinclude} ../../examples/toy_model.py
:language: python
:start-at: priors =
:end-at: toylikelihood =
```

The likelihood object must provide `calc_log_likelihood(state)` and return a scalar log likelihood. In this example, `state.params` contains `x` and `y` in the insertion order of the prior dictionary. The sampler evaluates the prior separately.

## MPI and random numbers

```{literalinclude} ../../examples/toy_model.py
:language: python
:start-at: nwalker =
:end-at: ts.random.seed(iproc)
```

Four walkers at two temperatures require eight processes. The example seeds the package's random generator with the MPI rank, providing a simple reproducible setup with different seeds per process. For a workflow using spawned seed sequences, see the RJ example and `ts.random.create_seeds`.

## Proposal and temperature ladder

```{literalinclude} ../../examples/toy_model.py
:language: python
:start-at: move = ts.move.StretchMove
:end-at: temp =
```

`StretchMove` uses other walkers at the same temperature to propose updates. Its current constructor requires an even number of walkers and at least twice as many walkers as parameter dimensions. Here, four walkers satisfy both conditions for two dimensions.

The example passes a duplicate of the sampler communicator to the move, giving its MPI communication a separate context. Keep the same participating processes and rank order.

## Running and saving samples

```{literalinclude} ../../examples/toy_model.py
:language: python
:start-at: nstep =
:end-at: sampler.run(
```

`Sampler.run(state0, nstep, nburn, thin)` first performs `nburn` proposal cycles without saving samples. It then saves `nstep` states per walker and temperature, performing `thin` proposal cycles before each save. Each cycle also attempts temperature swaps. These settings therefore perform $500 + 1000\times20 = 20500$ cycles per process and save 1000 states per walker and temperature.

`Prior.draw_sample()` returns the initial parameter array; `Sampler.run` wraps it in a `State` and calculates its initial log prior and log likelihood.

```{warning}
Each run recreates the output HDF5 file in write mode, replacing any existing contents. The parent directory must already exist.
```

From the repository root:

```bash
mkdir -p .tmp
cd examples
mpiexec -n 8 python toy_model.py
```

The output is `.tmp/toy_model.h5` relative to the repository root.

## Reading results

After the MPI job finishes, run this analysis from the repository root in a regular Python process:

```python
import numpy as np
import matplotlib.pyplot as plt
import tjsampler as ts

result = ts.result.Result(".tmp/toy_model.h5")
samples = result.samples_params()  # shape: (1000 * 4, 2)
print(np.cov(samples, rowvar=False))
fig = result.plot_dist_params(truths=[0., 0.])
plt.show()
```

`Result.samples_params()` selects temperature index `0` by default and combines samples across saved steps and walkers. These 4000 rows are MCMC samples and should not be assumed independent. Use `iwalker` to select one walker or `itemp` to select another temperature. Increasing `thin` alone does not demonstrate convergence.

```{figure} _static/toy_model.pdf
:width: 500px
:alt: Example marginal and joint distributions of x and y.

Illustrative parameter distribution; finite runs can produce different estimates.
```

The HDF5 layout is:

| Dataset | Shape | Contents |
| --- | --- | --- |
| `betas` | `(ntemp,)` | Inverse temperature ladder |
| `iwt` | `(nstep, nproc, 2)` | Current `[iwalker, itemp]` labels for each MPI rank |
| `samples/model` | `(nstep, nwalker, ntemp)` | Integer model identifiers |
| `samples/params` | `(nstep, nwalker, ntemp, maxndim)` | Parameter values |
| `log_likelihood` | `(nstep, nwalker, ntemp)` | Untempered log likelihoods |
| `log_prior` | `(nstep, nwalker, ntemp)` | Log priors, including model probabilities |

Root attributes `nwalker` and `ntemp` record the ensemble size. `iwt` tracks process labels after the final swap of each saved interval; it is not an additional sample array.

Dataset attributes record model names, dimensions, and parameter names. The single-model case uses the internal model name `"_"`.

## Running with Slurm

A single-node Slurm script for this example can use:

```bash
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1

# Submit from the examples directory with the Python environment activated.
mpiexec -n 8 python -u toy_model.py
```

Use the MPI launcher supported by your cluster. Request resources for all eight processes; any local oversubscription settings depend on the MPI implementation and cluster policy.

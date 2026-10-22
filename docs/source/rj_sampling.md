# Reversible-jump model selection

This tutorial follows `examples/rj_sampling.py`. It samples both the model identity and its parameters, comparing a constant with a straight line.

```{caution}
Reversible-jump sampling is experimental and requires further testing. The figures below illustrate the example rather than validate model probabilities or convergence.
```

## Simulated data and candidate models

The example generates 100 observations at evenly spaced points on $[0,1]$:

$$
s(x) = h(x) + n, \qquad n \sim \mathcal{N}(0,0.1^2).
$$

where $h(x) = 1 + 0.05x$.

```{figure} _static/rj_sampling_signal.pdf
:width: 500px
:alt: Simulated noisy observations and the underlying linear signal.

A simulated data set for the regression example.
```

The candidate models are

$$
h(x) = \begin{cases}
a_0, & m=\text{degree0}, \\
a_0+a_1x, & m=\text{degree1}.
\end{cases}
$$

Although the data are generated from a line, a finite noisy data set does not guarantee that the linear model will dominate the posterior.

## Communicator, seeds, and shared data

```{literalinclude} ../../examples/rj_sampling.py
:language: python
:start-at: nwalker =
:end-at: ts.random.seed(seed)
```

`Split_type(MPI.COMM_TYPE_SHARED)` creates a communicator for processes that can share memory. The example uses four walkers and two temperatures **within that communicator**, so run all eight processes on one shared-memory node. Across multiple nodes, this split creates separate groups; it does not share the data across nodes.

Rank 0 creates child `SeedSequence` objects with `ts.random.create_seeds(nproc)` and scatters one to each process. All subsequent package draws use the process-specific generator.

```{literalinclude} ../../examples/rj_sampling.py
:language: python
:start-at: nsample =
:end-at: plt.savefig(
```

Only rank 0 allocates storage for the shared signal array and generates the noise realization. Every process views the same memory through `Shared_query(0)`. The two `Fence` calls bracket initialization so that sampling starts after the data are available. The shared window must remain alive while the likelihood accesses the array. A broadcast would also distribute identical data, but would keep a separate copy on each process.

## Model and parameter priors

```{literalinclude} ../../examples/rj_sampling.py
:language: python
:start-at: priors = {
:end-at: priors = ts.prior.ModelPrior
```

`ModelPrior` maps each model name to `(model_probability, parameter_priors)`. Here the model probabilities are both 0.5, $a_0\sim U(0.5,1.5)$ in both models, and $a_1\sim U(-0.2,0.2)$ in `degree1`. Supply normalized model probabilities. Parameter order follows the prior dictionary: `[a0]` or `[a0, a1]`.

## Log likelihood

```{literalinclude} ../../examples/rj_sampling.py
:language: python
:start-at: class ToyLikelihood:
:end-at: toylikelihood =
```

`state.model` selects the regression function and `state.params` supplies its coefficients. With known noise standard deviation $\sigma=0.1$, the log likelihood is

$$
\log\mathcal{L} = -\frac{1}{2\sigma^2}\sum_i[s_i-h(x_i)]^2
- N\log(\sqrt{2\pi}\sigma).
$$

The sampler adds the joint model and parameter log prior separately.

## Within-model and between-model moves

```{literalinclude} ../../examples/rj_sampling.py
:language: python
:start-at: def trans_lifdim
:end-at: move = ts.move.ModelMove
```

`GaussianMHMove` updates coefficients within each model. A one-dimensional argument specifies the **variances** of independent Gaussian increments, which explains the squared scales in the example.

`RJMove` describes the transitions between models. Its nested lists align as follows:

| Argument | Meaning in this example |
| --- | --- |
| `models` | Source models, in order: `degree0`, `degree1` |
| `trans_models` | Allowed destination models for each source |
| `trans_probs` | Destination proposal probabilities; each row sums to one |
| `add_params` | Auxiliary-variable prior for each directed transition |
| `trans_funs` | Dimension-matching transformation for each transition |
| `log_jacobs` | Log absolute Jacobian determinant of each transformation |

From `degree0` to `degree1`, the move draws a slope from its uniform prior and appends it to `[a0]`. The reverse move removes the slope and returns it as the reverse auxiliary variable. Each transformation returns `(new_params, new_params_added)`. The empty `Prior({})` supplies a zero-length auxiliary array where no new variable is needed. These append/remove transformations have unit absolute Jacobian determinant, so their log Jacobians are zero.

The acceptance calculation includes the forward and reverse model proposal probabilities, auxiliary-variable densities, and Jacobian term. Both directed transitions must be specified consistently.

`ModelMove(within_move, rjmove)` performs a within-model proposal followed by a between-model proposal in each cycle. It does not randomly choose just one of the two.

## Running the sampler

```{literalinclude} ../../examples/rj_sampling.py
:language: python
:start-at: temp = ts.temp.Temperature
:end-at: sampler.run(
```

`ModelPrior.draw_sample()` returns a `State` containing a sampled model and its parameters. This run performs 500 burn-in cycles, then saves 1500 states per walker and temperature with 30 cycles between saves: $500+1500\times30=45500$ cycles per process.

From the repository root, on a single node:

```bash
mkdir -p .tmp
cd examples
mpiexec -n 8 python rj_sampling.py
```

The script writes `.tmp/rj_sampling.h5` and `.tmp/rj_sampling_signal.pdf` relative to the repository root. Existing files at these paths are replaced.

## Inspecting the posterior

After sampling completes, analyze the results from the repository root:

```python
import matplotlib.pyplot as plt
import tjsampler as ts

result = ts.result.Result(".tmp/rj_sampling.h5")
model_samples = result.samples_model()  # shape: (1500, 4)
line_samples = result.samples_params("degree1")  # shape: (N_degree1, 2)
model_fig = result.plot_dist_model()
params_fig = result.plot_dist_params("degree1", truths=[1., .05])
plt.show()
```

By default, these methods select temperature index `0`. `plot_dist_model()` shows normalized model visit frequencies, which estimate posterior model probabilities only when mixing and convergence are adequate. Parameter samples for `degree1` are conditional on visiting that model; they combine saved steps and walkers and exclude visits to `degree0`.

```{figure} _static/rj_sampling_modeldist.pdf
:width: 500px
:alt: Example posterior visit frequencies for the constant and linear models.

Illustrative model visit frequencies.
```

```{figure} _static/rj_sampling_paradist.pdf
:width: 500px
:alt: Example coefficient distributions conditional on the linear model.

Illustrative parameter posterior conditional on `degree1`.
```

For direct HDF5 access, parameter storage is padded to the largest model dimension. Use the model identifiers and dimension attributes to identify valid entries, or use `samples_params(model)` to select the appropriate coefficients automatically.

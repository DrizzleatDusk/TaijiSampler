# TaijiSampler

TaijiSampler is an MPI-based Markov chain Monte Carlo (MCMC) sampler developed for the Taiji Data Challenge II (TDC-II). It supports parallel tempering, ensemble stretch moves, and reversible-jump sampling between models with different parameter dimensions.

```{warning}
This is a personal project under active development. Interfaces and algorithms may change, and the reversible-jump implementation requires further testing. The examples illustrate usage; they do not establish convergence or suitability for a particular analysis.
```

## Installation

Install from the repository root:

```bash
python -m pip install .
```

The runtime dependencies are listed in `pyproject.toml`. Sampling requires a working MPI implementation and an MPI-enabled build of HDF5 and h5py: results are written collectively through h5py's `mpio` driver. Installing the Python dependencies alone does not guarantee parallel HDF5 support.

Check the active Python environment before running an example:

```bash
python -c "from mpi4py import MPI; import h5py; print(MPI.Get_library_version()); print('Parallel HDF5:', h5py.get_config().mpi)"
```

`Parallel HDF5` must be `True` for sampling. Serial result analysis does not require parallel HDF5 support.

## Processes, walkers, and temperatures

Each MPI process holds one chain state. The sampler arranges processes into `nwalker` walkers and `ntemp` temperature slots, so the communicator must contain exactly

$$
N_{\mathrm{processes}} = N_{\mathrm{walkers}} N_{\mathrm{temperatures}}.
$$

At inverse temperature $\beta$, the target density is proportional to

$$
p(m, \theta)\,\mathcal{L}(m, \theta)^\beta.
$$

Only the likelihood is tempered. By default, `Temperature(comm, nwalker, ntemp)` uses $\beta_i = 3.5^{-i}$; index `0` is the untempered posterior. A custom ladder can be supplied through `betas`, whose length determines `ntemp`.

```{warning}
The current default temperature gradient setting is overly simplistic, serving merely as a placeholder to enable the program to run.
```

After each proposal cycle, the sampler attempts swaps between adjacent temperature levels. The implementation exchanges walker and temperature labels rather than transferring the parameter arrays. A process therefore need not retain its initial temperature throughout a run. Results are indexed by the current walker and temperature labels.

## Running the examples

Both examples use four walkers and two temperatures, requiring eight MPI processes. Their output paths are relative to the working directory. From the repository root, run:

```bash
mkdir -p .tmp
cd examples
mpiexec -n 8 python toy_model.py
mpiexec -n 8 python rj_sampling.py
```

The RJ example must run on a single shared-memory node. See its tutorial for the communicator details.

```{toctree}
:maxdepth: 2
:caption: User Guide

toy_model
rj_sampling
```

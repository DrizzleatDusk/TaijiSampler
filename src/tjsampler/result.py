# Results to save and operate MCMC inference.
import numpy as np
import h5py
import matplotlib.pyplot as plt
from .plotlib import plot_corner

class Result:
    def __init__(self, filename, comm=None):
        self.filename = filename
        self.comm = comm

    def open(self, mode="r"):
        if self.comm is None:
            self.file = h5py.File(self.filename, mode)
        else:
            self.file = h5py.File(self.filename, mode, driver="mpio", comm=self.comm)
    
    def close(self):
        if hasattr(self, "file"):
            self.file.close()

    def reset(self, nstep, sampler):
        """Reset the structure of h5 file."""
        nwalker = sampler.nwalker
        ntemp = sampler.temp.ntemp
        ndim = sampler.prior.maxndim
        nproc = self.comm.Get_size()
        self._iproc = sampler.temp.iproc

        self.open("w")
        try:
            self.file.attrs["nwalker"] = nwalker
            self.file.attrs["ntemp"] = ntemp
            self.file.create_dataset("betas", data=sampler.temp.betas)
            logprior_dst = self.file.create_dataset("log_prior", shape=(nstep, nwalker, ntemp), dtype="f8")
            loglike_dst = self.file.create_dataset("log_likelihood", shape=(nstep, nwalker, ntemp), dtype="f8")
            
            sample_grp = self.file.create_group("samples")
            model_dst = sample_grp.create_dataset("model", shape=(nstep, nwalker, ntemp), dtype="i4")
            model_dst.attrs["model"] = list(sampler.prior.ndim.keys())
            model_dst.attrs["ndim"] = list(sampler.prior.ndim.values())
            param_dst = sample_grp.create_dataset("params", shape=(nstep, nwalker, ntemp, ndim), dtype="f8")
            for model, prior in sampler.prior.items():
                param_dst.attrs[model] = list(prior.prior_params)

            iwt_dst = self.file.create_dataset("iwt", shape=(nstep, nproc, 2), dtype="i4")
            
            self._model_int = dict(map(reversed, enumerate(sampler.prior.keys())))
            self._istep = 0
        finally:
            self.file.close()

    def save_step(self, iwalker, itemp, state):
        """Save a state drawn from MCMC.
        
        Parameters
        ----------
        istep : int
        iwalker : int
        itemp : int
        state : State
        """
        # if not hasattr(self, "file") or not bool(self.file):
        #     self.open("a")
        self.file["log_prior"][self._istep, iwalker, itemp] = state.log_prior
        self.file["log_likelihood"][self._istep, iwalker, itemp] = state.log_likelihood
        self.file["samples"]["model"][self._istep, iwalker, itemp] = self._model_int[state.model]
        self.file["samples"]["params"][self._istep, iwalker, itemp, :state.ndim] = state.params
        self.file["iwt"][self._istep, self._iproc, :] = [iwalker, itemp]

        self._istep += 1

    def log_prior(self, istep=None, iwalker=None, itemp=0):
        if istep is None:   istep = slice(None)
        if iwalker is None: iwalker = slice(None)
        if itemp is None:   itemp = slice(None)

        with h5py.File(self.filename, "r") as f:
            ans = f["log_prior"][istep, iwalker, itemp]
        return ans

    def log_likelihood(self, istep=None, iwalker=None, itemp=0):
        if istep is None:   istep = slice(None)
        if iwalker is None: iwalker = slice(None)
        if itemp is None:   itemp = slice(None)

        with h5py.File(self.filename, "r") as f:
            ans = f["log_likelihood"][istep, iwalker, itemp]
        return ans

    def samples_model(self, istep=None, iwalker=None, itemp=0):
        """Sample of model.
        
        Parameters
        ----------
        itemp : index
            Index of temperature.
        """
        if istep is None:   istep = slice(None)
        if iwalker is None: iwalker = slice(None)
        if itemp is None:   itemp = slice(None)

        with h5py.File(self.filename, "r") as f:
            ans = f["samples"]["model"][istep, iwalker, itemp]
        return ans

    def samples_params(self, model="_", istep=None, iwalker=None, itemp=0):
        """Sample of parameters.
        
        Parameters
        ----------
        model : str
            Name of model.
        istep : index
        iwalker : index
            Index of walker.
        itemp : int
            Index of temperature.

        Notes
        -----
        Unlike `samples_model`, step and walker axes are squeezed.
        """
        if istep is None:   istep = slice(None)
        if iwalker is None: iwalker = slice(None)
        if itemp is None:   itemp = slice(None)

        with h5py.File(self.filename, "r") as f:
            ans = f["samples"]["params"][istep, iwalker, itemp]
            dst = f["samples"]["model"]

            model_int = list(dst.attrs["model"]).index(model)
            ndim = dst.attrs["ndim"][model_int]
            samples_model = self.samples_model(istep, iwalker, itemp)
            ans = ans[samples_model == model_int][:, :ndim]
        return ans

    def plot_dist_model(self, istep=None, iwalker=None, itemp=0, density=True):
        """Plot distribution of model.
        
        Parameters
        ----------
        itemp : int
        """
        with h5py.File(self.filename, "r") as f:
            model = f["samples"]["model"].attrs["model"]
        samples = self.samples_model(istep, iwalker, itemp).flatten()
        n = np.bincount(samples, minlength=len(model))
        if density:
            n = n / samples.size
        fig, ax = plt.subplots()
        ax.bar(model, n, color="#4e79a7")
        return fig

    def plot_dist_params(self, model="_", istep=None, iwalker=None, itemp=0, truths=None):
        """Plot distribution of parameters.
        
        Parameters
        ----------
        itemp : int
        """
        with h5py.File(self.filename, "r") as f:
            labels = f["samples"]["params"].attrs[model]
        samples = self.samples_params(model, istep, iwalker, itemp)
        fig = plot_corner(samples, labels=labels, truths=truths)
        return fig
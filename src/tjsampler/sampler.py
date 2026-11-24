from progressbar import progressbar
import numpy as np
from .prior import Prior, ModelPrior
from .move import Move, ModelMove
from .state import State
from .result import Result

class Sampler:
    """Parallel sampler class.
    
    Parameters
    ----------
    prior : Prior or ModelPrior
    lilelihood : Likelihood
    move : Move
    nwalker : int
    temp : Temperature
    outfile : str
    """
    def __init__(self, 
                 prior, likelihood, move, temp,
                 outfile,
                 comm=None):
        if isinstance(prior, Prior):
            self.prior = ModelPrior({"_": (1., prior)})
        elif isinstance(prior, ModelPrior):
            self.prior = prior
        else:
            raise TypeError("Unsupported type of prior.")
        self.likelihood = likelihood
        if isinstance(move, Move):
            self.move = ModelMove({"_": move})
        elif isinstance(move, dict):
            self.move = ModelMove(move)
        elif isinstance(move, tuple):
            self.move = ModelMove(*move)
        elif isinstance(move, ModelMove):
            self.move = move
        else:
            raise TypeError("Unsupported type of move.")
        self.temp = temp
        self.outfile = outfile

        self.temp_comm = self.temp.comm
        self.ntemp = temp.ntemp
        self.nwalker = temp.nwalker
        self.iproc = self.temp_comm.Get_rank()
        self.result = Result(self.outfile, self.temp_comm)
        self.comm = comm

    @property
    def iwalker(self):
        return self.temp.iwalker
    
    @property
    def itemp(self):
        return self.temp.itemp

    def update_state_log_priorlikelihood(self, state):
        state.log_prior = self.prior.calc_logprob(state)
        if state.log_prior == -np.inf:
            state.log_likelihood = 0.   # a placeholder
        else:
            state.log_likelihood = self.likelihood.calc_log_likelihood(state)

    def draw_sample(self, state0, nstep, thin):
        """Yield sample.

        Parameters
        ----------
        state0 : State
        nstep: int
        thin : int
        """
        if thin < 1:
            raise ValueError("thin must be greater than 0.")    
        state = state0

        step_iter = range(nstep)
        if self.iproc == 0:
            step_iter = progressbar(step_iter)

        for _ in step_iter:
            for _ in range(thin):
                log_posterior = state.log_prior + self.temp.calc_temp_log_likelihood(state.log_likelihood)
                state, log_posterior, _ = self.move.propose(state, log_posterior, self)
                self.temp.swap(state.log_likelihood)
            yield state
        
    def run(self, state0, nstep, nburn, thin):
        """Run sampler.
        
        Parameters
        ----------
        state0 : np.ndarray or State
            Initial sample.
        nstep : int
        nburn : int
        thin : int
        """
        if nstep < 0:
            raise ValueError("nstep must be non-negative.")
        if not isinstance(state0, State):
            state0 = State(state0)
        if state0.log_prior is None or state0.log_likelihood is None:
            self.update_state_log_priorlikelihood(state0)

        state = state0
        self.result.reset(nstep, self) 

        for state in self.draw_sample(state0, nburn, 1):
            pass
        try:
            if not hasattr(self.result, "file") or not bool(self.result.file):
                self.result.open("a")
            for state in self.draw_sample(state, nstep, thin):
                self.result.save_step(self.temp.iwalker, self.temp.itemp, state)
        finally:
            self.result.close()

class SerialSamplers:
    """
    Parameters
    ----------
    samplers : List of sampler
    """
    def __init__(self, samplers, comm=None):
        nsampler = len(samplers)
        if nsampler == 0:   raise ValueError("Empty sampler list.")
        if nsampler == 1:   raise ValueError("Single sampler.")
        self.nsampler = nsampler
        _temp = samplers[0].temp
        for i in range(1, self.nsampler):
            if _temp is not samplers[i].temp:
                raise ValueError("Temperature controlers of the samplers are not identical.")
        self.temp = _temp
        self.samplers = samplers
        self.comm = comm

        self.iproc = _temp.comm.Get_rank() 

    @property
    def iwalker(self):
        return self.temp.iwalker
    
    @property
    def itemp(self):
        return self.temp.itemp

    def draw_sample(self, states0, nstep, thin):
        """Yield sample.

        Parameters
        ----------
        state0 : List of state
        nstep: int
        thin : int
        """
        raise NotImplementedError

    def run(self, states0, nstep, nburn, thin):
        """Run sampler.
        
        Parameters
        ----------
        state0 : List of  state
            Initial states.
        nstep : int
        nburn : int
        thin : int
        """
        if len(states0) != self.nsampler:
            raise ValueError("Number of states is inconsistent with samplers.")
        if nstep < 0:
            raise ValueError("nstep must be non-negative.")
        for i, sampler in enumerate(self.samplers):
            if not isinstance(states0[i], State):
                states0[i] = State(states0[i])
        for i, sampler in enumerate(self.samplers):
            if states0[i].log_prior is None or states0[i].log_likelihood is None:
                self.samplers[i].update_state_log_priorlikelihood(states0[i])
            sampler.result.reset(nstep, sampler)

        states = states0
        for states in self.draw_sample(states0, nburn, 1):
            pass
        try:
            for sampler in self.samplers:
                if not hasattr(sampler.result, "file") or not bool(sampler.result.file):
                    sampler.result.open("a")
            for states in self.draw_sample(states, nstep, thin):
                for state, sampler in zip(states, self.samplers):
                    sampler.result.save_step(self.temp.iwalker, self.temp.itemp, state)
        finally:
            for sampler in self.samplers:
                sampler.result.close()            

# class Samplers:
#     """Specify the execution order of the sampler.
    
#     Parameters
#     ----------
#     sampler : Sampler
#     order : int
#     """
#     def __init__(self, sampler, comm):
#         self.sampler = sampler
#         self.comm = comm
#         self.iproc = comm.Get_rank()

#     def draw_sample(self, state0, nstep, thin):
#         """Yield sample."""
#         raise NotImplementedError 

#     def run(self, state0, nstep, nburn, thin):
#         """Run sampler.
        
#         Parameters
#         ----------
#         """
#         if nstep < 0:
#             raise ValueError("nstep must be non-negative.")
#         if not isinstance(state0, State):
#             state0 = State(state0)
#         if state0.log_prior is None:
#             state0.log_prior = self.sampler.prior.calc_logprob(state0)
#         if state0.log_likelihood is None:
#             state0.log_likelihood = self.sampler.likelihood.calc_log_likelihood(state0)

#         state = state0
#         self.sampler.result.reset(nstep, self.sampler) 

#         for state in self.draw_sample(state0, nburn, 1):
#             pass
#         try:
#             if not hasattr(self.sampler.result, "file") or not bool(self.sampler.result.file):
#                 self.sampler.result.open("a")
#             for i, state in enumerate(self.draw_sample(state, nstep, thin)):
#                 self.sampler.result.save_step(i, self.sampler.temp.iwalker, self.sampler.temp.itemp, state)
#         finally:
#             self.sampler.result.close()

    
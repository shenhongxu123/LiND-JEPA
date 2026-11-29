"""Seed-only repair for installed SWM 0.1.1 CubeEnv.reset.

The upstream method drops its seed before the parent reset, seeds variations
with None, and samples stabilization actions from an unseeded action space.
Keep its exact reset/state-override sequence, forwarding the declared seed to
all three independent environment random sources. No dynamics/cost changes.
"""
import numpy as np
from contextlib import contextmanager

PROTOCOL = 'swm011_cube_env_variation_cached_action_global_numpy_seed_v2'


@contextmanager
def legacy_numpy_seed(seed):
    """Upstream task selection also uses legacy np.random before parent reset."""
    if seed is None:
        yield
        return
    previous=np.random.get_state()
    try:
        np.random.seed(seed)
        yield
    finally:
        np.random.set_state(previous)


def install():
    from stable_worldmodel.envs.ogbench.cube_env import CubeEnv,DEFAULT_VARIATIONS
    from stable_worldmodel import spaces
    if getattr(CubeEnv.reset,'_release_seeded',False):
        return
    native_action_space=CubeEnv.action_space

    def action_space(self):
        # Upstream returns a NEW Box on every property access, so seeding one
        # temporary Box would not seed initialize_episode's later sample().
        if '_release_seeded_action_space' not in self.__dict__:
            self._release_seeded_action_space=native_action_space.__get__(self,CubeEnv)
        return self._release_seeded_action_space

    CubeEnv.action_space=property(action_space)

    def reset(self,seed=None,options=None,*args,**kwargs):
        options=options or {}
        spaces.reset_variation_space(self.variation_space,seed=seed,options=options,
                                     default_variations=DEFAULT_VARIATIONS)
        if seed is not None:
            self.action_space.seed(seed)
        with legacy_numpy_seed(seed):
            ob,info=super(CubeEnv,self).reset(seed=seed,options=options,*args,**kwargs)
        # Preserve upstream's optional state override and observation updates.
        if 'state' in options and options['state'] is not None:
            state=options['state']
            assert isinstance(state,np.ndarray),'State option must be a numpy ndarray!'
            assert state.ndim==1,'State option must be a 1D array!'
            assert state.shape[0]==self._model.nq+self._model.nv,'Invalid simulator state shape'
            self.set_state(state[:self._model.nq],state[self._model.nq:])
            self.pre_step();self.post_step()
            ob=self.compute_observation();info=self.get_reset_info()
        return ob,info

    reset._release_seeded=True
    CubeEnv.reset=reset

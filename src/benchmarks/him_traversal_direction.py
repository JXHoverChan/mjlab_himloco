"""Single-intervention diagnostics for signed lateral drift, not a deployed policy."""
import numpy as np
from tensordict import TensorDict

from src.tasks.velocity.rl.go2_reflection import ACTOR_TERMS, LateralReflection, joint_reflection


class ReflectedPolicy:
    """R_action π(R_observation o), with the history contract of the wrapped policy."""
    def __init__(self, policy, reflection):
        self.policy=policy
        self.reflection=reflection

    @property
    def history_length(self):
        return self.policy.history_length

    def __call__(self, obs):
        mirrored=TensorDict({'actor':self.reflection.history(obs['actor'])},batch_size=obs.batch_size)
        return self.reflection.action(self.policy(mirrored))


def reflected_policy(policy, reflection):
    return ReflectedPolicy(policy,reflection)


def heading_displacement(path, quat):
    """Decompose Δworld_y into heading-induced and heading-frame sideways motion.

    Uses the projected base-forward direction at the start of each interval.
    These terms are an exact splitting of displacement, not causal forces or slip.
    """
    path, quat = np.asarray(path,dtype=np.float64),np.asarray(quat,dtype=np.float64)
    if path.ndim!=2 or path.shape[1]!=2 or not len(path) or quat.shape!=(len(path),4) or not (
            np.isfinite(path).all() and np.isfinite(quat).all() and np.allclose(np.linalg.norm(quat,axis=1),1.,rtol=0.,atol=2e-5)):
        raise ValueError('Root XY and wxyz attitude must be aligned and normalized')
    w,x,y,z=quat[:-1].T
    fx,fy=1.-2.*(y*y+z*z),2.*(w*z+x*y)
    norm=np.hypot(fx,fy)
    if (norm<1e-6).any():
        raise ValueError('Heading is undefined when the base x axis is vertical')
    c,s=fx/norm,fy/norm
    dx,dy=np.diff(path,axis=0).T
    forward=c*dx+s*dy
    sideways=-s*dx+c*dy
    return float(np.dot(s,forward)),float(np.dot(c,sideways))

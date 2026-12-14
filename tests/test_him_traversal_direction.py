import numpy as np
import pytest
import torch
from tensordict import TensorDict

from src.benchmarks.him_traversal_direction import (
    LateralReflection, heading_displacement, joint_reflection, reflected_policy,
)

NAMES = tuple(f'{leg}_{joint}_joint' for leg in ('FL','FR','RL','RR') for joint in ('hip','thigh','calf'))


def test_reflection_of_named_joints_and_all_history_blocks():
    signs, ids = joint_reflection(NAMES, NAMES)
    assert signs == (-1,1,1)*4
    assert ids == (3,4,5,0,1,2,9,10,11,6,7,8)
    with pytest.raises(ValueError):
        joint_reflection(NAMES, NAMES[1:]+NAMES[:1])
    m = LateralReflection(NAMES, NAMES, 'cpu')
    history=torch.arange(2*6*47, dtype=torch.float32).reshape(2,6,47)
    reflected=m.history(history)
    for start in (11,23,35):
        assert torch.equal(reflected[..., start:start+12], history[..., [start+i for i in ids]]*torch.tensor(signs))
    assert torch.equal(reflected[..., :11], history[..., :11]*torch.tensor([-1,1,-1,1,-1,1,1,-1,-1,1,1]))
    assert torch.equal(m.history(reflected), history)
    assert torch.equal(m.action(m.action(history[:,0,35:])), history[:,0,35:])


def test_policy_conjugation_transforms_every_frame_without_mutation_or_averaging():
    m=LateralReflection(NAMES,NAMES,'cpu')
    history=torch.arange(6*47,dtype=torch.float32).reshape(1,6,47)
    original=history.clone()
    class Policy:
        history_length = 6
        def __call__(self,d):
            v=d['actor']
            return .2*v[:,0,11:23]+.4*v[:,-1,23:35]+v[:,-1,1:2]
    pi=Policy()
    obs=TensorDict({'actor':history},batch_size=[1])
    adapter=reflected_policy(pi,m)
    from src.benchmarks.blind_loco.environment import validate_observation
    validate_observation(obs,adapter.history_length)  # exact guard at the traversal call site
    assert torch.equal(adapter(obs),m.action(pi(TensorDict({'actor':m.history(history)},batch_size=[1]))))
    assert torch.equal(obs['actor'],original)


@pytest.mark.parametrize('yaw,delta,expected',[ (0.,(2.,1.),(0.,1.)),
    (np.pi/2,(1.,2.),(2.,0.)),(-np.pi/2,(-1.,-2.),(-2.,0.)) ])
def test_decomposition_has_analytic_limits(yaw,delta,expected):
    q=np.array([np.cos(yaw/2),0.,0.,np.sin(yaw/2)])
    xy=np.array([[0.,0.],delta]); quat=np.stack([q,q])
    a,b=heading_displacement(xy,quat)
    np.testing.assert_allclose([a,b],expected,atol=1e-12)
    assert a+b==pytest.approx(delta[1])
    assert heading_displacement(xy[:1],quat[:1])==(0.,0.)

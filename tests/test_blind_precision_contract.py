"""CPU-only tests: observer contract and restoration, never local CUDA."""
import torch
import pytest
from tensordict import TensorDict
from src.tasks.velocity.rl.himactor import HIMActor
from src.tasks.velocity.rl.himencoder import HIMEncoder
from src.experiment_control.precision_contract import check_fixed_input


def model_and_input():
    torch.manual_seed(91)
    h=torch.randn(8,5,47)
    obs=TensorDict({'actor':h},batch_size=[8])
    encoder=HIMEncoder(47,5,hidden_dims=(16,8),predict_velocity=True,obs_normalization=True)
    actor=HIMActor(obs,{'actor':['actor']},'actor',12,encoder,hidden_dims=(16,8),obs_normalization=True)
    actor.eval()
    return actor,h,obs


def test_reference_is_same_precision_and_does_not_modify_actor():
    actor,h,obs=model_and_input()
    before={k:v.clone() for k,v in actor.state_dict().items()}
    production=torch.backends.cuda.matmul.fp32_precision
    with torch.inference_mode():actual=actor(obs)
    result,tensors=check_fixed_input(actor,h,actual)
    assert result['production_matmul_precision_restored']
    assert result['gpu_vs_cpu_fp64_max_abs']==0.
    assert tensors['cpu_fp64_action'].dtype==torch.float64
    assert torch.backends.cuda.matmul.fp32_precision==production
    for k,v in actor.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)


def test_precision_restored_even_when_observer_throws(monkeypatch):
    actor,h,obs=model_and_input()
    production=torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision='tf32'
    with torch.inference_mode():actual=actor(obs)
    original=HIMActor.forward
    def fail_ieee(self,observation,*args,**kwargs):
        if observation['actor'].dtype==torch.float32 and torch.backends.cuda.matmul.fp32_precision=='ieee':
            raise RuntimeError('Deliberate observer fault')
        return original(self,observation,*args,**kwargs)
    monkeypatch.setattr(HIMActor,'forward',fail_ieee)
    try:
        with pytest.raises(RuntimeError,match='Deliberate observer fault'):check_fixed_input(actor,h,actual)
        assert torch.backends.cuda.matmul.fp32_precision=='tf32'
    finally:torch.backends.cuda.matmul.fp32_precision=production

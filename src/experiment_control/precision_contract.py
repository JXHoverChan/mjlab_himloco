"""Observer-only numerical recomputation; never change the deployed policy dtype.

TF32 and IEEE float32 are different numerical contracts. A CPU/GPU equality test
must compare like precision. Always restore the production backend setting even
when the diagnostic fails; the rollout actor and simulator are not modified.
"""
from __future__ import annotations
import copy


def check_fixed_input(actor, history, actual_actions):
    import torch
    from tensordict import TensorDict
    n=history.shape[0]
    name=actor.source_obs_group
    cpu=copy.deepcopy(actor).cpu()
    cpu64=copy.deepcopy(cpu).double()
    gpu64=copy.deepcopy(actor).double()
    def obs(value):return TensorDict({name:value},batch_size=[n])
    production=torch.backends.cuda.matmul.fp32_precision
    with torch.inference_mode():
        cpu_result=cpu(obs(history.cpu()))
        cpu_reference=cpu64(obs(history.cpu().double()))
        gpu_reference=gpu64(obs(history.double())).cpu()
        try:
            torch.backends.cuda.matmul.fp32_precision='ieee'
            ieee_result=actor(obs(history)).cpu()
        finally:
            torch.backends.cuda.matmul.fp32_precision=production
    result={'production_matmul_precision':production,
            'actual_production_vs_cpu_fp32_max_abs':float((actual_actions.cpu()-cpu_result).abs().max()),
            'ieee_gpu_vs_cpu_fp32_max_abs':float((ieee_result-cpu_result).abs().max()),
            'gpu_vs_cpu_fp64_max_abs':float((gpu_reference-cpu_reference).abs().max()),
            'production_matmul_precision_restored':torch.backends.cuda.matmul.fp32_precision==production,
            'scope':'Copied FP64 reference and observer-only IEEE FP32 recomputation; no policy/physics precision intervention'}
    # Use the SAME strict FP32 tolerance that failed for mixed TF32/IEEE. No
    # looser threshold is substituted for the failed mixed-contract assertion.
    torch.testing.assert_close(ieee_result,cpu_result,rtol=2e-5,atol=2e-5)
    torch.testing.assert_close(gpu_reference,cpu_reference,rtol=1e-10,atol=1e-10)
    if not result['production_matmul_precision_restored']:raise RuntimeError('Observer changed production precision')
    tensors={'history':history.cpu(),'actual_production_action':actual_actions.cpu(),
             'cpu_fp32_action':cpu_result,'gpu_ieee_fp32_action':ieee_result,
             'cpu_fp64_action':cpu_reference,'gpu_fp64_action':gpu_reference}
    return result,tensors

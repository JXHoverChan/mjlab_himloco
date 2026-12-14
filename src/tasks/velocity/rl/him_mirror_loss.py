"""Actor-only symmetry loss primitive for a future opt-in HIM-PPO experiment.

Does not alter the optimizer, rollout data, critic, or inference path. Call with
an audited reflection of the named actor history and the matching action space.
"""
from collections.abc import Callable

from tensordict import TensorDict
from torch import Tensor
from torch.nn import functional as F


def actor_mirror_mean_loss(
    actor: Callable,
    history: Tensor,
    native_mean: Tensor,
    reflect_history: Callable[[Tensor], Tensor],
    reflect_action: Callable[[Tensor], Tensor],
    *,
    group: str = 'actor',
) -> Tensor:
    """Penalize change in action *meaning* between an observation and its reflection.

    The native mean is a detached label. The reflected branch uses deterministic
    output so it does not resample or overwrite the PPO action distribution.
    """
    if history.ndim != 3 or native_mean.ndim != 2 or history.shape[0] != native_mean.shape[0]:
        raise ValueError('Expected paired [N, history, features] and [N, actions]')
    mirrored = TensorDict({group: reflect_history(history)}, batch_size=[history.shape[0]])
    predicted = actor(mirrored, stochastic_output=False)
    target = reflect_action(native_mean.detach())
    if predicted.shape != target.shape or target.shape != native_mean.shape:
        raise ValueError('Actor mirror mean and reference have different action shapes')
    return F.mse_loss(predicted, target)


def backward_actor_mirror_loss(
    actor: Callable, history: Tensor, native_mean: Tensor, reflection, *,
    coefficient: float, chunk_size: int, group: str = 'actor',
) -> Tensor:
    """Accumulate exactly the full mean gradient without keeping a second large graph.

    The caller zeros PPO grads once before both losses and steps/clips once after
    both. The per-chunk weight is its exact share of the original minibatch.
    """
    count=history.shape[0]
    if not count or native_mean.shape[0]!=count or chunk_size<1:
        raise ValueError('Invalid paired mirror minibatch/chunk size')
    target=native_mean.detach()
    total=history.new_zeros(())
    for start in range(0,count,chunk_size):
        end=min(start+chunk_size,count)
        value=actor_mirror_mean_loss(actor,history[start:end],target[start:end],
                                    reflection.history,reflection.action,group=group)
        weight=(end-start)/count
        (value*(coefficient*weight)).backward()
        total=total+value.detach()*weight
    return total

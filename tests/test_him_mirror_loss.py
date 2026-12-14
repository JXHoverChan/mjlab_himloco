import pytest
import torch

from src.benchmarks.him_traversal_direction import LateralReflection
from src.tasks.velocity.rl.him_mirror_loss import actor_mirror_mean_loss


ORDER = tuple(f'{leg}_{kind}_joint' for leg in ('FL','FR','RL','RR') for kind in ('hip','thigh','calf'))


def test_equivariant_actor_mean_has_zero_loss_without_postprocessing():
    maps = LateralReflection(ORDER, ORDER, 'cpu')
    history = torch.arange(6*47*3,dtype=torch.float32).reshape(3,6,47)
    def actor(obs, *, stochastic_output):
        assert not stochastic_output
        return obs['actor'][:,-1,35:]
    value = actor_mirror_mean_loss(actor,history,history[:,-1,35:],maps.history,maps.action)
    assert value.item() == 0.


def test_gradient_follows_only_mirrored_branch_and_uses_all_worlds():
    maps = LateralReflection(ORDER, ORDER, 'cpu')
    h = torch.zeros(2,5,47)
    native = torch.arange(24,dtype=torch.float32).reshape(2,12).requires_grad_()
    reflected = torch.full((2,12),.5,requires_grad=True)
    def actor(obs, *, stochastic_output):
        assert torch.equal(maps.history(h),obs['actor'])
        assert not stochastic_output
        return reflected
    v = actor_mirror_mean_loss(actor,h,native,maps.history,maps.action)
    delta = reflected.detach() - maps.action(native.detach())
    assert v.item() == pytest.approx(delta.square().mean().item())
    v.backward()
    assert native.grad is None
    torch.testing.assert_close(reflected.grad,2*delta/delta.numel())
    with pytest.raises(ValueError,match='Expected paired'):
        actor_mirror_mean_loss(actor,h,native[:1],maps.history,maps.action)


def test_uneven_chunks_match_full_batch_even_when_ppo_grad_is_present():
    from copy import deepcopy
    from src.tasks.velocity.rl.him_mirror_loss import backward_actor_mirror_loss
    torch.manual_seed(41)
    maps = LateralReflection(ORDER, ORDER, 'cpu')
    h = torch.randn(11,5,47,dtype=torch.float64)
    a = torch.nn.Linear(47,12,dtype=torch.float64)
    b = deepcopy(a)
    def policy(network):
        return lambda obs, *, stochastic_output: network(obs['actor'][:,-1])
    native_a = a(h[:,-1]); native_b = b(h[:,-1])
    for prediction in (native_a,native_b):
        (.2*prediction.abs().mean()).backward(retain_graph=True)
    loss = actor_mirror_mean_loss(policy(a),h,native_a,maps.history,maps.action)
    (.1*loss).backward()
    got = backward_actor_mirror_loss(policy(b),h,native_b,maps,coefficient=.1,chunk_size=4)
    torch.testing.assert_close(got,loss.detach(),atol=1e-12,rtol=1e-12)
    for x,y in zip(a.parameters(),b.parameters()):
        torch.testing.assert_close(x.grad,y.grad,atol=1e-12,rtol=1e-12)


def test_real_him_update_keeps_auxiliary_and_native_sampling_counters():
    from copy import deepcopy
    from dataclasses import asdict
    from types import SimpleNamespace as NS
    from tensordict import TensorDict
    from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_him_runner_cfg
    from src.tasks.velocity.rl.go2_reflection import ACTOR_TERMS
    from src.tasks.velocity.rl.himppo import HIM_PPO
    robot = NS(joint_names=ORDER,data=NS(default_joint_pos=torch.zeros(4,12)))
    action = NS(target_names=ORDER,cfg=NS(use_default_offset=True,clip=None,scale=.25))
    realized = NS(observation_manager=NS(active_terms={'actor':ACTOR_TERMS},
        group_obs_term_dim={'actor':[(5,d) for d in (3,3,3,2,12,12,12)]},
        get_term_cfg=lambda group,name:NS(scale=None,clip=None)),
        scene={'robot':robot},action_manager=NS(get_term=lambda name:action))
    env = NS(num_envs=4,num_actions=12,unwrapped=realized)
    def data():
        return TensorDict({'actor':torch.randn(4,5,47), 'critic':torch.randn(4,64),
            'target_encoder':torch.randn(4,45), 'velocity':torch.randn(4,3)}, batch_size=[4])
    torch.manual_seed(299)
    observations=[data() for i in range(3)]
    cfg=asdict(unitree_go2_him_runner_cfg()); cfg['num_steps_per_env']=2
    for m in ('actor','critic'):cfg[m]['hidden_dims']=(16,)
    cfg['algorithm'].update(num_learning_epochs=1,num_mini_batches=1,schedule='fixed',max_grad_norm=1e6)
    for m in ('source_encoder','target_encoder'):cfg['algorithm'][m]['hidden_dims']=(16,)
    def run(coefficient):
        local=deepcopy(cfg);local['algorithm'].update(actor_mirror_loss_coef=coefficient,actor_mirror_chunk_size=3)
        torch.manual_seed(597)
        alg=HIM_PPO.construct_algorithm(observations[0],env,local,'cpu')
        with torch.no_grad():
            acts=[]
            for before,after in zip(observations,observations[1:]):
                acts.append(alg.act(before).clone())
                alg.process_env_step(after,torch.arange(4,dtype=torch.float32),torch.zeros(4,dtype=torch.bool),{})
            alg.compute_returns(observations[-1])
        losses=alg.update()
        return alg,losses,acts,torch.get_rng_state().clone()
    native,nloss,nact,nrng=run(0.)
    reflected,rloss,ract,rrng=run(.1)
    assert all(torch.equal(a,b) for a,b in zip(nact,ract)) and torch.equal(nrng,rrng)
    assert 'actor_mirror' not in nloss and rloss['actor_mirror']>0
    for k,v in nloss.items():assert rloss[k]==v
    for attr in ('source_encoder','target_encoder','critic'):
        for x,y in zip(getattr(native,attr).parameters(),getattr(reflected,attr).parameters()):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
    assert torch.equal(native.prototypes,reflected.prototypes)
    assert any(not torch.equal(x,y) for x,y in zip(native.actor.mlp.parameters(),reflected.actor.mlp.parameters()))
    assert native.completed_learning_iterations==reflected.completed_learning_iterations==1
    for alg in (native,reflected):
        for opt in (alg.ppo_optimizer,alg.encoder_optimizer):
            assert {int(s['step']) for s in opt.state.values()}=={1}


def test_glide_reflection_negates_phase_and_integrates_into_him_ppo():
    from copy import deepcopy
    from dataclasses import asdict
    from types import SimpleNamespace as NS
    from tensordict import TensorDict
    from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_him_runner_cfg
    from src.tasks.velocity.rl.go2_reflection import ACTOR_TERMS, LateralReflection as VelLateralReflection
    from src.tasks.velocity.rl.himppo import HIM_PPO

    glide = VelLateralReflection(ORDER, ORDER, 'cpu', negate_phase=True)
    assert glide.negate_phase is True
    hist = torch.randn(3, 6, 47)
    hist[:, :, 9:11] = torch.tensor([[0.6, -0.8]])
    reflected = glide.history(hist)
    torch.testing.assert_close(reflected[:, :, 9:11], -hist[:, :, 9:11])
    # Standing (phase=(0, 0)) remains strictly fixed at zero.
    stand = hist.clone()
    stand[:, :, 9:11] = 0.0
    assert torch.equal(glide.history(stand)[:, :, 9:11], torch.zeros(3, 6, 2))
    # Involution check.
    torch.testing.assert_close(glide.history(reflected), hist)

    robot = NS(joint_names=ORDER, data=NS(default_joint_pos=torch.zeros(4, 12)))
    action = NS(target_names=ORDER, cfg=NS(use_default_offset=True, clip=None, scale=.25))
    realized = NS(observation_manager=NS(active_terms={'actor': ACTOR_TERMS},
        group_obs_term_dim={'actor': [(5, d) for d in (3, 3, 3, 2, 12, 12, 12)]},
        get_term_cfg=lambda group, name: NS(scale=None, clip=None)),
        scene={'robot': robot}, action_manager=NS(get_term=lambda name: action))
    env = NS(num_envs=4, num_actions=12, unwrapped=realized)
    obs0 = TensorDict({'actor': torch.randn(4, 5, 47), 'critic': torch.randn(4, 64),
        'target_encoder': torch.randn(4, 45), 'velocity': torch.randn(4, 3)}, batch_size=[4])
    cfg = asdict(unitree_go2_him_runner_cfg())
    for m in ('actor', 'critic'):
        cfg[m]['hidden_dims'] = (16,)
    for m in ('source_encoder', 'target_encoder'):
        cfg['algorithm'][m]['hidden_dims'] = (16,)
    cfg['algorithm'].update(actor_mirror_loss_coef=0.1, actor_mirror_chunk_size=2, actor_mirror_phase_negate=True)
    alg = HIM_PPO.construct_algorithm(obs0, env, deepcopy(cfg), 'cpu')
    assert alg.actor_mirror_phase_negate is True
    assert alg.actor_reflection is not None and alg.actor_reflection.negate_phase is True
    sample_h = torch.ones(2, 5, 47)
    assert torch.equal(alg.actor_reflection.history(sample_h)[:, :, 9:11], -torch.ones(2, 5, 2))


def test_actor_mirror_warmup_iters_linear_ramp_and_validation():
    from copy import deepcopy
    from dataclasses import asdict
    from types import SimpleNamespace as NS
    from tensordict import TensorDict
    import src.tasks.velocity.rl.himppo as himppo_mod
    from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_him_runner_cfg
    from src.tasks.velocity.rl.go2_reflection import ACTOR_TERMS
    from src.tasks.velocity.rl.himppo import HIM_PPO

    robot = NS(joint_names=ORDER, data=NS(default_joint_pos=torch.zeros(4, 12)))
    action = NS(target_names=ORDER, cfg=NS(use_default_offset=True, clip=None, scale=.25))
    realized = NS(observation_manager=NS(active_terms={'actor': ACTOR_TERMS},
        group_obs_term_dim={'actor': [(5, d) for d in (3, 3, 3, 2, 12, 12, 12)]},
        get_term_cfg=lambda group, name: NS(scale=None, clip=None)),
        scene={'robot': robot}, action_manager=NS(get_term=lambda name: action))
    env = NS(num_envs=4, num_actions=12, unwrapped=realized)
    def data():
        return TensorDict({'actor': torch.randn(4, 5, 47), 'critic': torch.randn(4, 64),
            'target_encoder': torch.randn(4, 45), 'velocity': torch.randn(4, 3)}, batch_size=[4])
    obs_seq = [data() for _ in range(3)]
    cfg = asdict(unitree_go2_him_runner_cfg())
    cfg['num_steps_per_env'] = 2
    for m in ('actor', 'critic'):
        cfg[m]['hidden_dims'] = (16,)
    for m in ('source_encoder', 'target_encoder'):
        cfg['algorithm'][m]['hidden_dims'] = (16,)

    bad_neg = deepcopy(cfg)
    bad_neg['algorithm'].update(actor_mirror_loss_coef=0.1, actor_mirror_warmup_iters=-1)
    with pytest.raises(ValueError, match='mirror-loss contract'):
        HIM_PPO.construct_algorithm(obs_seq[0], env, bad_neg, 'cpu')
    bad_bool = deepcopy(cfg)
    bad_bool['algorithm'].update(actor_mirror_loss_coef=0.1, actor_mirror_warmup_iters=True)
    with pytest.raises(ValueError, match='mirror-loss contract'):
        HIM_PPO.construct_algorithm(obs_seq[0], env, bad_bool, 'cpu')

    base_cfg = deepcopy(cfg)
    base_cfg['algorithm'].update(
        num_learning_epochs=1, num_mini_batches=1, schedule='fixed', max_grad_norm=1e6,
        actor_mirror_loss_coef=0.2, actor_mirror_chunk_size=4, actor_mirror_phase_negate=True,
        actor_mirror_warmup_iters=4,
    )
    alg = HIM_PPO.construct_algorithm(obs_seq[0], env, base_cfg, 'cpu')
    seen_coefs = []
    orig_fn = himppo_mod.backward_actor_mirror_loss
    def spy(*args, **kwargs):
        seen_coefs.append(kwargs['coefficient'])
        return orig_fn(*args, **kwargs)
    himppo_mod.backward_actor_mirror_loss = spy
    try:
        for _ in range(6):
            with torch.no_grad():
                for before, after in zip(obs_seq, obs_seq[1:]):
                    alg.act(before)
                    alg.process_env_step(after, torch.zeros(4), torch.zeros(4, dtype=torch.bool), {})
                alg.compute_returns(obs_seq[-1])
            alg.update()
    finally:
        himppo_mod.backward_actor_mirror_loss = orig_fn

    expected = [0.2 * (0.1 + 0.9 * min(1.0, k / 4.0)) for k in range(6)]
    assert seen_coefs == pytest.approx(expected)
    assert alg._mirror_update_step == 6

    const_cfg = deepcopy(cfg)
    const_cfg['algorithm'].update(
        num_learning_epochs=1, num_mini_batches=1, schedule='fixed',
        actor_mirror_loss_coef=0.2, actor_mirror_chunk_size=4, actor_mirror_warmup_iters=0,
    )
    alg_const = HIM_PPO.construct_algorithm(obs_seq[0], env, const_cfg, 'cpu')
    const_coefs = []
    def spy_const(*args, **kwargs):
        const_coefs.append(kwargs['coefficient'])
        return orig_fn(*args, **kwargs)
    himppo_mod.backward_actor_mirror_loss = spy_const
    try:
        for _ in range(2):
            with torch.no_grad():
                for before, after in zip(obs_seq, obs_seq[1:]):
                    alg_const.act(before)
                    alg_const.process_env_step(after, torch.zeros(4), torch.zeros(4, dtype=torch.bool), {})
                alg_const.compute_returns(obs_seq[-1])
            alg_const.update()
    finally:
        himppo_mod.backward_actor_mirror_loss = orig_fn
    assert const_coefs == pytest.approx([0.2, 0.2])

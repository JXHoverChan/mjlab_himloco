"""Sagittal reflection of the verified Go2 proprioception/action coordinates."""
from itertools import product

import torch


JOINTS = {f'{leg}_{kind}_joint' for leg,kind in product(('FL','FR','RL','RR'),('hip','thigh','calf'))}
ACTOR_TERMS = ('base_ang_vel','projected_gravity','command','phase','joint_pos','joint_vel','actions')
# A plane reflection of y: axial angular velocity transforms as -R, gravity as R.
# Intent transforms as (vx,-vy,-wz); the shared scalar clock is left unchanged.
FRAME_PREFIX_SIGNS = (-1,1,-1, 1,-1,1, 1,-1,-1, 1,1)
FRAME_PREFIX_SIGNS_PHASE_NEGATE = (-1,1,-1, 1,-1,1, 1,-1,-1, -1,-1)


def joint_reflection(joint_names, action_names):
    names=tuple(joint_names)
    if len(names)!=12 or set(names)!=JOINTS or names!=tuple(action_names):
        raise ValueError('Unverified joint order or action/observation layout for Go2 reflection')
    opposites = str.maketrans('LR','RL')
    return (tuple(-1 if name.endswith('_hip_joint') else 1 for name in names),
            tuple(names.index(name[0]+name[1].translate(opposites)+name[2:]) for name in names))


class LateralReflection:
    def __init__(self,joint_names,action_names,device,*,negate_phase: bool = False):
        signs, ids = joint_reflection(joint_names,action_names)
        prefix_signs = FRAME_PREFIX_SIGNS_PHASE_NEGATE if negate_phase else FRAME_PREFIX_SIGNS
        self.negate_phase = bool(negate_phase)
        self.joint_order=torch.tensor(ids,device=device,dtype=torch.long)
        self.joint_sign=torch.tensor(signs,device=device,dtype=torch.float32)
        self.obs_order=torch.tensor((*range(11),*(start+i for start in (11,23,35) for i in ids)),device=device,dtype=torch.long)
        self.obs_sign=torch.tensor((*prefix_signs,*signs,*signs,*signs),device=device,dtype=torch.float32)

    def history(self,value):
        return value.index_select(-1,self.obs_order)*self.obs_sign

    def action(self,value):
        return value.index_select(-1,self.joint_order)*self.joint_sign


def go2_reflection_from_env(env, history_length, device, *, negate_phase: bool = False):
    """Bind the transform to the realized environment, not assumed joint indices."""
    manager=env.observation_manager
    dims=manager.group_obs_term_dim['actor']
    if (tuple(manager.active_terms['actor'])!=ACTOR_TERMS
        or list(map(tuple,dims))!=[(history_length,d) for d in (3,3,3,2,12,12,12)]):
        raise ValueError('HIM mirror loss requires the verified blind actor term order and shape')
    # Fixed coordinate transforms may not be applied to independently scaled/clipped terms.
    for name in ACTOR_TERMS:
        term=manager.get_term_cfg('actor',name)
        if term.scale is not None or term.clip is not None:
            raise ValueError(f'Mirror coordinate contract does not cover actor term scaling/clipping: {name}')
    robot=env.scene['robot']
    action=env.action_manager.get_term('joint_pos')
    reflection=LateralReflection(robot.joint_names,action.target_names,device,negate_phase=negate_phase)
    if (not action.cfg.use_default_offset or action.cfg.clip is not None or action.cfg.scale!=.25
        or not torch.equal(reflection.action(robot.data.default_joint_pos),robot.data.default_joint_pos)):
        raise ValueError('Nominal joint-position action interface does not commute with reflection')
    return reflection

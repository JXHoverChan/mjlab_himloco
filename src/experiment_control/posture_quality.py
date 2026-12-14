"""Flat-ground behavioral screening, independent of tracking scores and policy inputs.

The numerical limits are explicit engineering acceptance targets for slow nominal
motion, not physical laws, gait templates, training rewards or terrain gates.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np

LEGS=("FL","FR","RL","RR")


@dataclass(frozen=True)
class FlatPostureCriteria:
    max_swing_s: float=1.0
    min_contact_fraction: float=.10
    min_load_share: float=.05
    max_clearance_m: float=.15
    max_roll_pitch_p99_deg: float=15.
    standing_min_contact_fraction: float=.95
    max_command_xy_m_s: float=.5
    max_command_yaw_rad_s: float=.5

    def __post_init__(self):
        for key,value in asdict(self).items():
            if not math.isfinite(value) or value<=0:
                raise ValueError(f"Invalid positive posture criterion: {key}")
        for key in ("min_contact_fraction","min_load_share","standing_min_contact_fraction"):
            if getattr(self,key)>1:raise ValueError(f"Invalid fraction: {key}")
        if self.min_load_share>.25:raise ValueError("Four leg load shares cannot each exceed .25")


def _clock(time,step,name):
    if time.ndim!=1 or len(time)<2 or not np.isfinite(time).all():
        raise ValueError(f"Invalid finite {name} clock")
    if not np.allclose(np.diff(time),step,atol=1e-8,rtol=0):
        raise ValueError(f"Nonuniform or missing samples in {name} clock")


def _longest(mask,dt):
    edges=np.diff(np.r_[False,mask,False].astype(np.int8))
    lengths=np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)
    return float(lengths.max(initial=0)*dt)


def assess_flat_posture(arrays,*,physics_dt,standing,criteria=None,window_s=None):
    """Measure every original sample in the declared window.

    Default windows retain the archived [start, stop) convention. Explicit
    windows use (start, stop] because the collector timestamps post-step states
    and stores the command that was applied during that step.

    `arrays` follows the archived posture collector: named legs FL/FR/RL/RR,
    positive normal contact force per physics substep, and unfiltered geometry
    clearance/roll/pitch per control step. Failure is never dropped or smoothed.
    """
    criteria=criteria or FlatPostureCriteria()
    if not math.isfinite(physics_dt) or physics_dt<=0:raise ValueError("Invalid physics dt")
    required=("time","command","substep_time","substep_normal_force","clearance","rpy")
    data={key:np.asarray(arrays[key],dtype=float) for key in required}
    if any(not a.size or not np.isfinite(a).all() for a in data.values()):
        raise ValueError("Posture evidence must be nonempty and finite")
    t,sub=data["time"],data["substep_time"]
    dt=float(t[1]-t[0]) if len(t)>1 else 0.
    _clock(t,dt,"control");_clock(sub,physics_dt,"physics")
    if dt<=0 or not math.isclose(dt/physics_dt,round(dt/physics_dt),abs_tol=1e-8):
        raise ValueError("Control/physics clock ratio differs")
    if (data["command"].shape!=(len(t),3) or data["clearance"].shape!=(len(t),4)
        or data["rpy"].shape!=(len(t),3) or data["substep_normal_force"].shape!=(len(sub),4)):
        raise ValueError("Posture evidence dimensions differ")
    if (data["substep_normal_force"]<0).any():raise ValueError("Normal forces must be nonnegative")
    if window_s is None:
        start,stop=(4.,20.) if standing else (4.,14.)
        controls=(t>=start-1e-9)&(t<stop-1e-9)
        steps=(sub>=start-1e-9)&(sub<stop-1e-9)
    else:
        if len(window_s)!=2:
            raise ValueError("A posture window requires two endpoints")
        start,stop=map(float,window_s)
        if not math.isfinite(start) or not math.isfinite(stop) or not 0<=start<stop:
            raise ValueError("Invalid posture window")
        controls=(t>start+1e-9)&(t<=stop+1e-9)
        steps=(sub>start+1e-9)&(sub<=stop+1e-9)
    if (controls.sum()!=round((stop-start)/dt) or steps.sum()!=round((stop-start)/physics_dt)):
        raise ValueError("Incomplete stable-window clocks")
    commands=data["command"][controls]
    if standing:
        if np.any(commands!=0):raise ValueError("Exact-zero command required for standing assessment")
    elif (np.any(np.all(commands==0,axis=1)) or
          np.any(np.linalg.norm(commands[:,:2],axis=1)>criteria.max_command_xy_m_s+1e-7) or
          np.any(np.abs(commands[:,2])>criteria.max_command_yaw_rad_s+1e-7)):
        raise ValueError("Assessment requires declared slow nonzero flat-ground commands")
    forces=data["substep_normal_force"][steps]
    mean=forces.mean(axis=0);total=float(mean.sum())
    contact=forces>0
    clear=data["clearance"][controls]
    roll_pitch=np.rad2deg(np.quantile(np.abs(data["rpy"][controls,:2]),.99,axis=0))
    legs={};issues=[]
    def check(name,value,bound,relation,leg=None):
        if (value<bound if relation==">=" else value>bound):
            issues.append({"metric":name,"value":value,"required":relation,"bound":bound,"leg":leg})
    for i,leg in enumerate(LEGS):
        row={"contact_fraction":float(contact[:,i].mean()),
             "load_share":float(mean[i]/total) if total>0 else 0.,
             "longest_no_contact_s":_longest(~contact[:,i],physics_dt),
             "clearance_max_m":float(clear[:,i].max())}
        legs[leg]=row
        check("contact_fraction",row["contact_fraction"],criteria.standing_min_contact_fraction if standing else criteria.min_contact_fraction,">=",leg)
        check("load_share",row["load_share"],criteria.min_load_share,">=",leg)
        check("longest_no_contact_s",row["longest_no_contact_s"],criteria.max_swing_s,"<=",leg)
        check("clearance_max_m",row["clearance_max_m"],criteria.max_clearance_m,"<=",leg)
    for axis,value in zip(("roll","pitch"),roll_pitch):
        check(axis+"_abs_p99_deg",float(value),criteria.max_roll_pitch_p99_deg,"<=")
    return {"accepted":not issues,"window_s":[start,stop],"control_samples":int(controls.sum()),
            "physics_samples":int(steps.sum()),"legs":legs,"roll_pitch_abs_p99_deg":roll_pitch.tolist(),
            "criteria":asdict(criteria),"issues":issues}


def assess_flat_posture_with_onset(arrays,*,physics_dt,standing,criteria=None):
    """Require both the full commanded interval and the archived settled check.

    The nominal protocol holds zero for 2 s, applies motion for 12 s, then
    stops. Removing the first two commanded seconds can hide a long unloaded
    leg, so they are included without changing any numerical criterion.
    """
    settled=assess_flat_posture(arrays,physics_dt=physics_dt,standing=standing,criteria=criteria)
    result=assess_flat_posture(arrays,physics_dt=physics_dt,standing=standing,criteria=criteria,
        window_s=(2.,20.) if standing else (2.,14.))
    result['settled_window_assessment']=settled
    result['issues']=[dict(issue,window='command_including_onset') for issue in result['issues']]+[
        dict(issue,window='settled') for issue in settled['issues']]
    result['accepted']=not result['issues']
    result['sample_window_convention']='post-step (start, stop]; archived settled check retained separately'
    return result

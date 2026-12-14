"""Reassess archived nominal flat-ground traces; exit 1 for rejected behavior.

This does not simulate, change policies, initialize CUDA or interpret a
collector's file/finite status as policy acceptance.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
from src.experiment_control.posture_quality import FlatPostureCriteria, assess_flat_posture

CASES=("stand","forward","backward","left","right","yaw_left","yaw_right")


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def assess_archive(audit,output):
    audit=audit.resolve(strict=True)
    if output.exists():raise FileExistsError(output)
    summary=json.loads((audit/"summary.json").read_text())
    source=audit/"run_posture_audit.py"
    candidates={};manifests={}
    for run in summary["runs"]:
        if run["action_delay_ms"]!=0 or run["case"] not in CASES:continue
        version=run["version"]; directory=(audit/run["directory"]).resolve(strict=True)
        if not directory.is_relative_to(audit):raise ValueError("Trace directory escapes archive")
        if directory not in manifests:
            manifest=json.loads((directory/"manifest.json").read_text())
            hashes=json.loads((directory/"SHA256.json").read_text())
            if (manifest["status"]!="passed" or manifest["gpu_used"] is not False
                or manifest["backend"]!="native MuJoCo CPU" or manifest["script_sha256"]!=sha(source)):
                raise ValueError("Unsupported or changed measurement collector")
            manifests[directory]=(manifest,hashes)
        manifest,hashes=manifests[directory]
        if manifest["checkpoint_sha256"]!=summary["weights"][version]["sha256"]:
            raise ValueError("Checkpoint identity differs")
        original=[r for r in manifest["runs"] if r["case"]==run["case"] and r["seed"]==run["seed"]]
        if len(original)!=1 or original[0]["action_delay_steps"]!=0:
            raise ValueError("Ambiguous nominal trace")
        trace=directory/f"{run['case']}_seed{run['seed']}.npz"
        if hashes.get(trace.name)!=sha(trace):raise ValueError("Original trace changed")
        with np.load(trace,allow_pickle=False) as arrays:
            assessment=assess_flat_posture(arrays,physics_dt=manifest["physics_dt"],standing=run["case"]=="stand")
        record={"case":run["case"],"orientation_seed":run["seed"],"initial_yaw_rad":run["initial_yaw_rad"],
                "trace":str(trace),"trace_sha256":hashes[trace.name],**assessment}
        candidates.setdefault(version,{"checkpoint_sha256":manifest["checkpoint_sha256"],"runs":[]})["runs"].append(record)
    for version,record in candidates.items():
        pairs=[(r["case"],r["orientation_seed"]) for r in record["runs"]]
        if len(pairs)!=28 or set(pairs)!={(c,s) for c in CASES for s in (0,1,2,3)}:
            raise ValueError("Require all seven slow cases and all four original orientations")
        record["accepted"]=all(r["accepted"] for r in record["runs"])
        record["accepted_runs"]=sum(r["accepted"] for r in record["runs"])
    if set(candidates)!=set(summary["weights"]):raise ValueError("Missing archived candidate")
    result={"schema":"flat-posture-quality-v1","observed_at_utc":datetime.now(timezone.utc).isoformat(),
            "accepted":all(c["accepted"] for c in candidates.values()),"candidates":candidates,
            "criteria":asdict(FlatPostureCriteria()),"scope":"Nominal flat slow-motion/standing engineering screen only; no raw trial removed. Independent of frozen tracking scores. Native CPU pass alone cannot establish original Warp or real-robot acceptance.",
            "summary_sha256":sha(audit/"summary.json"),"collector_sha256":sha(source),"code_sha256":sha(Path(__file__)),
            "gpu_work_started":False,"simulation_started":False}
    output.mkdir(parents=True)
    (output/"posture_quality.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"accepted":result["accepted"],"candidates":{v:{k:c[k] for k in ("accepted","accepted_runs","checkpoint_sha256")} for v,c in candidates.items()}},ensure_ascii=False))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    result=assess_archive(args.audit_dir,args.output_dir)
    raise SystemExit(0 if result["accepted"] else 1)


if __name__=="__main__":main()

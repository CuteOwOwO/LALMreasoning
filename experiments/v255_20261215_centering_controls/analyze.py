"""Full factorial robustness and controls without new inference."""
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
src=next(ROOT.parent.glob("v254_*"))/"analyze.py"
spec=importlib.util.spec_from_file_location("centering",src)
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def bootstrap(left,right):
    diff=np.asarray(left)-np.asarray(right)
    pick=np.random.default_rng(base.SEED).integers(len(diff),size=(5000,len(diff)))
    return [float(diff.mean()),np.quantile(diff[pick].mean(1),[.025,.975]).tolist()]


def experiment(data, shuffle_count=500):
    speakers,rules,z,native,truth=data
    anchor,deranged=base.split_rules(rules)
    assert len(rules)==24
    cut=6 if len(speakers)==16 else 4
    dev=np.arange(cut*2)
    held=np.arange(cut*2,len(z))
    evaluation=deranged&~anchor
    identity=rules.index("ABCD")
    config={}
    for k in (2,3,4,cut):
        if k<=cut:
            ix=dev[:k*2]
            view=base.center(z,ix,held,anchor)
            config[str(k)]=base.results(view,truth,evaluation)
    full=base.center(z,dev,held,anchor)
    row_average=z[held][:,:,anchor].mean(2,keepdims=True)
    z_norm=row_average-row_average.mean(-1,keepdims=True)
    row_len=(z_norm*z_norm).sum(-1,keepdims=True).clip(1e-6)
    centered=z[held]-z[held].mean(-1,keepdims=True)
    scale=(centered*z_norm).sum(-1,keepdims=True)/row_len
    rule=z[dev].mean((0,1),keepdims=True)
    synthetic=scale*z_norm+rule
    sim=synthetic-synthetic[:,:,anchor].mean(2,keepdims=True)-(rule-rule[:,:,anchor].mean(2,keepdims=True))
    random=np.random.default_rng(base.SEED)
    shuffled=[]
    shuffled_clips=[]
    for _ in range(shuffle_count):
        arr=np.stack([block[:,random.permutation(len(rules))] for block in full])
        shuffled.append(base.results(arr,truth,evaluation)["correct"])
        dummy=np.zeros_like(z)
        for block in range(len(z)):
            for r in range(len(rules)):
                dummy[block,:,r]=z[block,random.permutation(4),r]
        shuffled_clips.append(base.results(base.center(dummy,dev,held,anchor),truth,evaluation)["correct"])
    raw=base.results(z[held],truth,evaluation)
    corrected=base.results(full,truth,evaluation)
    # Approximate unseen rule offsets from additive label-by-position features.
    design=np.eye(4)[truth.T].reshape(len(rules),16)
    design=np.c_[np.ones(len(rules)),design]
    fitted=design@np.linalg.pinv(design[anchor])@rule.reshape(len(rules),4)[anchor]
    approx=z[held]-row_average-(fitted-fitted[anchor].mean(0))
    external_index=z[held,:,[identity],:].argmax(-1).reshape(len(held),4)
    external=truth[external_index]
    oracle_correct=external==truth
    return dict(speakers=speakers,raw=raw,native=base.results(z[held],truth,evaluation,native[held]),
        corrected=corrected, paired_gain=bootstrap(corrected["speaker_rates"],raw["speaker_rates"]),
        two_anchor=base.results(base.center(z,dev,held,np.isin(np.arange(len(rules)),np.flatnonzero(anchor)[:2])),truth,evaluation),
        correct_identity=base.results(full,truth,np.arange(len(rules))==identity),
        all_remaining=base.results(full,truth,~anchor), together=base.results(base.center(z,dev,held,np.ones(len(rules),bool)),truth,evaluation),
        audio_only=base.results(z[held]-row_average,truth,evaluation),
        unseen_no_rule_mean=base.results(z[held]-row_average,truth,evaluation),
        unseen_compositional_offset=base.results(approx,truth,evaluation),
        rank_one_confidence=base.results(sim,truth,evaluation),
        external_mapping=base.results(z[held],truth,evaluation,oracle_correct),
        calibration_speakers=config,
        shuffled_rules=np.quantile(shuffled,[.025,.5,.975]).tolist() if shuffled else [],
        shuffled_audio=np.quantile(shuffled_clips,[.025,.5,.975]).tolist() if shuffled_clips else [])


if __name__=="__main__":
    paths=sorted(ROOT.parent.glob("v248_*/*-final/scores.jsonl"))
    print(json.dumps({f"{p.parent.name}/{c}":experiment(base.read(p,c))
                      for p in paths for c in ("audio","text")},indent=2))

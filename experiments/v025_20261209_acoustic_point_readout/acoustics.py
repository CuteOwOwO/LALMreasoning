import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import welch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

HERE=Path(__file__).resolve().parent
V24=next(HERE.parent.glob("v024_*"))
sys.path.insert(0,str(V24))
from decode import Decoder,V6,rows,sha


def describe(point):
    domain=Decoder().read(point)
    with np.load(HERE/"head.npz",allow_pickle=False) as h:
        pred=h["coef"]@((np.asarray(point,dtype=float)-h["center"])/h["scale"])+h["bias"]
        half=h["half_width"]
    return dict(animal=domain["animal"],source=domain["source"],
                acoustic_estimates=[dict(attribute=k,estimate=float(2**v),interval=(2**np.array([v-d,v+d])).tolist())
                      for k,v,d in zip(("duration_seconds","spectral_median_hz"),pred,half)],
                scope="Acoustic estimates calibrated only for natural animal recordings.")


def targets(path):
    wave,_=librosa.load(path,sr=16000,mono=True)
    freq,power=welch(wave.astype(float),fs=16000,nperseg=min(512,len(wave)))
    if power.sum()<=0:return None
    median=freq[np.searchsorted(power.cumsum(),power.sum()/2)]
    return [len(wave)/16000,median] if median>0 else None


def train():
    assert not (HERE/"head.npz").exists()
    feats={f["sample_id"]:f for f in rows(V6/"features_index.jsonl")}
    samples=[]
    for r in rows(V6/"manifest.jsonl"):
        if r["modality"]=="sound" and r["split"] in ("train","validation"):
            f=feats[r["sample_id"]]
            samples.append((r["sample_id"],r["concept"],r["split"],r["audio_path"],r["source_sha256"],f["feature_path"],f["feature_sha256"]))
    sig=json.loads((V24/"runtime.json").read_text())["point_sha"]
    for r in json.loads((V24/"manifest.json").read_text()):
        if r["kind"]=="new":
            file=V24/"points"/(r["id"]+".npy")
            samples.append((r["id"],r["gold"],"new",r["path"],r["file_sha"],file,sig[file.name]))
    X,Y,keys,labels,split,skipped=[],[],[],[],[],[]
    for key,c,s,path,h,feature,fh in samples:
        assert sha(path)==h and sha(feature)==fh
        y=targets(path)
        if y is None:
            skipped.append(key)
            continue
        val=np.load(feature)
        X.append(val if s=="new" else val[31,0])
        Y.append(y); keys.append(key); labels.append(c); split.append(s)
    X=np.array(X,dtype=float)
    Y=np.log2(Y)
    labels,split=np.array(labels),np.array(split)
    tr,va,te=[split==k for k in ("train","validation","new")]
    center=X[tr].mean(0)
    scale=np.sqrt(np.mean(np.sum((X[tr]-center)**2,axis=1)))
    model=Ridge(alpha=.1,solver="cholesky").fit((X[tr]-center)/scale,Y[tr])
    pred=model.predict((X-center)/scale)
    width=np.sort(abs(pred[va]-Y[va]),axis=0)[int(np.ceil(.8*(va.sum()+1)))-1]
    np.savez(HERE/"head.npz",coef=model.coef_,bias=model.intercept_,center=center,scale=scale,half_width=width)
    naive=np.stack([np.median(Y[tr & (labels==c)],axis=0) for c in labels[te]])
    metrics={}
    for i,k in enumerate(("duration_seconds","spectral_median_hz")):
        y=Y[te,i]; p=pred[te,i]; b=naive[:,i]
        metrics[k]=dict(mean_abs_log2=np.abs(y-p).mean(),baseline_mean_abs_log2=np.abs(y-b).mean(),
                        median_abs_error=np.median(abs(2**y-2**p)),baseline_median_abs_error=np.median(abs(2**y-2**b)),
                        spearman=spearmanr(y,p).statistic,coverage=np.mean(abs(y-p)<=width[i]))
    out=dict(metrics=metrics,counts=[int(a.sum()) for a in [tr,va,te]],skipped=skipped,numpy=np.__version__,
             librosa=librosa.__version__,hashes={str(f):sha(f) for f in [HERE/"acoustics.py",HERE/"protocol.md",HERE/"head.npz",V24/"manifest.json",V6/"features_index.jsonl"]})
    (HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    (HERE/"outcomes.jsonl").write_text("".join(json.dumps(dict(id=k,split=s,gold=(2**y).tolist(),predicted=(2**p).tolist()))+"\n"
                                             for k,s,y,p in zip(keys,split,Y,pred)))
    print(out)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit",action="store_true")
    group.add_argument("--point",type=Path)
    args=ap.parse_args()
    if args.fit:train()
    else: print(json.dumps(describe(np.load(args.point,allow_pickle=False)),indent=2))

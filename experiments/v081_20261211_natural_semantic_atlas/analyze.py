"""Predeclared source/fold split, recognition-only matching, and held-rule prediction."""
import argparse
from collections import Counter,defaultdict
import json
import itertools
import time
import numpy as np
from common import *
from portable import load_vectors

def prob(z):
    z=np.asarray(z,dtype=float);v=np.exp(z-z.max());return v/v.sum()

def recognition(d):
    qs=bank(d['category']);sig=[];full=[];allprob=[];odds=[];ok=True
    for q in qs[:2]:
        z=d['answers'][q['id']];p=prob(z['logits']);g=q['gold']
        ok=ok and int(np.argmax(p))==g and p[g]>=.75
        order=[q['order'].index(c) for c in candidates(d['category'])]
        sig.append(p[order]);full.append(z['full'][g]);odds.append(np.log(max(p[g],1e-12)/max(1-p[g],1e-12)))
        allprob.append([*np.asarray(z['full'])[order],max(0,1-sum(z['full']))])
    return dict(sig=np.array(sig),full=np.array(full),allprob=np.array(allprob),odds=np.array(odds),
         recognized=bool(ok),free_ok=d['named']==[d['category']])

def distance(a,b):
    return float(abs(a['sig']-b['sig']).sum(1).max()/2)

def match(a,b):
    return (a['recognized'] and b['recognized'] and a['free_ok'] and b['free_ok']
            and distance(a,b)<=.05 and max(abs(a['full']-b['full']))<=.05 and max(abs(a['odds']-b['odds']))<=1)

def utility(d,es):
    margins=[];correct=[];pp=[];unconditional=[]
    for e in es:
        for inv in (0,1):
            z=np.asarray(d['answers'][f'u{e}_{inv}']['logits']);g=inv
            v=float(z[g]-z[1-g]);margins.append(v);correct.append(float(v>0)+.5*float(v==0));pp.append(prob(z))
            full=d['answers'][f'u{e}_{inv}']['full'];unconditional.append([*full,max(0,1-sum(full))])
    return dict(margins=np.array(margins),correct=np.array(correct),pp=np.array(pp),
                unconditional=np.array(unconditional),
                accuracy=float(np.mean(correct)) if correct else None)

def clustered(values,sources,n=2000):
    if not len(values):return None
    groups=defaultdict(list)
    for x,s in zip(values,sources):groups[str(s)].append(float(x))
    sums=np.array([sum(v) for v in groups.values()]);counts=np.array([len(v) for v in groups.values()])
    rng=np.random.default_rng(SEED);vals=[]
    for _ in range(n):
        ix=rng.integers(len(sums),size=len(sums));vals.append(sums[ix].sum()/counts[ix].sum())
    return dict(mean=float(np.mean(values)),ci95=np.quantile(vals,[.025,.975]).tolist(),sources=len(groups),n=len(values))

def gates():
    out={};scores={}
    for c in KEYS:
        ds=[json.loads((HERE/'controls'/f'named_{c}_{i}.json').read_text()) for i in range(4)]
        v=[float(np.mean([utility(d,[e])['accuracy'] for d in ds])) for e in range(4)]
        scores[c]=v;out[c]=[e for e,a in enumerate(v) if a>=.9]
    global_rates=np.array(list(scores.values())).mean(0)
    global_gate=[e for e,a in enumerate(global_rates) if a>=.9]
    out={c:[e for e in es if e in global_gate] for c,es in out.items()}
    return out,dict(per_concept=scores,global_rates=global_rates.tolist(),global_gate=global_gate)

def paired_report(pairs,data,recs,accepted):
    records=[];diff=[];mdiff=[];sources=[];examples=[]
    for ia,ib in pairs:
        a,b=data[ia],data[ib];c=a['category'];es=[e for e in accepted[c] if e>=2]
        if len(accepted[c])<2 or not es:continue
        u,v=utility(a,es),utility(b,es)
        adiff=v['correct']-u['correct'];md=v['margins']-u['margins']
        diff.append(float(adiff.mean()));mdiff.append(float(md.mean()))
        # Cross-record analyses have two clusters: retain both, report connected
        # component bootstrap below, rather than pretending pairs are independent.
        sources.append((a['source'],b['source']))
        tv=distance(recs[ia],recs[ib]);rtv=abs(u['pp']-v['pp']).sum(1)/2
        raw_rec_tv=float(abs(recs[ia]['allprob']-recs[ib]['allprob']).sum(1).max()/2)
        raw_answer_tv=abs(u['unconditional']-v['unconditional']).sum(1)/2
        flip=(u['margins']*v['margins']<0)
        robust=flip & (abs(u['margins'])>.25) & (abs(v['margins'])>.25)
        row=dict(a=ia,b=ib,category=c,programs=es,recognition_tv=tv,
            accuracy_a=u['accuracy'],accuracy_b=v['accuracy'],margin_delta=float(md.mean()),
            flips=int(flip.sum()),robust_flips=int(robust.sum()),comparisons=len(flip),
            max_answer_tv=float(rtv.max()),answer_tv_gt_signature=int((rtv>tv+.05).sum()))
        row.update(recognition_tv_with_other=raw_rec_tv,
                   max_answer_tv_with_other=float(raw_answer_tv.max()),
                   max_operational_bottleneck_defect_lower_bound=float(max(0,raw_answer_tv.max()-raw_rec_tv)))
        records.append(row)
        if robust.any():
            for j in np.flatnonzero(robust):
                e=es[j//2];inv=int(j%2)
                examples.append(dict(**row,program=e,inverse=inv,prompt=bank(c)[2+2*e+inv]['prompt'],
                    a_free=a['free'],b_free=b['free'],a_margin=float(u['margins'][j]),b_margin=float(v['margins'][j]),
                    a_prob=recs[ia]['sig'][:,0].tolist(),b_prob=recs[ib]['sig'][:,0].tolist()))
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    for a,b in sources:parent[find(a)]=find(b)
    clusters=[find(a) for a,b in sources]
    actual_sources=len(set(x for ss in sources for x in ss))
    concepts=len({r['category'] for r in records})
    return dict(n=len(records),sources=actual_sources,concepts=concepts,
        sufficient=actual_sources>=30 and concepts>=5,
        accuracy_delta=clustered(diff,clusters),margin_delta=clustered(mdiff,clusters),
        comparisons=sum(r['comparisons'] for r in records),flips=sum(r['flips'] for r in records),
        robust_flips=sum(r['robust_flips'] for r in records),records=records,examples=examples)

def base_features(d,rec):
    z=np.array([d['answers'][f'r{i}']['logits'] for i in (0,1)])
    entropy=-(rec['sig']*np.log(np.maximum(rec['sig'],1e-12))).sum(1)
    return np.r_[rec['sig'].ravel(),rec['full'],np.minimum(rec['odds'],25),entropy,
        z.std(1),np.log1p(d['tokens']),float(rec['free_ok']),
        [float(d['mode']==m) for m in MODES],[float(d['category']==c) for c in KEYS]]

def fit_ridge(x,y,alpha):
    return np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@(y-y.mean())),float(y.mean())

def standardize(x,train):
    mu=x[train].mean(0);sd=x[train].std(0);sd[sd<1e-6]=1
    return np.clip((x-mu)/sd,-20,20)

def pca_features(x,train,dim=48):
    # Randomized PCA: data mean and all fitted directions use training only.
    mu=x[train].mean(0);xt=x[train]-mu
    rng=np.random.default_rng(SEED);omega=rng.normal(size=(x.shape[1],min(dim+16,x.shape[1])))
    q,_=np.linalg.qr(xt@omega,mode='reduced')
    _,s,vt=np.linalg.svd(q.T@xt,full_matrices=False)
    basis=vt[:dim].T
    return (x-mu)@basis,dict(rank=len(s),singular_values=s.tolist(),
        effective_rank=float((s@s)**2/np.sum(s**4)) if s@s else 0,
        top2=(x-mu)@basis[:,:2])

def prediction(data,recs,accepted,meta,within_sound_pairs,portable=False):
    ids=[k for k in sorted(data) if len(accepted[data[k]['category']])>=2
        and any(e<2 for e in accepted[data[k]['category']]) and any(e>=2 for e in accepted[data[k]['category']])]
    if not ids:return dict(status='no eligible controls')
    ds=[data[k] for k in ids]; n=len(ids)
    extra=json.loads((HERE/'acoustic_style_features.json').read_text())
    x=np.array([np.r_[base_features(d,recs[k]),extra[k]] for k,d in zip(ids,ds)])
    dev=np.array([utility(d,[e for e in accepted[d['category']] if e<2])['accuracy'] for d in ds])
    target=np.array([utility(d,[e for e in accepted[d['category']] if e>=2])['accuracy'] for d in ds])
    held=np.array([meta[d['id']]['held_concept'] for d in ds]);fold=np.array([d['fold'] for d in ds])
    train=np.flatnonzero((fold<=3)&~held);val=np.flatnonzero((fold==4)&~held)
    if len(train)<50 or len(val)<20:return dict(status='insufficient train/val')
    base=standardize(x,train)
    features={'constant':np.zeros((n,1)),
              'mode':standardize(np.array([[d['mode']==m for m in MODES] for d in ds],float),train),
              'recognition_length_mode_concept':base}
    vectors=defaultdict(list);archives={}
    for d in ds:
        f=load_vectors(d,archives,prefer_portable=portable)
        for kind in ('entrance','spread','middle','final'):vectors[kind].append(f[kind])
    diagnostics={};projections={}
    for kind,rows in vectors.items():
        v=np.array(rows);proj,diag=pca_features(v,train)
        projections[kind]=diag.pop('top2')
        diagnostics[kind]=diag
        features[kind]=np.c_[base,standardize(proj,train)]
        # Descriptive signal and source subspaces, formed solely on training data.
        vt=v[train];center=vt.mean(0)
        concept_centers=np.array([v[[i for i in train if ds[i]['category']==c]].mean(0)
                                  for c in KEYS if any(ds[i]['category']==c for i in train)])-center
        source_centers=np.array([v[[i for i in train if ds[i]['mode']==m]].mean(0) for m in MODES])-center
        def span(a):
            _,ss,vv=np.linalg.svd(a,full_matrices=False)
            return vv[ss>max(ss[0]*1e-6,1e-9)].T
        qc,qm=span(concept_centers),span(source_centers)
        cos=np.linalg.svd(qc.T@qm,compute_uv=False)
        diag['concept_source_angles_degrees']=np.degrees(np.arccos(np.clip(cos,0,1))).tolist()
        diag['within_concept_rms']={m:float(np.sqrt(np.mean([
            np.mean((v[i]-center-concept_centers[[c for c in KEYS if any(ds[j]['category']==c for j in train)].index(ds[i]['category'])])**2)
            for i in train if ds[i]['mode']==m]))) for m in MODES}
        # Readability diagnostics are auxiliary observers, not native reasoning.
        zz=standardize(proj,train)
        known_test=np.flatnonzero((fold==5)&~held)
        labels=np.array([KEYS.index(d['category']) for d in ds])
        yy=np.eye(len(KEYS))[labels]
        mu_y=yy[train].mean(0)
        ww=np.linalg.solve(zz[train].T@zz[train]+10*np.eye(zz.shape[1]),zz[train].T@(yy[train]-mu_y))
        pred=(zz@ww+mu_y).argmax(1)
        diag['source_heldout_concept_accuracy']=float(np.mean(pred[known_test]==labels[known_test]))
        mode_targets=np.eye(3)[[MODES.index(d['mode']) for d in ds]]
        mu_m=mode_targets[train].mean(0)
        wm=np.linalg.solve(zz[train].T@zz[train]+10*np.eye(zz.shape[1]),zz[train].T@(mode_targets[train]-mu_m))
        diag['source_heldout_mode_accuracy']=float(np.mean((zz[known_test]@wm+mu_m).argmax(1)==mode_targets[known_test].argmax(1)))
        diag['leave_one_route_concept_accuracy']={}
        # Centering uses only folds1-3 from the corresponding mode, not test inputs.
        route_centers={m:zz[[i for i in train if ds[i]['mode']==m]].mean(0) for m in MODES}
        centered=np.array([zz[i]-route_centers[d['mode']] for i,d in enumerate(ds)])
        for mode in MODES:
            tr=[i for i in train if ds[i]['mode']!=mode]
            te=[i for i in known_test if ds[i]['mode']==mode]
            results={}
            for tag,xx in [('raw',zz),('train_mode_mean_removed',centered)]:
                ym=yy[tr].mean(0)
                wc=np.linalg.solve(xx[tr].T@xx[tr]+10*np.eye(xx.shape[1]),xx[tr].T@(yy[tr]-ym))
                results[tag]=float(np.mean((xx[te]@wc+ym).argmax(1)==labels[te]))
            diag['leave_one_route_concept_accuracy'][mode]=results
    preds={};fitting={}
    for name,xx in features.items():
        fits=[]
        for alpha in (.1,1.,10.,100.,1000.):
            coef,intercept=fit_ridge(xx[train],dev[train],alpha)
            p=xx@coef+intercept
            fits.append((float(np.mean((p[val]-dev[val])**2)),alpha,p))
        loss,alpha,p=min(fits,key=lambda z:z[0]);preds[name]=p
        fitting[name]=dict(alpha=alpha,validation_dev_mse=loss)
    primary=min(('entrance','spread','middle','final'),key=lambda k:fitting[k]['validation_dev_mse'])
    id_index={k:i for i,k in enumerate(ids)}
    within={}
    for tag,ish in [('known_concepts',False),('held_concepts',True)]:
        pairs=[(id_index[p['a']],id_index[p['b']]) for p in within_sound_pairs
               if p['a'] in id_index and p['b'] in id_index and bool(held[id_index[p['a']]])==ish]
        if not pairs:continue
        parent={}
        def find(s):
            parent.setdefault(s,s)
            if parent[s]!=s:parent[s]=find(parent[s])
            return parent[s]
        for i,j in pairs:parent[find(ds[i]['source'])]=find(ds[j]['source'])
        clusters=[find(ds[i]['source']) for i,j in pairs]
        methods={name:np.array([target[i if p[i]>=p[j] else j] for i,j in pairs]) for name,p in preds.items()}
        methods['highest_recognition']=np.array([target[max((i,j),key=lambda z:recs[ids[z]]['sig'][:,0].mean())] for i,j in pairs])
        methods['uniform']=np.array([(target[i]+target[j])/2 for i,j in pairs])
        methods['oracle']=np.array([max(target[i],target[j]) for i,j in pairs])
        within[tag]=dict(n=len(pairs),sources=len(parent),clusters=len(set(clusters)),
            accuracy={k:clustered(v,clusters) for k,v in methods.items()},
            primary_gains={b:clustered(methods[primary]-methods[b],clusters) for b in
                    ('recognition_length_mode_concept','highest_recognition','uniform')})
    for tag,test in [('source_heldout',np.flatnonzero((fold==5)&~held)),('concept_and_source_heldout',np.flatnonzero((fold==5)&held))]:
        if not len(test):continue
        split={};fitting[tag]=split
        for name,p in preds.items():
            split[name]=dict(mse=clustered((p[test]-target[test])**2,[ds[i]['source'] for i in test]),
                pair_rank=None)
            concord=[];ss=[]
            for c in KEYS:
                ix=[i for i in test if ds[i]['category']==c and recs[ids[i]]['recognized'] and recs[ids[i]]['free_ok']]
                for i,j in itertools.combinations(ix,2):
                    if ds[i]['source']==ds[j]['source'] or target[i]==target[j]:continue
                    concord.append(float((p[i]-p[j])*(target[i]-target[j])>0)+.5*float(p[i]==p[j]))
                    ss.append(ds[i]['source'])
            split[name]['pair_rank']=dict(mean=float(np.mean(concord)) if concord else None,n=len(concord),
                                         note='descriptive dependent pairs; no pair-independent CI')
        groups=defaultdict(list)
        for i in test:groups[ds[i]['id']].append(i)
        groups={k:v for k,v in groups.items() if len(v)==3}
        rows=list(groups.values());sources=[ds[v[0]]['source'] for v in rows]
        if not rows:continue
        train_mode_scores={m:float(np.mean(dev[[i for i in train if ds[i]['mode']==m]])) for m in MODES}
        fixed=max(MODES,key=train_mode_scores.get)
        choices={name:np.array([target[max(v,key=lambda i:p[i])] for v in rows]) for name,p in preds.items()}
        choices['fixed_best_mode']=np.array([target[next(i for i in v if ds[i]['mode']==fixed)] for v in rows])
        choices['highest_recognition']=np.array([target[max(v,key=lambda i:recs[ids[i]]['sig'][:,0].mean())] for v in rows])
        choices['uniform']=np.array([target[v].mean() for v in rows])
        choices['oracle']=np.array([max(target[v]) for v in rows])
        split['selection']={name:clustered(v,sources) for name,v in choices.items()}
        split['selected_fixed_mode']=fixed
        split['gains']={}
        for name in ('entrance','spread','middle','final'):
            sub={b:clustered(choices[name]-choices[b],sources) for b in
                 ('fixed_best_mode','highest_recognition','recognition_length_mode_concept')}
            split['gains'][name]=dict(comparisons=sub,passes_predeclared=all(v['mean']>=.05 and v['ci95'][0]>0 for v in sub.values()))
    # Export real coordinates and labels for reproducible plots, without fitting on test.
    np.savez_compressed(HERE/'atlas_projection.npz',ids=np.array(ids),
       **{k:np.array(v) for k,v in projections.items()},
       mode=np.array([d['mode'] for d in ds]),category=np.array([d['category'] for d in ds]),fold=fold,held=held)
    write(HERE/'point_predictions.json',{k:dict(dev=float(dev[i]),held=float(target[i]),
        predictions={name:float(p[i]) for name,p in preds.items()}) for i,k in enumerate(ids)})
    return dict(status='complete',train=len(train),validation=len(val),models=fitting,geometry=diagnostics,
                primary_feature_selected_by_validation=primary,
                matched_within_sound_selection=within,
                note='Fit dev-rule utility on folds1-3; validate using dev rules; score disjoint rules on fold5.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true')
    ap.add_argument('--portable',action='store_true',help='Read only portable feature archives, even if local vectors exist')
    args=ap.parse_args()
    rows=json.loads((HERE/'manifest.json').read_text());meta={r['id']:r for r in rows}
    data={p.stem:json.loads(p.read_text()) for p in HERE.glob('shard*/*.json') if p.stem not in ('runtime','progress','complete','pilot_complete')}
    if not args.partial:
        assert len(data)==3000,len(data)
        assert (HERE/'controls'/'complete.json').exists()
        for s in range(3):assert (HERE/f'shard{s}'/'complete.json').exists()
    accepted,control_report=gates()
    recs={k:recognition(d) for k,d in data.items()}
    report=dict(status='partial' if args.partial else 'complete',n=len(data),control_report=control_report,gate=accepted,
        data=read_prepared(),per_mode={},matched={})
    report['blank_diagnostics']={}
    for mode in ('blank','silence','tts_silence'):
        sub={}
        for c in KEYS:
            d=json.loads((HERE/'controls'/f'{mode}_{c}.json').read_text())
            sub[c]=dict(free=d['free'],named=d['named'],
                        accuracy_by_program=[utility(d,[e])['accuracy'] for e in range(4)])
        report['blank_diagnostics'][mode]=sub
    for m in MODES:
        ds=[d for d in data.values() if d['mode']==m and d['fold']==5]
        eligible=[d for d in ds if len(accepted[d['category']])>=2 and any(e>=2 for e in accepted[d['category']])]
        us=[utility(d,[e for e in accepted[d['category']] if e>=2])['accuracy'] for d in eligible]
        report['per_mode'][m]=dict(n=len(ds),free_name=sum(recs[d['id']+'_'+m]['free_ok'] for d in ds),
           recognized=sum(recs[d['id']+'_'+m]['recognized'] for d in ds),
           utility=clustered(us,[d['source'] for d in eligible]))
    for ma,mb in itertools.combinations(MODES,2):
        pairs=[]
        for r in rows:
            if r['fold']!=5:continue
            a,b=r['id']+'_'+ma,r['id']+'_'+mb
            if a in data and b in data and match(recs[a],recs[b]):pairs.append((a,b))
        report['matched'][ma+'_vs_'+mb]=paired_report(pairs,data,recs,accepted)
    for mode in ('all',*MODES):
        pairs=[]
        for c in KEYS:
            pool=[k for k,d in data.items() if d['category']==c and d['fold']==5 and (mode=='all' or d['mode']==mode)]
            edges=[(distance(recs[a],recs[b]),a,b) for a,b in itertools.combinations(sorted(pool),2)
                   if data[a]['source']!=data[b]['source'] and match(recs[a],recs[b])]
            used=set()
            for dist,a,b in sorted(edges):
                sa,sb=data[a]['source'],data[b]['source']
                if sa in used or sb in used:continue
                used.update((sa,sb));pairs.append((a,b))
        report['matched']['cross_record_'+mode]=paired_report(pairs,data,recs,accepted)
    if not args.partial:report['prediction']=prediction(data,recs,accepted,meta,report['matched']['cross_record_sound']['records'],args.portable)
    write(HERE/('partial_summary.json' if args.partial else 'summary.json'),report)
    print(json.dumps(dict(status=report['status'],n=len(data),global_gate=control_report['global_gate'],
           per_mode=report['per_mode'],matched={k:{a:v[a] for a in ('n','sources','concepts','flips','robust_flips')} for k,v in report['matched'].items()}),indent=2))

def read_prepared():return json.loads((HERE/'prepared.json').read_text())

if __name__=='__main__':main()

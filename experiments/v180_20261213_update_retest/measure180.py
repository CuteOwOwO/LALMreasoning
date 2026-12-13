import platform
import sys
import time
from build import ROOT, OLD, SEED, build, sha, json, save
import torch
import transformers
import librosa

V84=next(ROOT.parent.glob('v084_*'))
sys.path.insert(0,str(V84))
from run import Runner, ensure_gpu_idle, MODEL, REVISION, SUFFIX, waveform
from cached_worker import ExtractorCache


@torch.inference_mode()
def run():
    start=time.time()
    parent=json.loads((OLD/'runtime_smoke.json').read_bytes())
    manifest=sha(ROOT/'manifest.json')
    assert manifest=='9d5b34f090710f24ec01c9e8f3c22282decbc040e750cb769db9ba84bf22d282'
    blocks=build()
    assert blocks==json.loads((ROOT/'manifest.json').read_bytes())
    assert not (ROOT/'runtime.json').exists()
    out=ROOT/'omni'
    assert not out.exists()
    weights={p.name:sha(p) for p in MODEL.glob('*.safetensors')}
    assert weights==parent['weights'] and REVISION==parent['revision']
    assert len({c['source'] for b in blocks for c in b['clips']})==154
    for b in blocks:
        for c in b['clips']:
            assert sha(c['path'])==c['sha']
    labels=['A','B']
    tok=transformers.AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    base=tok.encode(SUFFIX)
    ids=[tok.encode(SUFFIX+x)[-1] for x in labels]
    for x,idx in zip(labels,ids):
        assert tok.encode(SUFFIX+x)==base+[idx] and tok.decode([idx])==x
    print('CPU checks passed',ids,flush=True)
    check=ensure_gpu_idle()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    m=Runner()
    cache=ExtractorCache(m.proc.feature_extractor)
    m.proc.feature_extractor=cache
    head=m.net.lm_head
    assert head.bias is None
    weight=head.weight.float()
    last=[]
    def hook(module,args):
        last.append(args[0][0,-1])
    handle=head.register_forward_pre_hook(hook)
    files=[ROOT/'measure180.py',ROOT/'build.py',ROOT/'PLAN.md',V84/'run.py',V84/'cached_worker.py',
           next(ROOT.parent.glob('v064_*/engine.py')),next(ROOT.parent.glob('v081_*/measure.py')),
           next(ROOT.parent.glob('v081_*/common.py'))]
    save('runtime.json',dict(manifest=manifest,revision=REVISION,seed=SEED,weights=weights,
         resource=check,host=platform.node(),python=platform.python_version(),torch=torch.__version__,
         transformers=transformers.__version__,librosa=librosa.__version__,attn='sdpa',
         dtype=str(head.weight.dtype),tokens=dict(zip(labels,ids)),started=start,
         scripts={str(p.relative_to(ROOT.parent)):sha(p) for p in files}))
    out.mkdir()
    for b in blocks:
        cache.entries.clear()
        rows=[]
        waves=[waveform(c['path'],c['sha']) for c in b['clips']]
        if b['mode']=='mute':
            waves=[waves[0]*0.]
            assert not waves[0].any()
        for j in b['rows']:
            assert len(waves)==len(j['waves'])
            kw=dict(audio=waves,sampling_rate=16000) if waves else {}
            inp=m.proc(text=j['prompt']+SUFFIX,return_tensors='pt',**kw).to('cuda')
            audio=int((inp.input_ids==m.net.config.audio_token_index).sum())
            assert bool(audio)==bool(waves)
            last.clear()
            logits=m.net(**inp,use_cache=False).logits[0,-1].float()
            assert len(last)==1
            precise=torch.mv(weight,last.pop().float())
            top=[int(v.argmax()) for v in (logits,precise)]
            rows.append(dict(audio=audio,top=top,decoded=[tok.decode([i]) for i in top],
                             bf=logits[ids].tolist(),fp=precise[ids].tolist()))
        save(f"omni/{b['id']:03}.json",dict(manifest=manifest,rows=rows))
        print('block',b['id'],len(rows),round(time.time()-start,1),flush=True)
    handle.remove()


if __name__=='__main__':
    run()

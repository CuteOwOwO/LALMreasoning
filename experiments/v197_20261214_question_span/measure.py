import argparse
import os
import platform
import sys
import time
from build import ROOT, OLD, SEED, build, sha, json, save, QUESTION, LAYERS
import numpy as np
import torch
import transformers
import librosa

V84 = next(ROOT.parent.glob('v084_*'))
sys.path.insert(0, str(V84))
from run import Runner, ensure_gpu_idle, MODEL, REVISION, SUFFIX, waveform
from cached_worker import ExtractorCache

class Inference:
    def __init__(self):
        self.runner = Runner()
        self.net = self.runner.net
        self.tokenizer = self.runner.proc.tokenizer
        self.tokenizer.padding_side = 'right'
        self.weight = self.net.lm_head.weight.float()
        assert self.net.lm_head.bias is None
        self.labels = [self.tokenizer.encode(SUFFIX+x)[-1] for x in 'AB']
        assert self.labels == [32,33]
        self.cache = ExtractorCache(self.runner.proc.feature_extractor)
        self.runner.proc.feature_extractor = self.cache
        self.devices = next(self.net.parameters()).device

    def prepare(self, block):
        self.cache.entries.clear()
        self.waves = [waveform(c['path'], c['sha']) for c in block['clips']]
        if block['mode']=='mute':
            self.waves = [self.waves[0]*0.]
        self.audio, self.length = None, None
        if self.waves:
            proc = self.runner.proc(text=block['rows'][0]['prompt']+SUFFIX,audio=self.waves,sampling_rate=16000,return_tensors='pt').to('cuda')
            lm = proc.feature_attention_mask
            self.length = lm.sum(dim=-1)
            self.audio = self.net.get_audio_features(proc.input_features,feature_attention_mask=lm,audio_feature_lengths=None)
            assert self.audio.shape == (125,2048)

    def encode(self, rows):
        prompts = [r['prompt']+SUFFIX for r in rows]
        if self.audio is not None:
            prompts = [p.replace('<|AUDIO|>', '<|AUDIO|>'*len(self.audio)) for p in prompts]
        tokens = self.tokenizer(prompts,padding=True,return_tensors='pt').to('cuda')
        ids, mask = tokens.input_ids,tokens.attention_mask
        emb = self.net.get_input_embeddings()(ids)
        audio_mask = ids == self.net.config.audio_token_index
        n = len(rows)
        if self.audio is not None:
            assert torch.all(audio_mask.sum(1)==len(self.audio))
            emb[audio_mask] = self.audio.repeat(n,1).to(emb.dtype)
        else:
            assert not audio_mask.any()
        pos, _ = self.net.get_rope_index(ids, attention_mask=mask, audio_seqlens=None if self.length is None else self.length.repeat(n))
        last = mask.sum(1)-1
        assert torch.all(ids[torch.arange(n,device='cuda'),last]==self.tokenizer.encode(SUFFIX)[-1])
        return ids,mask,emb,pos,last

    def score(self, emb, mask, pos, last):
        n=emb.shape[0]
        y=self.net.model(inputs_embeds=emb,position_ids=pos,attention_mask=mask,use_cache=False).last_hidden_state
        y=y[torch.arange(n,device='cuda'),last]
        bf=self.net.lm_head(y).float()
        fp=y.float()@self.weight.T
        return [dict(fp=z,top=t) for z,t in zip(fp[:,self.labels].tolist(),fp.argmax(-1).tolist())]

    def patch(self, block):
        self.prepare(block)
        ids,mask,emb,pos,last=self.encode(block['rows'])
        idx=torch.arange(len(ids),device=ids.device)
        suffix=[r['prompt'].split(QUESTION+'\n')[1] for r in block['rows']]
        tails=[self.tokenizer.encode(s+SUFFIX) for s in suffix]
        question=self.tokenizer.encode(QUESTION+'\n')
        post=last-torch.tensor([len(t) for t in tails],device=ids.device)
        assert (ids[idx,post]==question[-1]).all()
        for i,end in enumerate(post.tolist()):
            assert ids[i,end-len(question)+1:end+1].tolist()==question
            assert ids[i,end+1:int(last[i])+1].tolist()==tails[i]
        for xor in (4,8,12):
            assert torch.equal(pos[:,idx,post],pos[:,idx^xor,post[idx^xor]])
            assert torch.equal(post,post[idx^xor])
            assert all(tails[i]==tails[i^xor] for i in range(len(tails)))
        captures={}
        span=post[:,None]+torch.arange(1-len(question),1,device=ids.device)[None,:]
        for xor in (4,8,12):
            assert torch.equal(pos[:,idx[:,None],span],pos[:,(idx^xor)[:,None],span[idx^xor]])
            assert torch.equal(pos[:,idx,last],pos[:,idx^xor,last[idx^xor]])
        def capture(layer):
            def fn(module,args,res):
                captures[layer]=dict(question=res[0][idx[:,None],span].detach().clone(),answer=res[0][idx,last].detach().clone())
            return fn
        hooks=[self.net.model.layers[i-1].register_forward_hook(capture(i)) for i in LAYERS]
        try:
            clean=self.score(emb,mask,pos,last)
        finally:
            for h in hooks:h.remove()
        assert set(captures)==set(LAYERS)
        out=dict(clean=clean,layers={})
        for layer in LAYERS:
            for where in ('question','answer') if layer!=36 else ('answer',):
                orig=captures[layer][where]
                rows={}
                for name,xor in dict(self=0,first=8,second=4,both=12).items():
                    donor=orig[idx^xor]
                    def insert(module,args,res):
                        z=res[0].clone()
                        if where=='question':z[idx[:,None],span]=donor
                        else:z[idx,last]=donor
                        return (z,*res[1:])
                    hook=self.net.model.layers[layer-1].register_forward_hook(insert)
                    try:
                        rows[name]=self.score(emb,mask,pos,last)
                    finally:
                        hook.remove()
                    if layer==36:
                        assert rows[name]==[clean[i^xor] for i in range(len(clean))]
                assert rows['self']==clean,(layer,where,block['id'])
                out['layers'][f"{layer}_{where}"]=rows
        return out


@torch.inference_mode()
def main():
    start=time.monotonic()
    blocks=build()
    manifest=sha(ROOT/'manifest.json')
    assert blocks==json.loads((ROOT/'manifest.json').read_bytes())
    assert manifest=='50d375b0a0bfc5aba815eec68bcd95acdb7c30b6fd4814e0d50032497b7aa80d'
    for b in blocks:
        for c in b['clips']: assert sha(c['path'])==c['sha']
    weights={p.name:sha(p) for p in MODEL.glob('*.safetensors')}
    p=json.loads((OLD/'runtime_smoke.json').read_bytes())
    assert weights==p['weights'] and REVISION==p['revision']
    check=ensure_gpu_idle()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    m=Inference()
    out=ROOT/'omni'
    out.mkdir()
    scripts=[ROOT/name for name in ('PLAN.md','build.py','measure.py')]+[V84/'run.py',V84/'cached_worker.py',next(ROOT.parent.glob('v064_*/engine.py'))]
    save('runtime.json',dict(host=platform.node(),gpu=check,manifest=manifest,weights=weights,revision=REVISION,
        seed=SEED,torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version(),
        scripts={str(p.relative_to(ROOT.parent)):sha(p) for p in scripts},layers=LAYERS,batch=16))
    for b in blocks:
        save(f'omni/{b["id"]:03}.json',m.patch(b))
        print(b['id'],b['mode'],round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    main()

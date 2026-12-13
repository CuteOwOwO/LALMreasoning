import argparse
import os
import platform
import sys
import time
from build import ROOT, OLD, SEED, build, sha, json, save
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

    def batch(self, rows):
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
        y = self.net.model(inputs_embeds=emb,position_ids=pos,attention_mask=mask,use_cache=False).last_hidden_state
        y = y[torch.arange(n,device='cuda'),last]
        bf = self.net.lm_head(y).float()
        fp = y.float()@self.weight.T
        values = torch.stack([bf[:,self.labels],fp[:,self.labels]],dim=1).tolist()
        top = torch.stack([bf.argmax(-1),fp.argmax(-1)],dim=1).tolist()
        return [dict(bf=a,fp=b,top=t) for (a,b),t in zip(values,top)]

    def parity(self,row,val):
        features = dict(audio=self.waves,sampling_rate=16000) if self.waves else {}
        inp = self.runner.proc(text=row['prompt']+SUFFIX,return_tensors='pt',**features).to('cuda')
        out = self.net(**inp,use_cache=False,output_hidden_states=True)
        bf = out.logits[0,-1].float()
        fp = self.weight @ out.hidden_states[-1][0,-1].float()
        return dict(bf_error=float((bf[self.labels]-torch.tensor(val['bf'],device='cuda')).abs().max()),
                    fp_error=float((fp[self.labels]-torch.tensor(val['fp'],device='cuda')).abs().max()),
                    singleton_top=[int(bf.argmax()),int(fp.argmax())],batch_top=val['top'])

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('part',type=int,choices=(0,1))
    args = parser.parse_args()
    start = time.monotonic()
    path = ROOT/'manifest.json'
    blocks = build()
    assert blocks == json.loads(path.read_bytes())
    digest = sha(path)
    assert digest == '9600228816c4d733b83e365c652cb623716236ef07b3a09e81e2138d257d0490'
    blocks = [b for b in blocks if b['id']%2 == args.part]
    blocks.sort(key=lambda b:(b['mode']!='text', b['id']))
    for block in blocks:
        for clip in block['clips']:
            assert sha(clip['path']) == clip['sha']
    weights = {p.name:sha(p) for p in MODEL.glob('*.safetensors')}
    parent = json.loads((OLD/'runtime_smoke.json').read_bytes())
    assert weights==parent['weights'] and REVISION==parent['revision']
    idle = ensure_gpu_idle()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    out = ROOT/f'omni{args.part}'
    out.mkdir()
    m = Inference()
    scripts = [ROOT/name for name in ['build.py','measure.py','PLAN.md']]
    scripts += [V84/'run.py',V84/'cached_worker.py',next(ROOT.parent.glob('v064_*/engine.py'))]
    save(f'runtime{args.part}.json',dict(host=platform.node(),gpu=idle,manifest=digest,weights=weights,revision=REVISION,seed=SEED,
         torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__,librosa=librosa.__version__,
         python=platform.python_version(),scripts={str(p.relative_to(ROOT.parent)):sha(p) for p in scripts},batch=16,
         scoring='first token full vocab, bf16 and fp32 head, sdpa',labels=m.labels))
    seen = set()
    for block in blocks:
        m.prepare(block)
        scores = []
        rows = block['rows']
        for i in range(0,len(rows),16):
            scores.extend(m.batch(rows[i:i+16]))
        checks = []
        if block['mode'] not in seen:
            checks = [m.parity(rows[i],scores[i]) for i in [0,2,33,68,91]]
            assert max(x['fp_error'] for x in checks)<.4, checks
        seen.add(block['mode'])
        save(f'{out.name}/{block["id"]:03}.json',dict(id=block['id'],manifest=digest,rows=scores,parity=checks))
        print(block['id'],block['mode'],len(scores),round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    main()

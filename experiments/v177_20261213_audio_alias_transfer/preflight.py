"""CPU-only input and environment checks. Never creates a model."""
from collections import Counter
import json
import platform
import torch
import transformers
import librosa
from score import HERE, MODEL, REVISION, REV, sha, waveform, SUFFIX, EXPECTED
from pilot import audit, generate

assert not torch.cuda.is_initialized()
reference=json.loads(next(HERE.parent.glob('v176_*/runtime_omni.json')).read_bytes())
assert REVISION==REV==reference['revision']
files={p.name:sha(p) for p in MODEL.glob('*.safetensors')}
assert files==reference['weights']
raw=(HERE/'manifest.json').read_bytes()
data=json.loads(raw)
assert data==json.loads(json.dumps(generate()))
assert sha(HERE/'manifest.json')==EXPECTED
checks=audit(data,True)
proc=transformers.AutoProcessor.from_pretrained(MODEL,local_files_only=True)
tok=proc.tokenizer
base=tok.encode(SUFFIX,add_special_tokens=False)
for i,ch in enumerate(('A','B')):
    assert tok.encode(SUFFIX+ch,add_special_tokens=False)==base+[reference['options'][i]]
lengths={}
for arm in ('name','novel','borrowed'):
    for b in data['blocks'][1:]:
        for name in b['tags'][arm]:
            lengths[name]=tok.encode(' '+name,add_special_tokens=False)
checked=Counter()
for b in data['blocks']:
    for j in b['jobs']:
        kind=j.get('query','oracle')
        key=(j['arm'],kind,j['task'])
        if checked[key]:
            continue
        waves=[waveform(w['path'],w['sha'],w['gain']) for w in j['waves']]
        if kind=='silence':
            assert not waves[0].any()
        kw=dict(audio=waves,sampling_rate=16000) if waves else {}
        inp=proc(text=j['prompt']+SUFFIX,return_tensors='pt',**kw)
        assert inp.input_ids.shape[0]==1
        assert ('input_features' in inp)==bool(waves)
        assert inp.input_ids.device.type=='cpu'
        checked[key]+=1
assert len(checked)==61 and not torch.cuda.is_initialized()
print(json.dumps(dict(checks=checks,processor_cases=len(checked),token_ids=lengths,
                      host=platform.node(),weights=files,revision=REV,python=platform.python_version(),
                      torch=torch.__version__,transformers=transformers.__version__,librosa=librosa.__version__,
                      cuda_initialized=torch.cuda.is_initialized()),indent=2))

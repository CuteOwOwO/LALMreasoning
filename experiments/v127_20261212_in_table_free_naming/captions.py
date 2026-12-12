import json
import platform
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v122_*'))))
from run_batches import MODEL, REV, ensure_gpu_idle, sha, waveform, write, SUFFIX
from cached_worker import ExtractorCache
import torch
import transformers
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

@torch.inference_mode()
def main():
    resource=ensure_gpu_idle()
    t=time.time()
    manifest=HERE/'manifest.json'
    digest=sha(manifest)
    data=json.loads(manifest.read_text())
    torch.manual_seed(data['seed'])
    proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    proc.tokenizer.padding_side='left'
    proc.feature_extractor=cache=ExtractorCache(proc.feature_extractor)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
    runtime=dict(resource=resource,host=platform.node(),revision=REV,manifest=digest,script=sha(__file__),
                 torch=torch.__version__,transformers=transformers.__version__,seed=data['seed'],
                 weights={p.name:sha(p) for p in sorted(MODEL.glob('*.safetensors'))},max_new_tokens=16,
                 dtype='bfloat16',batch_size=6)
    write(HERE/f'runtime_{int(t)}.json',runtime)
    blocks=data['blocks']
    for start in range(0,len(blocks),4):
        group=blocks[start:start+4]
        pending=[]
        for b in group:
            out=HERE/f"audio_block_{b['id']:03}.json"
            if out.exists():
                report=json.loads(out.read_text())
                assert report['manifest']==digest and len(report['rows'])==len(b['jobs'])
            else:
                pending.append(b)
        cache.entries.clear()
        decoded={b['id']:[None]*len(b['jobs']) for b in pending}
        for mode in ('text','tts','sound'):
            jobs=[(b['id'],i,j) for b in pending for i,j in enumerate(b['jobs']) if j['mode']==mode]
            for start_batch in range(0,len(jobs),6):
                batch=jobs[start_batch:start_batch+6]
                prompts=[j['prefix']+SUFFIX for _,_,j in batch]
                waves=[waveform(w['path'],w['sha']) for _,_,j in batch for w in j['waves']]
                kwargs=dict(audio=waves,sampling_rate=16000) if waves else {}
                x=proc(text=prompts,padding=True,return_tensors='pt',**kwargs).to('cuda')
                output=model.generate(**x,max_new_tokens=16,do_sample=False)
                new=output[:,x.input_ids.shape[1]:]
                for (b,i,_), tokens in zip(batch,new,strict=True):
                    decoded[b][i]=dict(text=proc.tokenizer.decode(tokens,skip_special_tokens=True),tokens=tokens.tolist())
        for b in pending:
            assert all(v is not None for v in decoded[b['id']])
            write(HERE/f"audio_block_{b['id']:03}.json",dict(manifest=digest,rows=decoded[b['id']]))
            print('finished',b['id'],flush=True)
    print('seconds',round(time.time()-t,1),flush=True)


if __name__=='__main__':
    main()

import json
import platform
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('v084_*'))))
import run
from cached_worker import ExtractorCache

@lru_cache(None)
def parent_data(version):
    p = next(HERE.parent.glob(f'v{version:03}_*')) / 'jobs.json'
    return {b['id']:b for b in json.loads(p.read_text())['blocks']}, run.sha(p)

@lru_cache(None)
def parent_scores(version, block):
    p = next(HERE.parent.glob(f'v{version:03}_*')) / f'block_{block:03}.json'
    raw = json.loads(p.read_text())
    assert raw['manifest_hash'] == parent_data(version)[1]
    return raw['predictions']

def main():
    resource = run.ensure_gpu_idle()
    run.torch.manual_seed(961212)
    model = run.Runner()
    cache = ExtractorCache(model.proc.feature_extractor)
    model.proc.feature_extractor = cache
    manifest = next(HERE.parent.glob('v119_*/jobs.json'))
    data = json.loads(manifest.read_text())
    digest = run.sha(manifest)
    run.write(HERE/'runtime.json',dict(resource=resource,host=platform.node(),revision=run.REVISION,
              manifest=digest, script=run.sha(__file__), dtype='bfloat16', torch=run.torch.__version__,
              transformers=run.transformers.__version__, seed=961212, weights={p.name:run.sha(p) for p in run.MODEL.glob('*.safetensors')}))
    for start in range(0,len(data['jobs']),64):
        output = HERE/f'block_{start//64:03}.json'
        if output.exists():
            old = json.loads(output.read_text())
            assert old['manifest']==digest and len(old['rows'])==len(data['jobs'][start:start+64])
            continue
        rows = []
        refs = {}
        cache.entries.clear()
        for i,j in enumerate(data['jobs'][start:start+64],start):
            version,block,idx=j['parent']
            source, parent_hash=parent_data(version)
            assert parent_hash==data['parents'][str(version)]
            p=source[block]['jobs'][idx]
            identical=all(j[k]==val for k,val in p.items())
            if identical:
                score=parent_scores(version,block)[idx]
            else:
                waves=[]
                for r in j['waves']:
                    key=r['path'],r['sha']
                    if key not in refs:
                        refs[key]=run.waveform(*key)
                    waves.append(refs[key])
                score=run.score(model,j['prefix'],waves,j['question'],j['labels'],j['gold'])
            rows.append(dict(id=i,reused=identical,**{k:score[k] for k in ('logits','probs','top')}))
        run.write(output,dict(manifest=digest,rows=rows))
        print(start,len(rows),flush=True)

if __name__=='__main__':
    main()

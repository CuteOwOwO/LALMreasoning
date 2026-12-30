"""Usage: answer.py MODEL [--smoke]. Greedy answers, one recording and one question at a time, so nothing is padded. Audio loading as in v282 score.py."""
from functools import lru_cache
import importlib.util, json, platform, sys, time
from pathlib import Path
import torch, transformers
HERE = Path(__file__).resolve().parent
def module(name, path): s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
four = module('four', next(HERE.parent.glob('v248_*'))/'measure.py'); base, sha = four.base, four.base.p.sha
src = (next(HERE.parent.glob('v275_*'))/'score16.py').read_text(encoding='utf-8'); a, b = src.index('def one_encode'), src.index('@torch.inference_mode()'); exec(src[a:b])    # one_encode and FeatureCache, unchanged
@torch.inference_mode()
def main():
    model, smoke = sys.argv[1], '--smoke' in sys.argv; kind = 'omni' if model.startswith('omni') else model; man = json.loads((HERE/'manifest.json').read_text()); gpu, weights, net, proc, rev = four.load(model); tok = proc.tokenizer
    if kind != 'omni': one_encode(net)
    base.p.qwen_wave = lru_cache(maxsize=2)(base.p.qwen_wave); proc.feature_extractor = cache = FeatureCache(proc.feature_extractor); rows, t0 = [], time.time(); mute = man['inputs'][0]['path']
    for x in man['inputs'][:5 if smoke else None]:
        cache.entries.clear(); audio = x['mode'] == 'sound'; path = x['path'] if audio else mute; r = {}
        if audio: assert sha(Path(path)) == x['sha']
        for k, q in man['ask'].items():
            if not audio and not k.startswith('count'): continue
            m = base.make_inputs(proc, kind, [dict(prompt=('' if audio else f'Recording: a person says "{x["name"]}"\n')+q+'\n')], [path], 'audio' if audio else 'text').to('cuda'); n = m['input_ids'].shape[1]; y = net.generate(**m, max_new_tokens=60 if k == 'transcript' else 12, do_sample=False); r[k] = tok.decode(y[0, n:], skip_special_tokens=True).strip()
        rows.append(dict(id=x['id'], answers=r))
        if smoke or len(rows) % 40 == 0: print(x['id'], round(time.time()-t0, 1), r, flush=True)
    (HERE/f"{model}{'_smoke' if smoke else ''}.json").write_text(json.dumps(dict(model=model, host=platform.node(), gpu=gpu, weights=weights, revision=rev, torch=torch.__version__, transformers=transformers.__version__, manifest=sha(HERE/'manifest.json'), script=sha(Path(__file__)), rows=rows), indent=0)+'\n'); print('DONE', len(rows), round(time.time()-t0, 1), flush=True)
main()

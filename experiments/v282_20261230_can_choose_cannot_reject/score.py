"""Usage: score.py MODEL [--smoke]. Input handling as in v275 score16.py (16 kHz, no padding, one recording per batch, every input type checked against single native runs)."""
from functools import lru_cache
import importlib.util, json, platform, sys, time, wave
from pathlib import Path
import librosa, numpy as np, torch, transformers
HERE = Path(__file__).resolve().parent
def module(name, path): s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
four = module('four', next(HERE.parent.glob('v248_*'))/'measure.py'); base, sha = four.base, four.base.p.sha
src = (next(HERE.parent.glob('v275_*'))/'score16.py').read_text(encoding='utf-8'); a, b = src.index('def one_encode'), src.index('@torch.inference_mode()'); exec(src[a:b])    # one_encode and FeatureCache, unchanged

@torch.inference_mode()
def main():
    model, smoke = sys.argv[1], '--smoke' in sys.argv; kind = 'omni' if model.startswith('omni') else model; man = json.loads((HERE/'manifest.json').read_text()); out = HERE/(model+('_smoke' if smoke else '')); out.mkdir(); tmp = Path('/mnt/local/i_Angus/lalm_reasoning/v282')
    def save(f, x):
        with wave.open(str(f), 'wb') as h: h.setnchannels(1); h.setsampwidth(2); h.setframerate(16000); h.writeframes((np.clip(x, -1, 1)*32767).astype('<i2').tobytes())
    save(tmp/f'mute_{model}.wav', np.zeros(80000)); gpu, weights, net, proc, rev = four.load(model); tok = proc.tokenizer
    if kind != 'omni': one_encode(net)
    base.p.qwen_wave = lru_cache(maxsize=2)(base.p.qwen_wave); proc.feature_extractor = cache = FeatureCache(proc.feature_extractor); lab = []
    for w in ('Yes', 'No', 'A', 'B'): t = tok.encode(w, add_special_tokens=False); assert len(t) == 1 and tok.decode(t).strip() == w; lab.append(t[0])
    (out/'runtime.json').write_text(json.dumps(dict(host=platform.node(), gpu=gpu, weights=weights, revision=rev, labels=lab, torch=torch.__version__, transformers=transformers.__version__, manifest=sha(HERE/'manifest.json'), script=sha(Path(__file__))))+'\n')
    size = 1 if kind == 'audio_flamingo3' else 16; items = [next(x for x in man['inputs'] if x['mode'] == m) for m in ('text', 'mute', 'sound')] if smoke else man['inputs']; seen, t0 = set(), time.time()
    for x in items:
        cache.entries.clear(); audio = x['mode'] in ('sound', 'mute'); path = str(tmp/f'mute_{model}.wav')
        if x['mode'] == 'sound': assert sha(Path(x['path'])) == x['sha']; path = str(tmp/f"{x['id']}_{model}_16k.wav"); save(path, librosa.load(x['path'], sr=16000)[0])
        pre = '' if audio else f"Recording: {x['name']}\n"; ix = [i for i, q in enumerate(man['questions']) if q['kind'] != 'choice' or q['about'] == x['thing']]; P = [dict(prompt=pre+man['questions'][i]['ask']+'\n') for i in ix]; L = [len(tok.encode(p['prompt'])) for p in P]
        def run(rows):
            b = base.make_inputs(proc, kind, rows, [path]*len(rows), 'audio' if audio else 'text'); m = b.get('attention_mask'); assert m is None or bool(m.all()), 'padding found'; y = net(**b.to('cuda'), use_cache=False).logits[:, -1].float(); return y[:, lab].tolist(), y.argmax(-1).tolist()
        z, top, par = [None]*len(P), [None]*len(P), []
        for n in sorted(set(L)):
            g = [i for i in range(len(P)) if L[i] == n]
            for j in range(0, len(g), size):
                k = g[j:j+size]
                for i, v, t in zip(k, *run([P[i] for i in k])): z[i], top[i] = v, t
        if x['mode'] not in seen:
            seen.add(x['mode'])
            for i in np.linspace(0, len(P)-1, 10).astype(int): cache.entries.clear(); v = run([P[i]])[0][0]; w = z[i]; par.append(max(abs((v[0]-v[1])-(w[0]-w[1])), abs((v[2]-v[3])-(w[2]-w[3]))))
            assert max(par) < .75, (x['id'], par)
        (out/f"{x['id']}.json").write_text(json.dumps(dict(id=x['id'], q=ix, z=z, top=[lab.index(t) if t in lab else -1 for t in top], parity=par))+'\n'); print(x['id'], round(time.time()-t0, 1), 'answer on top', round(float(np.mean([t in lab for t in top])), 3), [round(v, 3) for v in par], flush=True)
    print('DONE', len(items), round(time.time()-t0, 1), flush=True)
main()

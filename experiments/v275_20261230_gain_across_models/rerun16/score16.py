"""score.py plus two input fixes: recordings are resampled to 16 kHz with librosa as in v274, and repeated audio preprocessing is cached.
Usage: score16.py MODEL [--smoke] [--batch]"""
from functools import lru_cache
import librosa
import importlib.util, json, platform, sys, time, wave
from pathlib import Path
import numpy as np
import torch, transformers
HERE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('four', next(HERE.parent.glob('v248_*'))/'measure.py'); four = importlib.util.module_from_spec(spec); spec.loader.exec_module(four)
base, sha = four.base, four.base.p.sha
NAMES = dict(dog='a dog barking', pig='a pig oinking', cow='a cow mooing', frog='a frog croaking', cat='a cat meowing', sheep='a sheep bleating', chirping_birds='birds chirping')

def one_encode(net):
    """All rows of a batch hold the same recording: encode it once and repeat. Checked against single-item native runs."""
    tower = next((m for n, m in net.named_modules() if n.split('.')[-1] == 'audio_tower'), None)
    native = tower.forward
    def fwd(x, *a, **k):
        n = x.shape[0]
        if x.dim() != 3 or n == 1 or not bool((x == x[:1]).all()): return native(x, *a, **k)
        cut = lambda v: v[:1] if torch.is_tensor(v) and v.dim() and v.shape[0] == n else v
        o = native(x[:1], *[cut(v) for v in a], **{q: cut(v) for q, v in k.items()})
        for key in list(o.keys()):
            if torch.is_tensor(o[key]) and o[key].shape[0] == 1: o[key] = o[key].repeat(n, *[1]*(o[key].dim()-1))
        return o
    tower.forward = fwd

class FeatureCache:
    """Every batch of one input holds one recording, so its features are computed once. Emptied before each new input."""
    def __init__(self, f): self.f, self.entries = f, {}
    def __getattr__(self, n): return getattr(self.f, n)
    def __call__(self, waves, **k):
        key = len(waves) if isinstance(waves, (list, tuple)) else 0, repr(sorted(k.items()))
        if key not in self.entries: self.entries[key] = dict(self.f(waves, **k))
        return dict(self.entries[key])

@torch.inference_mode()
def main():
    model, smoke = sys.argv[1], '--smoke' in sys.argv; kind = 'omni' if model == 'omni7b' else model
    man = json.loads((HERE/'manifest.json').read_text(encoding='utf-8')); Q = man['questions']
    out = HERE/"rerun16"/(model + ('_smoke' if smoke else '')); out.mkdir()
    blank = Path('/mnt/local/i_Angus/lalm_reasoning/v275'); blank.mkdir(exist_ok=True)
    for name, x in (('mute', np.zeros(80000)), ('noise', np.random.default_rng(man['seed']).standard_normal(80000)*.04)):
        f = blank/f'{name}_{model}.wav'
        with wave.open(str(f), 'wb') as h: h.setnchannels(1); h.setsampwidth(2); h.setframerate(16000); h.writeframes((np.clip(x, -1, 1)*32767).astype('<i2').tobytes())
    gpu, weights, net, proc, rev = four.load(model); tok = proc.tokenizer
    if kind != 'omni': one_encode(net)
    base.p.qwen_wave = lru_cache(maxsize=2)(base.p.qwen_wave); proc.feature_extractor = cache = FeatureCache(proc.feature_extractor)
    lab = []
    for w in ('Yes', 'No'):
        t = tok.encode(w, add_special_tokens=False); assert len(t) == 1 and tok.decode(t).strip() == w; lab.append(t[0])
    (out/'runtime.json').write_text(json.dumps(dict(host=platform.node(), gpu=gpu, weights=weights, revision=rev, labels=lab, torch=torch.__version__, transformers=transformers.__version__,
        manifest=sha(HERE/'manifest.json'), scripts={p.name: sha(p) for p in sorted(HERE.glob('*.py'))}))+'\n')
    size = 1 if kind == 'audio_flamingo3' and '--batch' not in sys.argv else 16
    items = [next(x for x in man['inputs'] if x['mode'] == m) for m in ('text', 'mute', 'sound')] if smoke else man['inputs']
    seen, t0 = set(), time.time()
    def run(x, rows):
        audio = x['mode'] not in ('text', 'generic')
        path = x.get('path') or str(blank/f"{x['mode']}_{model}.wav")
        b = base.make_inputs(proc, kind, rows, [path]*len(rows), 'audio' if audio else 'text')
        m = b.get('attention_mask'); assert m is None or bool(m.all()), 'padding found'
        return net(**b.to('cuda'), use_cache=False).logits[:, -1].float()
    for x in items:
        cache.entries.clear()
        if 'path' in x:
            assert sha(Path(x['path'])) == x['sha']; y, _ = librosa.load(x['path'], sr=16000); f = blank/f"{x['id']}_{model}_16k.wav"
            with wave.open(str(f), 'wb') as h: h.setnchannels(1); h.setsampwidth(2); h.setframerate(16000); h.writeframes((np.clip(y, -1, 1)*32767).astype('<i2').tobytes())
            x = dict(x, path=str(f))
        pre = '' if x['mode'] not in ('text', 'generic') else f"Recording: {NAMES.get(x['animal'], 'an animal making a sound')}\n"
        P = [dict(prompt=pre + q['ask'] + '\n') for q in Q]; L = [len(tok.encode(p['prompt'])) for p in P]
        z, top = [None]*len(P), [None]*len(P)
        for n in sorted(set(L)):
            ix = [i for i in range(len(P)) if L[i] == n]
            for j in range(0, len(ix), size):
                k = ix[j:j+size]; y = run(x, [P[i] for i in k])
                for i, v, t in zip(k, y[:, lab].tolist(), y.argmax(-1).tolist()): z[i], top[i] = v, t
        par = []
        if x['mode'] not in seen:
            seen.add(x['mode'])
            for i in (0, 23, 46, 77, 101, 128, 150, 171): cache.entries.clear(); par.append(max(abs(a-b) for a, b in zip(run(x, [P[i]])[0, lab].tolist(), z[i])))
            assert max(par) < .75, (x['id'], par)
        (out/f"{x['id']}.json").write_text(json.dumps(dict(id=x['id'], z=z, top=top, parity=par))+'\n')
        print(x['id'], round(time.time()-t0, 1), 'yes/no top', round(float(np.mean([t in lab for t in top])), 3), 'Yes share', round(float(np.mean([a > b for a, b in z])), 3), [round(v, 3) for v in par], flush=True)
    print('DONE', len(items), round(time.time()-t0, 1), flush=True)
main()

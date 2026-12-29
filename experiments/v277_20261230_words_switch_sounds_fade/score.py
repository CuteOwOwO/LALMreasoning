"""Omni-3B: fine steps from neutral to full, for typed names, recordings and spoken names. Usage: score.py PART PARTS [--smoke]"""
import json, platform, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('v084_*'))))
from run import Runner, ensure_gpu_idle, MODEL, REVISION, SUFFIX, START, AUDIO, DESCRIPTIONS, waveform, sha
V74, V75 = next(HERE.parent.glob('v274_*'))/'manifest.json', next(HERE.parent.glob('v275_*'))/'manifest.json'
SEED, BATCH = 2771230, 48
ALPHA = [0, .1, .2, .3, .4] + [round(.5+.025*i, 3) for i in range(11)] + [.8, .9, 1]
BETA = [round(.1*i, 1) for i in range(11)]
ONE = dict(dog=('dog', 'barking'), pig=('pig', 'oinking'), cow=('cow', 'mooing'), frog=('frog', 'croaking'), cat=('cat', 'meowing'), sheep=('sheep', 'bleating'), chirping_birds=('bird', 'chirping'))
def natural(x):
    n, v = ONE[x]; swap = n[0] + n[2] + n[1] + n[3:]
    return [f'a {n}', f'{v}', f'a {swap} {v[:2] + v[3:]}', f'a {n[0]}{"_"*(len(n)-1)} {v}', f'maybe a {n} {v}', f'a {n} {v}, or possibly some other animal', f'something that sounds a bit like a {n}',
            f'an unclear sound, perhaps a {n}', f'a {n} {v}, but I am only 50% sure', f'not sure, 30% chance it is a {n}']

def jobs():
    a, b = json.loads(V74.read_text(encoding='utf-8')), json.loads(V75.read_text(encoding='utf-8')); animals = list(a['truth']); out = []
    for x in animals:
        out += [dict(id=f'text_{x}_{n}_{v}', arm='text', animal=x, neutral=n, k=v) for n in ('something', 'object') for v in ALPHA]
        out += [dict(id=f'slots_{x}_{m}', arm='slots', animal=x, k=m, say=' '.join([ONE[x][0]]*m + ['something']*(8-m))) for m in (0, 1, 2, 4, 8)]
        out += [dict(id=f'natural_{x}_{i}', arm='natural', animal=x, k=i, say=t) for i, t in enumerate(natural(x))]
        for mode, num in (('sound', 3), ('tts', 1)):
            for c in [c for c in b['inputs'] if c['mode'] == mode and c['animal'] == x][:num]:
                out += [dict(id=f"{c['id']}_scale_{v}", arm=mode, animal=x, clip=c['id'], k=v, path=c['path'], sha=c['sha']) for v in BETA]
                if mode == 'sound': out += [dict(id=f"{c['id']}_snr_{v}", arm='snr', animal=x, clip=c['id'], k=v, path=c['path'], sha=c['sha']) for v in (10, 0, -10, -20)]
    out.append(dict(id='mute', arm='mute', animal=None, k=0))
    return [q for q in a['questions'] if q['kind'] != 'heard'], out

@torch.inference_mode()
def main():
    part, parts, smoke = int(sys.argv[1]), int(sys.argv[2]), '--smoke' in sys.argv
    Q, J = jobs(); mine = [next(j for j in J if j['arm'] == m and j['k'] == k) for m, k in (('text', .6), ('slots', 1), ('natural', 3), ('sound', .5), ('snr', 0), ('tts', 1), ('mute', 0))] if smoke else J[part::parts]
    out = HERE/('smoke' if smoke else 'omni'); out.mkdir(exist_ok=True); gpu = ensure_gpu_idle(); torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    r = Runner(); net, proc, tok = r.net, r.proc, r.proc.tokenizer; tok.padding_side = 'right'
    W, end, table = net.lm_head.weight.float(), tok.encode(SUFFIX), net.get_input_embeddings()
    lab = [tok.encode(SUFFIX + w)[-1] for w in ('Yes', 'No')]
    (out/f'runtime{part}.json').write_text(json.dumps(dict(host=platform.node(), gpu=gpu, revision=REVISION, seed=SEED, labels=lab, script=sha(Path(__file__)), material=[sha(V74), sha(V75)], weights={p.name: sha(p) for p in sorted(MODEL.glob('*.safetensors'))}))+'\n')
    def feats(w):
        i = proc(text=START + AUDIO + SUFFIX, audio=[w], sampling_rate=16000, return_tensors='pt').to('cuda'); n = i.feature_attention_mask.sum(-1)
        return net.get_audio_features(i.input_features, feature_attention_mask=i.feature_attention_mask, audio_feature_lengths=None).float(), n
    t0 = time.time()
    for j in mine:
        f = None
        if j['arm'] in ('text', 'slots', 'natural'): target = j.get('say') or DESCRIPTIONS[j['animal']]
        else:
            w = np.zeros(80000, np.float32) if j['arm'] == 'mute' else waveform(j['path'], j['sha'])
            if j['arm'] == 'snr': w = (w + np.random.default_rng(SEED).standard_normal(len(w))*np.sqrt((w**2).mean())*10**(-j['k']/20)).astype(np.float32); w = w/max(1, np.abs(w).max())
            f, length = feats(w); target = AUDIO
            if j['arm'] in ('sound', 'tts') and j['k'] != 1:
                s, _ = feats(w*0); assert s.shape == f.shape; f = s + j['k']*(f - s)
            target = target.replace('<|AUDIO|>', '<|AUDIO|>'*len(f))
        head = START + 'Target event: '; P = [head + target + '\n' + q['ask'] + '\n' + SUFFIX for q in Q]; z, top = [], []
        for i in range(0, len(P), BATCH):
            t = tok(P[i:i+BATCH], padding=True, return_tensors='pt').to('cuda'); ids, mask = t.input_ids, t.attention_mask; n = len(ids); emb = table(ids)
            if f is not None:
                am = ids == net.config.audio_token_index; assert (am.sum(1) == len(f)).all(); emb[am] = f.repeat(n, 1).to(emb.dtype)
            elif j['arm'] == 'text' and j['k'] != 1:
                a = len(tok.encode(head.rstrip(' '))); b = len(tok.encode(head + target)); assert (ids[:, a:b] == ids[0, a:b]).all() and tok.decode(ids[0, a:b]).strip() == target, tok.decode(ids[0, a:b])
                nid = tok.encode(' ' + j['neutral'], add_special_tokens=False); assert len(nid) == 1; nv = table.weight[nid[0]].float()
                emb[:, a:b] = (nv + j['k']*(emb[:, a:b].float() - nv)).to(emb.dtype)
            pos, _ = net.get_rope_index(ids, attention_mask=mask, audio_seqlens=None if f is None else length.repeat(n)); last = mask.sum(1)-1; k = torch.arange(n, device='cuda')
            assert (ids[k, last] == end[-1]).all()
            y = net.model(inputs_embeds=emb, position_ids=pos, attention_mask=mask, use_cache=False).last_hidden_state[k, last].float() @ W.T
            z += y[:, lab].tolist(); top += y.argmax(-1).tolist()
        (out/f"{j['id']}.json").write_text(json.dumps(dict(j, z=z, top=top))+'\n')
        print(j['id'], round(time.time()-t0, 1), 'yes/no top', round(float(np.mean([t in lab for t in top])), 3), flush=True)
    print('DONE', len(mine), flush=True)
main()

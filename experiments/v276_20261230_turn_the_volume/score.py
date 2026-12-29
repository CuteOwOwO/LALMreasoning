"""Omni-3B with the typed name turned down or the recording turned up. Usage: score.py PART PARTS [--smoke]"""
import json, platform, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('v084_*'))))
from run import Runner, ensure_gpu_idle, MODEL, REVISION, SUFFIX, START, AUDIO, DESCRIPTIONS, waveform, sha
V74, V75 = next(HERE.parent.glob('v274_*'))/'manifest.json', next(HERE.parent.glob('v275_*'))/'manifest.json'
SEED, BATCH = 2761230, 48
ALPHA, BETA, RAND = (1, .75, .5, .35, .25, .15, 0), (.5, 1, 1.5, 2, 3), (1.5, 2, 3)

def jobs():
    a, b = json.loads(V74.read_text(encoding='utf-8')), json.loads(V75.read_text(encoding='utf-8')); animals = list(a['truth']); out = []
    for x in animals:
        out += [dict(id=f'text_{x}_{n}_{v}', arm='text', animal=x, neutral=n, k=v) for n in ('something', 'object') for v in ALPHA]
        clips = [c for c in b['inputs'] if c['mode'] == 'sound' and c['animal'] == x][:5]
        for c in clips:
            out += [dict(id=f"{c['id']}_{arm}_{v}", arm=arm, animal=x, clip=c['id'], k=v, path=c['path'], sha=c['sha']) for arm, ks in (('scale', BETA), ('random', RAND)) for v in ks]
    out.append(dict(id='mute', arm='mute', animal=None, k=0))
    return a['questions'], out

@torch.inference_mode()
def main():
    part, parts, smoke = int(sys.argv[1]), int(sys.argv[2]), '--smoke' in sys.argv
    Q, J = jobs(); mine = [J[0], J[4], J[14], J[15], J[16], J[19], J[-1]] if smoke else J[part::parts]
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
        if j['arm'] == 'text': target = DESCRIPTIONS[j['animal']]
        else:
            w = np.zeros(80000, np.float32) if j['arm'] == 'mute' else waveform(j['path'], j['sha']); f, length = feats(w); target = AUDIO
            if j['arm'] != 'mute':
                s, _ = feats(w*0); assert s.shape == f.shape; d = f - s
                if j['arm'] == 'scale': f = f if j['k'] == 1 else s + j['k']*d
                else:
                    g = torch.randn(f.shape, generator=torch.Generator().manual_seed(SEED)).to('cuda')
                    f = f + (j['k']-1)*d.norm(dim=-1, keepdim=True)*g/g.norm(dim=-1, keepdim=True)
            target = target.replace('<|AUDIO|>', '<|AUDIO|>'*len(f))
        head = START + 'Target event: '; P = [head + target + '\n' + q['ask'] + '\n' + SUFFIX for q in Q]; z, top = [], []
        for i in range(0, len(P), BATCH):
            t = tok(P[i:i+BATCH], padding=True, return_tensors='pt').to('cuda'); ids, mask = t.input_ids, t.attention_mask; n = len(ids); emb = table(ids)
            if f is not None:
                am = ids == net.config.audio_token_index; assert (am.sum(1) == len(f)).all(); emb[am] = f.repeat(n, 1).to(emb.dtype)
            elif j['k'] != 1:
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

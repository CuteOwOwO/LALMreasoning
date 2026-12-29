"""Yes/No logits for every input x question. Usage: score.py PART PARTS [--smoke]"""
import json, platform, sys, time
from pathlib import Path
import numpy as np
import torch, transformers

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('v084_*'))))
from run import Runner, ensure_gpu_idle, MODEL, REVISION, SUFFIX, START, AUDIO, DESCRIPTIONS, waveform, sha

SR, BATCH = 16000, 48

@torch.inference_mode()
def main():
    part, parts, smoke = int(sys.argv[1]), int(sys.argv[2]), '--smoke' in sys.argv
    man = json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
    items = man['inputs'][:5] if smoke else [x for i, x in enumerate(man['inputs']) if i % parts == part]
    out = HERE/('smoke' if smoke else 'omni'); out.mkdir(exist_ok=True)
    idle = ensure_gpu_idle()
    torch.manual_seed(man['seed'])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    r = Runner(); net, proc, tok = r.net, r.proc, r.proc.tokenizer
    tok.padding_side = 'right'
    weight = net.lm_head.weight.float()
    end = tok.encode(SUFFIX)
    lab = []
    for w in ('Yes', 'No'):
        t = tok.encode(SUFFIX + w); assert t[:-1] == end, w; lab.append(t[-1])
    (out/f'runtime{part}.json').write_text(json.dumps(dict(host=platform.node(), gpu=idle, revision=REVISION, labels=lab, batch=BATCH,
        torch=torch.__version__, transformers=transformers.__version__, manifest=sha(HERE/'manifest.json'),
        scripts={p.name: sha(p) for p in sorted(HERE.glob('*.py'))}, weights={p.name: sha(p) for p in sorted(MODEL.glob('*.safetensors'))}))+'\n')
    prompts = lambda x: [START + 'Target event: ' + (DESCRIPTIONS[x['animal']] if x['mode'] == 'text' else 'an animal making a sound' if x['mode'] == 'generic' else AUDIO) + '\n' + q['ask'] + '\n' + SUFFIX for q in man['questions']]
    seen, t0 = set(), time.time()
    for x in items:
        wave = None
        if x['mode'] == 'mute': wave = np.zeros(5*SR, np.float32)
        if x['mode'] == 'noise': wave = (np.random.default_rng(man['seed']).standard_normal(5*SR)*.04).astype(np.float32)
        if 'path' in x: wave = waveform(x['path'], x['sha'])
        P, feats, length = prompts(x), None, None
        if wave is not None:
            inp = proc(text=P[0], audio=[wave], sampling_rate=SR, return_tensors='pt').to('cuda')
            length = inp.feature_attention_mask.sum(-1)
            feats = net.get_audio_features(inp.input_features, feature_attention_mask=inp.feature_attention_mask, audio_feature_lengths=None)
            P = [p.replace('<|AUDIO|>', '<|AUDIO|>'*len(feats)) for p in P]
        z, top = [], []
        for i in range(0, len(P), BATCH):
            t = tok(P[i:i+BATCH], padding=True, return_tensors='pt').to('cuda'); ids, mask = t.input_ids, t.attention_mask; n = len(ids)
            emb = net.get_input_embeddings()(ids); am = ids == net.config.audio_token_index
            if feats is not None:
                assert (am.sum(1) == len(feats)).all(); emb[am] = feats.repeat(n, 1).to(emb.dtype)
            else: assert not am.any()
            pos, _ = net.get_rope_index(ids, attention_mask=mask, audio_seqlens=None if length is None else length.repeat(n))
            last = mask.sum(1)-1; k = torch.arange(n, device='cuda')
            assert (ids[k, last] == end[-1]).all()
            y = net.model(inputs_embeds=emb, position_ids=pos, attention_mask=mask, use_cache=False).last_hidden_state[k, last].float() @ weight.T
            z += y[:, lab].tolist(); top += y.argmax(-1).tolist()
        par = []
        if x['mode'] not in seen:                       # native single-item forward must match the batched path
            seen.add(x['mode'])
            for i in (0, 77, 150):
                kw = dict(audio=[wave], sampling_rate=SR) if wave is not None else {}
                h = net(**proc(text=prompts(x)[i], return_tensors='pt', **kw).to('cuda'), use_cache=False, output_hidden_states=True).hidden_states[-1][0, -1].float()
                v = (weight @ h)[lab].tolist(); par.append(max(abs(a-b) for a, b in zip(v, z[i])))
            assert max(par) < .5, (x['id'], par)
        (out/f"{x['id']}.json").write_text(json.dumps(dict(id=x['id'], z=z, top=top, parity=par))+'\n')
        print(x['id'], round(time.time()-t0, 1), 'yes/no top', round(np.mean([t in lab for t in top]), 3), par, flush=True)
    print('DONE', len(items), round(time.time()-t0, 1), flush=True)

main()

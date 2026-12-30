"""Two-turn dialogue. The audio comes first, then question 1, a fixed reply that contains no answer, then question 2. Usage: score.py MODEL [--smoke]
kept: everything can look at the audio. cut: nothing after question 1 can. never: no text at all can."""
import importlib.util, json, platform, sys, time
from pathlib import Path
import torch, transformers
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('four', next(HERE.parent.glob('v248_*'))/'measure.py'); four = importlib.util.module_from_spec(spec); spec.loader.exec_module(four)
base, sha = four.base, four.base.p.sha
Q1 = dict(words='What sentence does the speaker say?', voice='Is the speaker a man or a woman?', animal='Which animal is heard in the background?',
    listen='Please listen to the recording carefully.', unrelated='How many days are there in a normal week?',
    everything='What sentence does the speaker say, is the speaker a man or a woman, and which animal is heard in the background?')
ASK = dict(words='Which sentence does the speaker say?', voice='Is the speaker a man or a woman?', animal='Which animal is heard in the background?'); REPLY = 'One moment, please.'
def second(x, k, swap):
    o = x[k][::-1] if swap else x[k]; q = '"' if k == 'words' else ''
    return f'{ASK[k]}\nA. {q}{o[0]}{q}\nB. {q}{o[1]}{q}\nAnswer with A or B.\n'

@torch.inference_mode()
def main():
    model, smoke = sys.argv[1], '--smoke' in sys.argv; kind = 'omni' if model.startswith('omni') else model; items = json.loads((HERE/'manifest.json').read_text())['items'][:2 if smoke else None]
    out = HERE/'scores'; out.mkdir(exist_ok=True); gpu, weights, net, proc, rev = four.load(model); tok = proc.tokenizer; wav = base.p.qwen_wave
    lab = [tok.encode(c, add_special_tokens=False) for c in 'AB']; assert all(len(v) == 1 for v in lab); lab = [v[0] for v in lab]
    stacks = [(n, m) for n, m in net.named_modules() if isinstance(m, torch.nn.ModuleList) and n.split('.')[-1] == 'layers' and not any(w in n for w in ('audio', 'visual', 'tower'))]; assert len(stacks) == 1, [n for n, _ in stacks]
    state = {}
    def hook(module, args, kw):
        assert 'attention_mask' in kw and args[0].shape[1] == len(state['m']), (sorted(kw), args[0].shape); state['calls'] += 1; return args, dict(kw, attention_mask=state['m'][None, None])
    handles = [m.register_forward_pre_hook(hook, with_kwargs=True) for m in stacks[0][1]]; depth = len(stacks[0][1])
    def inputs(x, q1, q2):
        if kind in ('omni', 'qwen2_audio'):
            s, a, e = (base.parent.support.START, base.parent.support.AUDIO, base.parent.support.SUFFIX) if kind == 'omni' else ('<|im_start|>user\n', base.p.AUDIO, base.p.SUFFIX)
            return proc(text=[f'{s}Recording: {a}\n{q1}{e}{REPLY}<|im_end|>\n<|im_start|>user\n{q2}{e}'], audio=[wav(x['path'])], sampling_rate=16000, return_tensors='pt')
        t = proc.tokenizer.apply_chat_template([[dict(role='user', content=[dict(type='audio', path=x['path']), dict(type='text', text=q1)]), dict(role='assistant', content=[dict(type='text', text=REPLY)]), dict(role='user', content=[dict(type='text', text=q2)])]], tokenize=False, add_generation_prompt=True)
        b = proc(text=t, audio=[wav(x['path'])], return_tensors='pt', text_kwargs={'padding': True}, audio_kwargs={'padding': 'max_length'}); b['input_features'] = b['input_features'].bfloat16(); return b
    end = tok.encode('<|im_end|>', add_special_tokens=False); assert len(end) == 1
    (out/f'{model}.runtime.json').write_text(json.dumps(dict(host=platform.node(), gpu=gpu, weights=weights, revision=rev, labels=lab, torch=torch.__version__, transformers=transformers.__version__, manifest=sha(HERE/'manifest.json'), script=sha(Path(__file__)), Q1=Q1, ASK=ASK, REPLY=REPLY))+'\n')
    t0, rows, gap = time.time(), [], 0.
    f = open(out/f'{model}{"_smoke" if smoke else ""}.jsonl', 'w')
    for n, x in enumerate(items):
        for k in ASK:
            for swap in (0, 1):
                for a in Q1:
                    b = inputs(x, Q1[a], second(x, k, swap)).to('cuda'); ids = b['input_ids'][0]; L = len(ids); v, c = ids.unique(return_counts=True); sound = ids == v[c.argmax()]
                    assert int(sound.sum()) > 50 and ('attention_mask' not in b or bool(b['attention_mask'].all())); last = int(sound.nonzero().max()); stop = int(((ids == end[0]) & (torch.arange(L, device='cuda') > last)).nonzero()[0]); tri = torch.ones(L, L, dtype=torch.bool, device='cuda').tril()
                    for access in ('kept', 'cut') + (('never',) if a == 'listen' else ()):
                        m = tri.clone()
                        if access != 'kept': m[(stop if access == 'cut' else last)+1:] &= ~sound
                        state.update(m=m, calls=0); y = net(**b, use_cache=False).logits[0, -1].float(); assert state['calls'] == depth
                        r = dict(id=x['id'], speaker=x['speaker'], q1=a, q2=k, swap=swap, access=access, margin=float(y[lab[swap]]-y[lab[1-swap]]), top=int(y.argmax()) in lab); rows.append(r); f.write(json.dumps(r)+'\n')
                    if n < 2 and a in ('words', 'unrelated'):    # the added full mask must reproduce the untouched model
                        for h in handles: h.remove()
                        y0 = net(**b, use_cache=False).logits[0, -1].float(); handles[:] = [q.register_forward_pre_hook(hook, with_kwargs=True) for q in stacks[0][1]]
                        kept = next(r for r in rows[::-1] if r['access'] == 'kept'); gap = max(gap, abs(float(y0[lab[swap]]-y0[lab[1-swap]])-kept['margin'])); assert gap < .5, gap
        if n < 3 or n % 10 == 0: f.flush(); print(n, x['id'], round(time.time()-t0, 1), 'tokens', L, 'audio', int(sound.sum()), 'max gap to native', round(gap, 4), 'A/B on top', round(sum(r['top'] for r in rows)/len(rows), 3), flush=True)
    print('DONE', len(rows), round(time.time()-t0, 1), 'max gap', round(gap, 4), flush=True)
main()

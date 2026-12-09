#!/usr/bin/env python3
"""Balanced counterfactual follow-up to audio_access_smoke; still exploratory."""
import csv, hashlib, itertools, json, os, random, re, time
from pathlib import Path
import librosa
import numpy as np
import torch
import transformers
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

ROOT=Path(__file__).resolve().parent
MODEL=Path('/mnt/local/i_Angus/hf-mai/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a')
SAKURA=Path('/mnt/local/i_Angus/mai-sakura/data/Animal')
TTS=ROOT.parent/'audio_access_smoke/tts'
CONCEPTS=['cat','dog','rooster']
SEED=20261210
SYSTEM=re.compile(r'\A<\|im_start\|>system\n.*?<\|im_end\|>\n',re.S)

def build():
    rng=random.Random(SEED)
    colors=['red','blue','green']; shapes=['circle','square','triangle']
    cperm=list(itertools.permutations(colors)); sperm=list(itertools.permutations(shapes))
    rng.shuffle(cperm); rng.shuffle(sperm)
    questions=[]
    choices=CONCEPTS.copy();rng.shuffle(choices)
    questions.append(dict(qid='identify',typ='identify',prompt='Which animal is represented by the input?',
                          choices=choices,answers={c:c for c in CONCEPTS}))
    for j in range(4):
        m1=dict(zip(CONCEPTS,cperm[j]));m2=dict(zip(colors,sperm[j]))
        order=CONCEPTS.copy();rng.shuffle(order)
        rules='; '.join(f'{x} maps to {m1[x]}' for x in order)
        cc=colors.copy();rng.shuffle(cc)
        questions.append(dict(qid=f'one_{j}',typ='one_rule',
                              prompt=f'Use these arbitrary rules: {rules}. Which color maps from the animal in the input?',
                              choices=cc,answers={c:m1[c] for c in CONCEPTS}))
        order2=colors.copy();rng.shuffle(order2)
        rules2='; '.join(f'{x} maps to {m2[x]}' for x in order2)
        sc=shapes.copy();rng.shuffle(sc)
        questions.append(dict(qid=f'two_{j}',typ='two_rules',
                              prompt=f'Use these arbitrary rules: {rules}. Then {rules2}. Which shape maps from the animal in the input?',
                              choices=sc,answers={c:m2[m1[c]] for c in CONCEPTS}))
    for q in questions:
        q['question']=q['prompt']+'\n'+'  '.join(f'({i}) {v}' for i,v in zip('ABC',q['choices']))+'\nAnswer with only the letter A, B, or C.'
        q['gold_by_concept']={c:'ABC'[q['choices'].index(q['answers'][c])] for c in CONCEPTS}
        assert set(q['gold_by_concept'].values())==set('ABC')
    source=list(csv.DictReader((SAKURA/'metadata.csv').open()))
    clips={}
    for c in CONCEPTS:
        clips[c]=[]; hashes=set()
        for row in source:
            if row['attribute_label']!=c: continue
            path=SAKURA/'audio'/row['file']; sha=hashlib.sha256(path.read_bytes()).hexdigest()
            if sha in hashes: continue
            clips[c].append(dict(path=str(path),sha256=sha));hashes.add(sha)
            if len(clips[c])==3:break
        assert len(clips[c])==3
    rows=[]
    for q in questions:
        for c in CONCEPTS:
            for n,clip in enumerate(clips[c]):
                rows.append(dict(sample_id=f"{q['qid']}_{c}_{n}",question_id=q['qid'],
                                 question_type=q['typ'],concept=c,clip_number=n,
                                 audio_path=clip['path'],audio_sha256=clip['sha256'],
                                 speech_path=str(TTS/(c+'.wav')),question=q['question'],
                                 choices=q['choices'],gold=q['gold_by_concept'][c],split='exploratory'))
    (ROOT/'questions.json').write_text(json.dumps(questions,indent=2)+'\n')
    (ROOT/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return questions,rows

def main():
    start=time.monotonic();questions,rows=build()
    p=AutoProcessor.from_pretrained(MODEL,local_files_only=True); tok=p.tokenizer
    ids=[tok.encode(x,add_special_tokens=False) for x in 'ABC'];assert all(len(x)==1 for x in ids)
    ids=[x[0] for x in ids]
    model=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
               attn_implementation='sdpa',local_files_only=True).to('cuda:0').eval()
    wave_cache={}; answer_cache={}
    def score(row,mode):
        # Text and speech do not change with recording, so reuse their exact score.
        cachekey=(row['question_id'],row['concept'],mode)
        if mode in ('text','speech') and cachekey in answer_cache:return answer_cache[cachekey]
        if mode=='text':
            content=[{'type':'text','text':f"The animal is a {row['concept']}.\n"+row['question']}]; audio=None
        else:
            path=row['speech_path'] if mode=='speech' else row['audio_path']
            content=[{'type':'audio','audio_url':path},{'type':'text','text':row['question']}]
            if path not in wave_cache:wave_cache[path]=librosa.load(path,sr=p.feature_extractor.sampling_rate)[0]
            audio=np.zeros_like(wave_cache[path]) if mode=='silence' else wave_cache[path]
        prompt=SYSTEM.sub('',p.apply_chat_template([{'role':'user','content':content}],add_generation_prompt=True,tokenize=False),count=1)
        kw=dict(text=prompt,return_tensors='pt',padding=True)
        if audio is not None:kw.update(audio=[audio],sampling_rate=p.feature_extractor.sampling_rate)
        inputs=p(**kw).to('cuda:0')
        with torch.inference_mode(): logits=model(**inputs,use_cache=False).logits[0,-1].float()
        vals=logits[ids].cpu().tolist();top=torch.topk(logits,5)
        result=dict(pred='ABC'[int(np.argmax(vals))],choice_logits=vals,
                    greedy_token=tok.decode([int(top.indices[0])]),
                    top_tokens=[tok.decode([int(i)]) for i in top.indices],input_tokens=int(inputs['input_ids'].shape[1]))
        if mode in ('text','speech'):answer_cache[cachekey]=result
        return result
    # Run every question for all concepts in text first; preserve failed controls.
    for row in rows:
        if row['clip_number']==0: score(row,'text')
    text_controls={f'{qid}_{c}':answer_cache[(qid,c,'text')] for qid in [q['qid'] for q in questions] for c in CONCEPTS}
    (ROOT/'text_controls.json').write_text(json.dumps(text_controls,indent=2)+'\n')
    for q in questions:
        print(q['qid'],'text',[(c,text_controls[f"{q['qid']}_{c}"]['pred'],q['gold_by_concept'][c]) for c in CONCEPTS],flush=True)
    with (ROOT/'predictions.jsonl').open('w') as out:
        for row in rows:
            results={mode:score(row,mode) for mode in ('text','speech','sound','silence')}
            out.write(json.dumps({'sample_id':row['sample_id'],'results':results})+'\n');out.flush()
            print(row['sample_id'],{k:v['pred'] for k,v in results.items()},'gold',row['gold'],flush=True)
    meta=dict(model='Qwen/Qwen2-Audio-7B-Instruct',revision=MODEL.name,seed=SEED,
              torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0),
              dtype='bfloat16',scoring='A/B/C single-token restricted logit argmax',
              peak_allocated_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=round(time.monotonic()-start,1))
    (ROOT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta),flush=True)

if __name__=='__main__':main()

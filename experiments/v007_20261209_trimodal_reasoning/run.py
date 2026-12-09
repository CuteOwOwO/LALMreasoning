#!/usr/bin/env python3
"""Complete greedy answers for recognition / existing SAKURA reasoning.

Resumes per-example records; no scoring by forced first-token ranking.
"""
import argparse, hashlib, json, os, re, socket, subprocess, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'v006_20261209_trimodal_geometry'
MODEL=Path('/mnt/local/i_Angus/hf-mai/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a')
CLASSES=['cat','cow','crow','dog','frog','hen','pig','rooster','sheep']
ANCHOR='Input complete.'
PREAMBLE='The input identifies one target animal. It may be named in words or making a natural animal sound. Use that target animal to answer the question. '
FORMAT=' Answer using only one option letter in parentheses.'

def parse_answer(text,letters):
    # Prefer explicit final-answer lines; otherwise require a single option marker.
    final=re.findall(r'(?:final(?: answer)?|answer)\s*[:=]\s*\(?([a-i])\)?\b',text,re.I)
    if final and final[-1].lower() in letters:return final[-1].lower()
    groups=re.findall(r'\(([a-i])\)|(?:^|\n)\s*([a-i])[.)](?=\s|$)',text,re.I)
    marks=[(a or b).lower() for a,b in groups]
    if marks:
        return marks[0] if len(set(marks))==1 and marks[0] in letters else None
    match=re.fullmatch(r'\s*([a-i])[.)]?\s*',text,re.I)
    if match and match[1].lower() in letters:return match[1].lower()
    return None

def main(limit=0):
    import librosa,torch,transformers
    from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration
    rows=list(map(json.loads,(PARENT/'manifest.jsonl').read_text().splitlines()))
    if limit:rows=rows[:limit]
    # Data does not change; record source manifest integrity before inference.
    digest=hashlib.sha256((PARENT/'manifest.jsonl').read_bytes()).hexdigest()
    outdir=ROOT/'records';outdir.mkdir(exist_ok=True)
    free,total=torch.cuda.mem_get_info(0)
    assert free>19.2*1024**3,f'GPU too busy: {free/1024**3:.1f} GiB free'
    torch.cuda.set_per_process_memory_fraction(18.5*1024**3/total,0)
    p=AutoProcessor.from_pretrained(MODEL,local_files_only=True);tok=p.tokenizer
    model=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
              attn_implementation='sdpa',local_files_only=True).to('cuda:0').eval()
    model.requires_grad_(False)
    model.generation_config.do_sample=False
    model.generation_config.temperature=None;model.generation_config.top_p=None;model.generation_config.top_k=None
    wavecache={};generation_cache={}
    meta=dict(status='running',host=socket.gethostname(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
              model='Qwen/Qwen2-Audio-7B-Instruct',revision=MODEL.name,torch=torch.__version__,
              transformers=transformers.__version__,seed=20261209,max_new_tokens=64,do_sample=False,
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),manifest_sha256=digest,
              prompts=dict(preamble=PREAMBLE,format=FORMAT,anchor=ANCHOR),started_unix=time.time())
    (ROOT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    start=time.monotonic()
    def generate(row,question,text_override=None):
        mode='text' if text_override is not None else row['modality']
        txt=row['text'] if text_override is None else text_override
        cachekey=(mode,txt if mode=='text' else row['waveform_path'],question)
        if cachekey in generation_cache:
            return dict(generation_cache[cachekey],cache_reused=True)
        query=ANCHOR+' '+PREAMBLE+question+FORMAT
        if mode=='text':content=[{'type':'text','text':txt+'\n'+query}];wave=None
        else:
            path=row['waveform_path']
            content=[{'type':'audio','audio_url':'input.wav'},{'type':'text','text':'\n'+query}]
            if path not in wavecache:wavecache[path]=librosa.load(path,sr=p.feature_extractor.sampling_rate)[0]
            wave=wavecache[path]
        raw=p.apply_chat_template([{'role':'user','content':content}],add_generation_prompt=True,tokenize=False)
        raw=re.sub(r'\A<\|im_start\|>system\n.*?<\|im_end\|>\n','',raw,count=1,flags=re.S)
        prefix=raw[:raw.index(ANCHOR)+len(ANCHOR)]
        base=dict(return_tensors='pt',padding=True)
        if wave is not None:base.update(audio=[wave],sampling_rate=p.feature_extractor.sampling_rate)
        inputs=p(text=raw,**base).to('cuda:0')
        prefix_ids=p(text=prefix,**base)['input_ids'][0]
        assert inputs['input_ids'][0,:len(prefix_ids)].cpu().tolist()==prefix_ids.tolist(),'Question changed pre-question prefix'
        t=time.monotonic()
        with torch.inference_mode():result=model.generate(**inputs,max_new_tokens=64,use_cache=True,do_sample=False)
        generated=result[0,inputs['input_ids'].shape[1]:].tolist()
        response=tok.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        entry=dict(response=response,output_token_ids=generated,output_tokens=len(generated),
                   input_tokens=int(inputs['input_ids'].shape[1]),prefix_tokens=len(prefix_ids),
                   hit_token_limit=len(generated)==64,seconds=round(time.monotonic()-t,4),cache_reused=False)
        generation_cache[cachekey]=entry
        return entry
    recognition_question='Which animal is represented by the input? '+ ' '.join(f'({chr(97+i)}) {c}' for i,c in enumerate(CLASSES))
    for n,row in enumerate(rows):
        dst=outdir/(row['sample_id']+'.json')
        if dst.exists():continue
        rec=generate(row,recognition_question)
        rec['prediction']=parse_answer(rec['response'],'abcdefghi')
        rec['gold']=chr(97+CLASSES.index(row['concept']))
        rec['correct']=rec['prediction']==rec['gold']
        q=row['sakura_multi_instruction']
        options=re.findall(r'\(([a-i])\)',q.lower())
        assert len(set(options))>=2,(row['sample_id'],q)
        gold=re.search(r'\(([a-i])\)',row['sakura_multi_answer'].lower())[1]
        direct=generate(row,q)
        direct.update(prediction=parse_answer(direct['response'],options),gold=gold)
        direct['correct']=direct['prediction']==gold
        # Recode only the model's own predicted animal; never use gold to fill it.
        if rec['prediction'] is not None:
            inferred=CLASSES[ord(rec['prediction'])-97]
            replacement=re.sub(r'\b'+re.escape(row['concept'])+r'\b',inferred,row['text'])
            recoded=generate(row,q,text_override=replacement)
            recoded.update(prediction=parse_answer(recoded['response'],options),gold=gold,
                           inferred_concept=inferred,text=replacement)
            recoded['correct']=recoded['prediction']==gold
        else:recoded=dict(prediction=None,gold=gold,correct=False,reason='recognition_unparsed')
        entry=dict(sample_id=row['sample_id'],pair_id=row['pair_id'],concept=row['concept'],
                   split=row['split'],modality=row['modality'],text=row['text'],question=q,
                   recognition=rec,direct_reasoning=direct,self_recoded_reasoning=recoded)
        tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(entry,ensure_ascii=False)+'\n');os.replace(tmp,dst)
        if n%9==0:print(n+1,'/',len(rows),row['sample_id'],'recognition',rec['correct'],'direct',direct['correct'],'recode',recoded['correct'],flush=True)
    entries=[json.loads((outdir/(r['sample_id']+'.json')).read_text()) for r in rows]
    (ROOT/'predictions.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in entries))
    meta.update(status='complete' if len(rows)==972 else 'limited_run',count=len(entries),
                elapsed_seconds=round(time.monotonic()-start,1),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (ROOT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=0)
    main(ap.parse_args().limit)

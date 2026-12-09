#!/usr/bin/env python3
import hashlib,importlib.util,json,os,re,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
V6=ROOT.parent/'v006_20261209_trimodal_geometry';V7=ROOT.parent/'v007_20261209_trimodal_reasoning';V8=ROOT.parent/'v008_20261209_matched_audio_length'
spec=importlib.util.spec_from_file_location('v007_frozen',V7/'run.py');v7=importlib.util.module_from_spec(spec);spec.loader.exec_module(v7)
assert hashlib.sha256((V7/'run.py').read_bytes()).hexdigest()=='b4fa14e7eb91ca00f307c9a6abce38f041905c20e1572be89fcae3f998da6f06'

def rotate(q,gold,k):
    positions=list(re.finditer(r'\(([a-d])\)',q))
    assert [p[1] for p in positions]==list('abcd'),q
    choices=[q[p.end():positions[i+1].start() if i+1<4 else len(q)].strip() for i,p in enumerate(positions)]
    new=choices[k:]+choices[:k]
    stem=q[:positions[0].start()].rstrip()
    question=stem+' '+' '.join(f'({chr(97+i)}) {c}' for i,c in enumerate(new))
    newgold=chr(97+(ord(gold)-97-k)%4)
    assert new[ord(newgold)-97]==choices[ord(gold)-97]
    return question,newgold,choices,new

def build():
    if (ROOT/'manifest.jsonl').exists():return list(map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines()))
    rows=[r for r in map(json.loads,(V6/'manifest.jsonl').read_text().splitlines()) if r['split']=='test']
    padded={r['sample_id']:r for r in map(json.loads,(V8/'manifest.jsonl').read_text().splitlines())}
    old={r['sample_id']:r for r in map(json.loads,(V7/'predictions.jsonl').read_text().splitlines())}
    recognition='Which animal is represented by the input? '+' '.join(f'({chr(97+i)}) {c}' for i,c in enumerate(v7.CLASSES))
    cases=[]
    for row in rows:
        gold=re.search(r'\(([a-d])\)',row['sakura_multi_answer'])[1]
        for k in range(4):
            q,g,original,options=rotate(row['sakura_multi_instruction'],gold,k)
            if k==0:q=row['sakura_multi_instruction']
            cases.append(dict(row,case_id=row['sample_id']+f'_rot{k}',variant=f'rot{k}',task='reasoning',rotation=k,
                              question=q,gold=g,original_options=original,options=options,letters='abcd',
                              copied_result=old[row['sample_id']]['direct_reasoning'] if k==0 else None))
        for task,q,g,key,letters in [('reasoning',row['sakura_multi_instruction'],gold,'direct_reasoning','abcd'),
                                     ('recognition',recognition,chr(97+v7.CLASSES.index(row['concept'])),'recognition','abcdefghi')]:
            cases.append(dict(padded[row['sample_id']],case_id=row['sample_id']+'_padded_'+task,variant='padded',task=task,
                              question=q,gold=g,letters=letters,copied_result=old[row['sample_id']][key] if row['modality']=='text' else None))
    assert len(cases)==972
    (ROOT/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in cases))
    return cases

def main():
    import torch,librosa,transformers
    from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration
    cases=build();directory=ROOT/'records';directory.mkdir(exist_ok=True)
    # First save exact unchanged conditions, including their provenance.
    for case in cases:
        path=directory/(case['case_id']+'.json')
        if case['copied_result'] is not None and not path.exists():
            r=case['copied_result'];assert v7.parse_answer(r['response'],case['letters'])==r['prediction']
            result=dict(case_id=case['case_id'],sample_id=case['sample_id'],pair_id=case['pair_id'],concept=case['concept'],
                        modality=case['modality'],variant=case['variant'],task=case['task'],gold=case['gold'],
                        prediction=r['prediction'],correct=r['prediction']==case['gold'],response=r['response'],
                        output_token_ids=r['output_token_ids'],hit_token_limit=r['hit_token_limit'],copied_from_v007=True)
            path.write_text(json.dumps(result)+'\n')
    free,total=torch.cuda.mem_get_info(0);assert free>19.2*1024**3,'GPU too busy'
    torch.cuda.set_per_process_memory_fraction(18.5*1024**3/total,0)
    p=AutoProcessor.from_pretrained(v7.MODEL,local_files_only=True)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(v7.MODEL,dtype=torch.bfloat16,
           attn_implementation='sdpa',local_files_only=True).to('cuda:0').eval();model.requires_grad_(False)
    model.generation_config.do_sample=False;model.generation_config.temperature=None;model.generation_config.top_p=None;model.generation_config.top_k=None
    meta=dict(status='running',model='Qwen/Qwen2-Audio-7B-Instruct',revision=v7.MODEL.name,
              torch=torch.__version__,transformers=transformers.__version__,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              max_new_tokens=64,do_sample=False,selection='all four rotations, original fixed test; no selection by outcomes')
    (ROOT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');start=time.monotonic();cache={}
    for n,case in enumerate(cases):
        path=directory/(case['case_id']+'.json')
        if path.exists():continue
        query=v7.ANCHOR+' '+v7.PREAMBLE+case['question']+v7.FORMAT
        if case['modality']=='text':content=[{'type':'text','text':case['text']+'\n'+query}];wave=None
        else:
            content=[{'type':'audio','audio_url':'input.wav'},{'type':'text','text':'\n'+query}]
            wavepath=case['waveform_path']
            if wavepath not in cache:cache[wavepath]=librosa.load(wavepath,sr=p.feature_extractor.sampling_rate)[0]
            wave=cache[wavepath]
        raw=p.apply_chat_template([{'role':'user','content':content}],add_generation_prompt=True,tokenize=False)
        raw=re.sub(r'\A<\|im_start\|>system\n.*?<\|im_end\|>\n','',raw,count=1,flags=re.S)
        kw=dict(text=raw,return_tensors='pt',padding=True)
        if wave is not None:kw.update(audio=[wave],sampling_rate=p.feature_extractor.sampling_rate)
        inputs=p(**kw).to('cuda:0')
        with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=64,use_cache=True,do_sample=False)
        ids=out[0,inputs['input_ids'].shape[1]:].tolist()
        response=p.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        pred=v7.parse_answer(response,case['letters'])
        entry=dict(case_id=case['case_id'],sample_id=case['sample_id'],pair_id=case['pair_id'],concept=case['concept'],
                   modality=case['modality'],variant=case['variant'],task=case['task'],gold=case['gold'],
                   prediction=pred,correct=pred==case['gold'],response=response,output_token_ids=ids,
                   input_tokens=int(inputs['input_ids'].shape[1]),hit_token_limit=len(ids)==64,copied_from_v007=False)
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(entry)+'\n');os.replace(tmp,path)
        if n%12==1:print(n+1,'/',len(cases),case['case_id'],entry['correct'],flush=True)
    entries=[json.loads((directory/(c['case_id']+'.json')).read_text()) for c in cases]
    (ROOT/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in entries))
    meta.update(status='complete',count=len(entries),elapsed_seconds=round(time.monotonic()-start,1),
                peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (ROOT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta,flush=True)

if __name__=='__main__':main()

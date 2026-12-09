#!/usr/bin/env python3
"""New second-stage prompts; immutable source recognition and direct outputs."""
import hashlib,importlib.util,json,os,re,socket,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
V7=ROOT.parent/'v007_20261209_trimodal_reasoning'
V12=ROOT.parent/'v012_20261209_modality_neutral_questions'
CONDITIONS=['direct','self_text','audio_self','audio_generic','audio_rotated']
GENERIC='The target animal is an animal.'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):return list(map(json.loads,Path(p).read_text().splitlines()))
def save(p,obj):
    p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(tmp,p)
spec=importlib.util.spec_from_file_location('v7_frozen',V7/'run.py');v7=importlib.util.module_from_spec(spec);spec.loader.exec_module(v7)
assert sha(V7/'run.py')=='b4fa14e7eb91ca00f307c9a6abce38f041905c20e1572be89fcae3f998da6f06'
def prepare():
    path=ROOT/'manifest.jsonl'
    if path.exists():return rows(path)
    recognition={r['sample_id']:r['recognition'] for r in rows(V7/'predictions.jsonl')}
    base=[r for r in rows(V12/'manifest.jsonl') if r['modality'] in ['sound','tts']];assert len(base)==432
    records=[]
    for row in base:
        rec=recognition[row['sample_id']];pred=rec['prediction']
        assert v7.parse_answer(rec['response'],'abcdefghi')==pred
        name=v7.CLASSES[ord(pred)-97] if pred is not None else None
        rotated=v7.CLASSES[(ord(pred)-97+1)%len(v7.CLASSES)] if pred is not None else None
        for condition in CONDITIONS:
            text=GENERIC if condition=='audio_generic' or name is None else f'The target animal is a {rotated if condition=="audio_rotated" else name}.'
            if condition=='direct':text=''
            records.append(dict(row,case_id=row['case_id']+'_'+condition,condition=condition,
                attach_audio=condition!='self_text',stage2_text=text,inferred_concept=name,rotated_concept=rotated,
                stage1_prediction=pred,stage1_response=rec['response'],stage1_correct=rec['correct'],
                stage1_output_token_ids=rec['output_token_ids'],stage1_input_tokens=rec['input_tokens'],
                stage1_seconds=rec['seconds'],stage1_source=str(V7/'records'/(row['sample_id']+'.json')),
                copied_result=None))
    assert len(records)==2160
    path.write_text(''.join(json.dumps(r)+'\n' for r in records));return records

def main():
    import torch,transformers,librosa
    from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration
    assert not (ROOT/'metadata.json').exists(),'Fresh execution only; do not overwrite prior attempt'
    cases=prepare();gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2'
    free,total=torch.cuda.mem_get_info(0);assert free>19.2*1024**3,f'GPU busy: {free/1024**3:.2f} GiB free'
    torch.cuda.set_per_process_memory_fraction(18.5*1024**3/total,0)
    meta=dict(status='loading',host=socket.gethostname(),model='Qwen/Qwen2-Audio-7B-Instruct',revision=v7.MODEL.name,
        torch=torch.__version__,transformers=transformers.__version__,script_sha256=sha(__file__),seed=20261209,
        gpu_snapshot=gpu,gpu_processes=processes,cuda_visible_devices='2',max_new_tokens=64,do_sample=False,
        stage1='reuse v007 same nine-choice recognition; no gold correction',source_hashes={str(p):sha(p) for p in [V7/'run.py',V7/'predictions.jsonl',V12/'manifest.jsonl',V12/'predictions.jsonl',ROOT/'manifest.jsonl',v7.MODEL/'config.json']})
    save(ROOT/'metadata.json',meta);start=time.monotonic()
    p=AutoProcessor.from_pretrained(v7.MODEL,local_files_only=True)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(v7.MODEL,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda:0').eval();model.requires_grad_(False)
    model.generation_config.do_sample=False;model.generation_config.temperature=None;model.generation_config.top_p=None;model.generation_config.top_k=None
    waves={};cache={};n_generated=0
    def generate(payload,question,letters):
        # Only these observable fields reach the model; gold/evaluation concept never does.
        audio=payload['waveform_path'] if payload['attach_audio'] else None;text=payload['stage2_text']
        key=(audio,text,question);cached=cache.get(key)
        if cached is not None:return dict(cached,cache_reused=True,cache_origin=cached['generated_key'])
        query=v7.ANCHOR+' '+v7.PREAMBLE+question+v7.FORMAT
        content=[{'type':'audio','audio_url':'input.wav'},{'type':'text','text':'\n'+(text+'\n' if text else '')+query}] if audio else [{'type':'text','text':text+'\n'+query}]
        raw=p.apply_chat_template([{'role':'user','content':content}],add_generation_prompt=True,tokenize=False)
        raw=re.sub(r'\A<\|im_start\|>system\n.*?<\|im_end\|>\n','',raw,count=1,flags=re.S)
        kw=dict(text=raw,return_tensors='pt',padding=True)
        if audio:
            if audio not in waves:waves[audio]=librosa.load(audio,sr=p.feature_extractor.sampling_rate)[0]
            kw.update(audio=[waves[audio]],sampling_rate=p.feature_extractor.sampling_rate)
        inputs=p(**kw).to('cuda:0');t=time.monotonic()
        with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=64,use_cache=True,do_sample=False)
        ids=out[0,inputs['input_ids'].shape[1]:].tolist();response=p.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        result=dict(response=response,prediction=v7.parse_answer(response,letters),output_token_ids=ids,input_tokens=int(inputs['input_ids'].shape[1]),hit_token_limit=len(ids)==64,
            seconds=round(time.monotonic()-t,4),rendered_prompt_sha256=hashlib.sha256(raw.encode()).hexdigest(),generated_key=hashlib.sha256(json.dumps(key).encode()).hexdigest(),cache_reused=False)
        cache[key]=result;return result
    old={r['case_id']:r for r in rows(V12/'predictions.jsonl')};oldrec={r['sample_id']:r['recognition'] for r in rows(V7/'predictions.jsonl')}
    recognition='Which animal is represented by the input? '+' '.join(f'({chr(97+i)}) {c}' for i,c in enumerate(v7.CLASSES))
    parity=[]
    for case in cases:
        if case['condition']!='direct' or case['item']!=30 or case['variant']!='rot0':continue
        payload=dict(waveform_path=case['waveform_path'],attach_audio=True,stage2_text='')
        for task,q,letters,source in [('recognition',recognition,'abcdefghi',oldrec[case['sample_id']]),('reasoning',case['question'],'abcd',old[case['sample_id']+'_'+case['variant']])]:
            r=generate(payload,q,letters);gold=source['gold']
            parity.append(dict(sample_id=case['sample_id'],task=task,response=r['response'],output_token_ids=r['output_token_ids'],old_response=source['response'],prediction=r['prediction'],gold=gold,
                response_equal=r['response']==source['response'],correctness_equal=(r['prediction']==gold)==source['correct']))
    assert len(parity)==36
    save(ROOT/'parity_audit.json',parity)
    assert all(r['correctness_equal'] for r in parity),'Baseline correctness changed; investigate before proceeding'
    meta.update(status='running',parity_correctness_mismatches=sum(not r['correctness_equal'] for r in parity),parity_response_mismatches=sum(not r['response_equal'] for r in parity));save(ROOT/'metadata.json',meta)
    predictions=[]
    for n,case in enumerate(cases):
        if case['condition']=='direct':
            r=dict(old[case['sample_id']+'_'+case['variant']],copied_from_v012=True,cache_reused=False)
        else:
            payload={k:case[k] for k in ['waveform_path','attach_audio','stage2_text']}
            r=generate(payload,case['question'],'abcd');n_generated+=not r['cache_reused'];r['copied_from_v012']=False
        result=dict(r,case_id=case['case_id'],sample_id=case['sample_id'],pair_id=case['pair_id'],concept=case['concept'],modality=case['modality'],variant=case['variant'],condition=case['condition'],gold=case['gold'],
            correct=r['prediction']==case['gold'],stage1_correct=case['stage1_correct'],inferred_concept=case['inferred_concept'],rotated_concept=case['rotated_concept'],stage2_text=case['stage2_text'],attach_audio=case['attach_audio'],
            stage1_source=case['stage1_source'],stage1_output_tokens=len(case['stage1_output_token_ids']),stage1_input_tokens=case['stage1_input_tokens'])
        assert v7.parse_answer(result['response'],'abcd')==result['prediction']
        save(ROOT/'records'/(case['case_id']+'.json'),result);predictions.append(result)
        if n%40==0:print(n+1,'/',len(cases),case['condition'],case['sample_id'],result['correct'],flush=True)
    (ROOT/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in predictions))
    meta.update(status='complete',count=len(predictions),new_generation_count_excluding_parity=n_generated,parity_generations=36,elapsed_seconds=round(time.monotonic()-start,1),peak_allocated_bytes=torch.cuda.max_memory_allocated());save(ROOT/'metadata.json',meta);print(json.dumps(meta),flush=True)
if __name__=='__main__':main()

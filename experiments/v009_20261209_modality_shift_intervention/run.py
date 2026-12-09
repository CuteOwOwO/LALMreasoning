#!/usr/bin/env python3
import hashlib,importlib.util,json,os,re,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
V6=ROOT.parent/'v006_20261209_trimodal_geometry'
V7=ROOT.parent/'v007_20261209_trimodal_reasoning'
spec=importlib.util.spec_from_file_location('frozen_v007',V7/'run.py');v7=importlib.util.module_from_spec(spec);spec.loader.exec_module(v7)
assert hashlib.sha256((V7/'run.py').read_bytes()).hexdigest()=='b4fa14e7eb91ca00f307c9a6abce38f041905c20e1572be89fcae3f998da6f06'
LAYER=8

def main():
    import torch,transformers,librosa
    from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration
    rows=[r for r in map(json.loads,(V6/'manifest.jsonl').read_text().splitlines()) if r['modality']!='text' and r['split'] in ['validation','test']]
    original={r['sample_id']:r for r in map(json.loads,(V7/'predictions.jsonl').read_text().splitlines())}
    means=np.load(V6/'analysis/training_modality_means.npy')
    directions={};randoms={}
    for mode,mi in [('sound',0),('tts',2)]:
        d=means[LAYER,1,1]-means[LAYER,1,mi];directions[mode]=d
        randoms[mode]=[]
        for seed in [202612091,202612092,202612093]:
            r=np.random.default_rng(seed).normal(size=d.shape).astype(np.float32)
            randoms[mode].append(r/np.linalg.norm(r)*np.linalg.norm(d))
    np.savez(ROOT/'directions.npz',sound=directions['sound'],tts=directions['tts'],
             sound_random=np.stack(randoms['sound']),tts_random=np.stack(randoms['tts']))
    free,total=torch.cuda.mem_get_info(0);assert free>19.2*1024**3,'GPU busy'
    torch.cuda.set_per_process_memory_fraction(18.5*1024**3/total,0)
    p=AutoProcessor.from_pretrained(v7.MODEL,local_files_only=True)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(v7.MODEL,dtype=torch.bfloat16,
              attn_implementation='sdpa',local_files_only=True).to('cuda:0').eval()
    model.requires_grad_(False)
    model.generation_config.do_sample=False;model.generation_config.temperature=None
    model.generation_config.top_p=None;model.generation_config.top_k=None
    block=model.language_model.model.layers[LAYER-1]
    outdir=ROOT/'records';outdir.mkdir(exist_ok=True);wavecache={}
    recognition='Which animal is represented by the input? '+' '.join(f'({chr(97+i)}) {c}' for i,c in enumerate(v7.CLASSES))
    meta=dict(status='running',layer=LAYER,seed=20261209,source='training-only modality content means',
              model='Qwen/Qwen2-Audio-7B-Instruct',revision=v7.MODEL.name,
              torch=torch.__version__,transformers=transformers.__version__,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              alpha_grid=[.25,.5,1.],selection='maximum alpha preserving validation recognition within 2pp; no reasoning-label selection')
    (ROOT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');start=time.monotonic()
    def generate(row,condition,alpha,direction,task):
        path=outdir/(row['sample_id']+'_'+condition+'_'+task+'.json')
        if path.exists():return json.loads(path.read_text())
        q=recognition if task=='recognition' else row['sakura_multi_instruction']
        letters='abcdefghi' if task=='recognition' else re.findall(r'\(([a-i])\)',q.lower())
        gold=chr(97+v7.CLASSES.index(row['concept'])) if task=='recognition' else re.search(r'\(([a-i])\)',row['sakura_multi_answer'].lower())[1]
        content=[{'type':'audio','audio_url':'input.wav'},
                 {'type':'text','text':'\n'+v7.ANCHOR+' '+v7.PREAMBLE+q+v7.FORMAT}]
        raw=p.apply_chat_template([{'role':'user','content':content}],add_generation_prompt=True,tokenize=False)
        raw=re.sub(r'\A<\|im_start\|>system\n.*?<\|im_end\|>\n','',raw,count=1,flags=re.S)
        wavepath=row['waveform_path']
        if wavepath not in wavecache:wavecache[wavepath]=librosa.load(wavepath,sr=p.feature_extractor.sampling_rate)[0]
        inputs=p(text=raw,audio=[wavecache[wavepath]],sampling_rate=p.feature_extractor.sampling_rate,return_tensors='pt',padding=True).to('cuda:0')
        positions=torch.where(inputs['input_ids'][0]==model.config.audio_token_index)[0]
        assert len(positions)>0
        delta=torch.as_tensor(direction*alpha,device='cuda:0',dtype=torch.bfloat16)
        calls=[0]
        def patch(m,args,out):
            h=out[0] if isinstance(out,tuple) else out
            if h.shape[1]!=inputs['input_ids'].shape[1]:return out
            h=h.clone();h[0,positions,:]=h[0,positions,:]+delta
            calls[0]+=1
            return (h,*out[1:]) if isinstance(out,tuple) else h
        handle=block.register_forward_hook(patch)
        t=time.monotonic()
        try:
            with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=64,use_cache=True,do_sample=False)
        finally:handle.remove()
        assert calls[0]==1,calls
        tokens=output[0,inputs['input_ids'].shape[1]:].tolist()
        response=p.tokenizer.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        pred=v7.parse_answer(response,letters)
        entry=dict(sample_id=row['sample_id'],pair_id=row['pair_id'],concept=row['concept'],split=row['split'],modality=row['modality'],
                   condition=condition,alpha=alpha,task=task,response=response,prediction=pred,gold=gold,correct=pred==gold,
                   generated_tokens=tokens,hit_token_limit=len(tokens)==64,patched_positions=len(positions),seconds=round(time.monotonic()-t,3))
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(entry)+'\n');os.replace(temp,path)
        return entry
    val=[r for r in rows if r['split']=='validation'];test=[r for r in rows if r['split']=='test']
    validation=[]
    for i,row in enumerate(val):
        for alpha,name in [(0.,'baseline'),(.25,'shift025'),(.5,'shift050'),(1.,'shift100')]:
            validation.append(generate(row,name,alpha,directions[row['modality']],'recognition'))
        if i%9==0:print('validation',i+1,'/',len(val),flush=True)
    # Verify same-pipeline baseline before interpreting any intervention.
    vb=[r for r in validation if r['condition']=='baseline']
    mismatches=sum(r['correct']!=original[r['sample_id']]['recognition']['correct'] for r in vb)
    assert mismatches/len(vb)<=.02,('Baseline parity failed',mismatches,len(vb))
    selection={}
    for mode in ['sound','tts']:
        baseline=np.mean([r['correct'] for r in vb if r['modality']==mode])
        valid=[];rates={}
        for alpha,name in [(.25,'shift025'),(.5,'shift050'),(1.,'shift100')]:
            rate=float(np.mean([r['correct'] for r in validation if r['modality']==mode and r['condition']==name]));rates[str(alpha)]=rate
            if rate>=baseline-.02:valid.append(alpha)
        selection[mode]=dict(baseline_accuracy=float(baseline),validation_rates=rates,selected_alpha=max(valid) if valid else None)
    (ROOT/'selection.json').write_text(json.dumps(selection,indent=2)+'\n');print('SELECTION',selection,flush=True)
    testresults=[]
    for i,row in enumerate(test):
        mode=row['modality'];alpha=selection[mode]['selected_alpha']
        conditions=[('baseline',0.,directions[mode])]
        if alpha is not None:
            conditions.append(('selected_shift',alpha,directions[mode]))
            conditions += [(f'random{j+1}',alpha,d) for j,d in enumerate(randoms[mode])]
        for name,strength,direction in conditions:
            for task in ['recognition','reasoning']:testresults.append(generate(row,name,strength,direction,task))
        if i%9==0:print('test',i+1,'/',len(test),flush=True)
    (ROOT/'validation.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in validation))
    (ROOT/'test.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in testresults))
    meta.update(status='complete',validation_records=len(validation),test_records=len(testresults),selection=selection,
                baseline_validation_correctness_mismatches=mismatches,elapsed_seconds=round(time.monotonic()-start,1),
                peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (ROOT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta,flush=True)

if __name__=='__main__':main()

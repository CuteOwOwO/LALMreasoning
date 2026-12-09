#!/usr/bin/env python3
"""Frozen second-checkpoint replication; no parameter training."""
import hashlib,importlib.util,json,os,socket,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
V6=ROOT.parent/'v006_20261209_trimodal_geometry'
V7=ROOT.parent/'v007_20261209_trimodal_reasoning'
V12=ROOT.parent/'v012_20261209_modality_neutral_questions'
MODEL=Path('/mnt/local/i_Angus/audio_model_setup/models/audio-flamingo-3-hf')
ASSETS=Path('/mnt/local/i_Angus/lalm_reasoning/v013')
REV='7d4bae64ee29878af6504ae6f6bb3e40492838ad'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2,default=lambda x:sorted(x) if isinstance(x,set) else str(x))+'\n');os.replace(tmp,p)
def rows(p):return list(map(json.loads,Path(p).read_text().splitlines()))
spec=importlib.util.spec_from_file_location('v007_parser',V7/'run.py');v7=importlib.util.module_from_spec(spec);spec.loader.exec_module(v7)
assert sha(V7/'run.py')=='b4fa14e7eb91ca00f307c9a6abce38f041905c20e1572be89fcae3f998da6f06'

def main():
    import numpy as np,librosa,torch,transformers
    from transformers import AutoProcessor,AudioFlamingo3ForConditionalGeneration
    assert not (ROOT/'metadata.json').exists(),'Fresh run only; do not overwrite completed outputs'
    source=rows(V6/'manifest.jsonl');(ROOT/'manifest.jsonl').write_bytes((V6/'manifest.jsonl').read_bytes())
    (ROOT/'records').mkdir(exist_ok=True);(ASSETS/'features').mkdir(parents=True,exist_ok=True)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],text=True)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='2'
    free,total=torch.cuda.mem_get_info(0);assert free>19.2*1024**3,'GPU too busy'
    torch.cuda.set_per_process_memory_fraction(18.5*1024**3/total,0)
    meta=dict(status='loading',model='nvidia/audio-flamingo-3-hf',revision_from_local_manifest=REV,model_path=str(MODEL),host=socket.gethostname(),gpu_info=gpu,cuda_visible_devices='2',torch=torch.__version__,transformers=transformers.__version__,dtype='bfloat16',script_sha256=sha(__file__),manifest_sha256=sha(V6/'manifest.jsonl'),checkpoint_config_sha256=sha(MODEL/'config.json'),native_system_prompt=True,seed=20261209,max_new_tokens=64)
    save(ROOT/'metadata.json',meta);start=time.monotonic()
    processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model,info=AudioFlamingo3ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True,output_loading_info=True)
    save(ROOT/'loading_info.json',info)
    assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
    model=model.to('cuda:0').eval();model.requires_grad_(False)
    model.generation_config.do_sample=False;model.generation_config.temperature=None;model.generation_config.top_p=None;model.generation_config.top_k=None
    core=model.model.language_model;tok=processor.tokenizer;rate=processor.feature_extractor.sampling_rate;cache={}
    meta.update(status='smoke',hidden_size=core.embed_tokens.embedding_dim,layers=['merged_input']+[f'block_{i}' for i in range(1,len(core.layers)+1)]+['final_norm'],views=['anchor','content_mean']);save(ROOT/'metadata.json',meta)
    def inputs(row,question=None):
        query=v7.ANCHOR if question is None else v7.ANCHOR+' '+v7.PREAMBLE+question+v7.FORMAT
        content=[{'type':'text','text':row['text']+'\n'+query}] if row['modality']=='text' else [{'type':'audio','audio_url':'input.wav'},{'type':'text','text':'\n'+query}]
        raw=processor.apply_chat_template([{'role':'user','content':content}],add_generation_prompt=question is not None,tokenize=False)
        if question is None:raw=raw[:raw.index(v7.ANCHOR)+len(v7.ANCHOR)]
        kw=dict(text=raw,return_tensors='pt');duration=0.
        if row['modality']!='text':
            path=row['waveform_path']
            if path not in cache:cache[path]=librosa.load(path,sr=rate)[0]
            wave=cache[path];duration=len(wave)/rate
            kw.update(audio=[wave],sampling_rate=rate)
        batch=processor(**kw).to('cuda:0')
        for k,v in batch.items():
            if torch.is_floating_point(v):batch[k]=v.to(torch.bfloat16)
        if row['modality']!='text':
            assert 'input_features' in batch and batch['input_features'].abs().sum()>0
            assert (batch['input_ids']==model.config.audio_token_id).any()
        return raw,batch,duration
    recognition='Which animal is represented by the input? '+' '.join(f'({chr(97+i)}) {c}' for i,c in enumerate(v7.CLASSES))
    def generate(case):
        raw,batch,_=inputs(case,case['question'])
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):out=model.generate(**batch,max_new_tokens=64,use_cache=True,do_sample=False)
        ids=out[0,batch['input_ids'].shape[1]:].tolist();response=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False);pred=v7.parse_answer(response,case['letters'])
        return dict(case_id=case['case_id'],sample_id=case['sample_id'],pair_id=case['pair_id'],concept=case['concept'],modality=case['modality'],variant=case['variant'],task=case['task'],gold=case['gold'],prediction=pred,correct=pred==case['gold'],response=response,output_token_ids=ids,input_tokens=int(batch['input_ids'].shape[1]),hit_token_limit=len(ids)==64)
    # Pre-execution amendment: one training pair per concept, to avoid a cat-only smoke gate.
    smoke=[]
    for row in source:
        if row['item']!=0:continue
        c=dict(row,case_id=row['sample_id']+'_smoke',question=recognition,letters='abcdefghi',gold=chr(97+row['concept_id']),variant='smoke',task='recognition')
        result=generate(c);smoke.append(result);print('smoke',result['sample_id'],result['correct'],repr(result['response']),flush=True)
    save(ROOT/'smoke.json',smoke)
    text_ok=all(r['correct'] for r in smoke if r['modality']=='text');assert len(smoke)==27
    meta.update(status='features',smoke_text_gate=text_ok);save(ROOT/'metadata.json',meta)
    index=[];merge_audit=[]
    for n,row in enumerate(source):
        raw,batch,duration=inputs(row);ids=batch['input_ids'][0]
        if row['modality']=='text':
            enc=tok(raw,add_special_tokens=False,return_offsets_mapping=True);assert enc['input_ids']==ids.tolist()
            a=raw.index(row['text']);b=a+len(row['text']);positions=torch.tensor([i for i,(l,r) in enumerate(enc['offset_mapping']) if l<b and r>a],device='cuda:0')
        else:positions=torch.where(ids==model.config.audio_token_id)[0]
        assert len(positions)>0
        states={};handles=[];audit={}
        def capture(i,h):
            assert h.shape[1]==len(ids),(h.shape,len(ids))
            states[i]=torch.stack([h[0,-1].float(),h[0,positions].float().mean(0)]).detach().half().cpu().numpy()
            if i==0 and row['modality']!='text':
                static=core.embed_tokens(ids[positions]);delta=(h[0,positions].float()-static.float()).norm().item();assert delta>1e-3
                audit.update(sample_id=row['sample_id'],audio_positions=len(positions),merged_vs_static_l2=delta)
        handles.append(core.register_forward_pre_hook(lambda m,a,k:capture(0,k['inputs_embeds']),with_kwargs=True))
        for i,block in enumerate(core.layers,1):handles.append(block.register_forward_hook(lambda m,a,o,i=i:capture(i,o[0] if isinstance(o,tuple) else o)))
        handles.append(core.norm.register_forward_hook(lambda m,a,o:capture(len(core.layers)+1,o)))
        try:
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):out=model(**batch,use_cache=False)
            del out
        finally:
            for h in handles:h.remove()
        array=np.stack([states[i] for i in range(len(core.layers)+2)]);assert np.isfinite(array).all()
        dst=ASSETS/'features'/(row['sample_id']+'.npy');np.save(dst,array)
        index.append(dict(sample_id=row['sample_id'],shape=list(array.shape),input_tokens=len(ids),content_tokens=len(positions),audio_seconds=duration,feature_path=str(dst),feature_sha256=sha(dst)))
        if audit:merge_audit.append(audit)
        if n%24==0:print('features',n+1,'/972',array.shape,flush=True)
    (ROOT/'features_index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in index));save(ROOT/'audio_merge_audit.json',merge_audit)
    meta.update(status='behavior',feature_count=len(index));save(ROOT/'metadata.json',meta)
    cases=[]
    for row in source:
        if row['split']=='test':cases.append(dict(row,case_id=row['sample_id']+'_recognition',question=recognition,letters='abcdefghi',gold=chr(97+row['concept_id']),variant='native',task='recognition'))
    if text_ok:
        cases+=rows(V12/'manifest.jsonl')+rows(V12/'question_only_manifest.jsonl')
    (ROOT/'behavior_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in cases))
    predictions=[]
    for n,c in enumerate(cases):
        result=generate(c);save(ROOT/'records'/(c['case_id']+'.json'),result);predictions.append(result)
        if n%24==0:print('behavior',n+1,'/',len(cases),result['sample_id'],result['correct'],flush=True)
    (ROOT/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in predictions))
    meta.update(status='complete',behavior_count=len(predictions),elapsed_seconds=round(time.monotonic()-start,1),peak_allocated_bytes=torch.cuda.max_memory_allocated());save(ROOT/'metadata.json',meta);print(json.dumps(meta),flush=True)
if __name__=='__main__':main()

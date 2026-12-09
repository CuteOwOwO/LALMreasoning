#!/usr/bin/env python3
import collections,hashlib,itertools,json,os,re,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
MODEL=Path('/mnt/local/i_Angus/hf-mai/hub/models--Qwen--Qwen2-Audio-7B-Instruct/snapshots/0a095220c30b7b31434169c3086508ef3ea5bf0a')

def parse(text):
    final=re.findall(r'(?:final(?: answer)?|answer)\s*(?::|is)\s*(yes|no)\b',text,re.I)
    if final:return final[-1].lower()
    words=re.findall(r'\b(yes|no)\b',text.lower())
    if len(set(words))==1:return words[0]
    return None

def cases(concepts,split,styles):
    out=[]
    for i,t in enumerate(itertools.product(concepts,repeat=4)):
        r1=t[0]==t[1];r2=t[2]==t[3]
        state=' '.join(f'{place} animal: {c}.' for place,c in zip(['First','Second','Third','Fourth'],t))
        for task,q,gold in [('pair1','Is the first animal name exactly the same as the second animal name?',r1),
                            ('pair2','Is the third animal name exactly the same as the fourth animal name?',r2),
                            ('composition','Compare the first pair (first and second animals) and the second pair (third and fourth animals). A pair matches when its two animal names are exactly equal. Answer YES if both pairs match or if neither pair matches. Otherwise answer NO.',r1==r2)]:
            for style in styles:
                instruction=' Answer only YES or NO.' if style=='direct' else ' First compare the relevant animals. End with Final: YES or Final: NO.'
                out.append(dict(sample_id=f'{split}_{i:02d}_{task}_{style}',tuple=list(t),split=split,task=task,style=style,
                                input=state+'\n'+q+instruction,gold='yes' if gold else 'no'))
    return out

def metrics(rows):
    scores={}
    for task in ['pair1','pair2','composition']:
        sub=[r for r in rows if r['task']==task]
        per={g:sum(r['correct'] for r in sub if r['gold']==g)/sum(r['gold']==g for r in sub) for g in ['yes','no']}
        bags=collections.defaultdict(collections.Counter)
        for r in sub:bags[tuple(sorted(collections.Counter(r['tuple']).items()))][r['gold']]+=1
        scores[task]=dict(n=len(sub),correct=sum(r['correct'] for r in sub),unparsed=sum(r['prediction'] is None for r in sub),
                           per_truth_accuracy=per,balanced_accuracy=sum(per.values())/2,
                           bag_of_names_oracle_accuracy=sum(max(c.values()) for c in bags.values())/len(sub))
    return scores

def main():
    import torch,transformers
    from transformers import AutoProcessor,Qwen2AudioForConditionalGeneration
    free,total=torch.cuda.mem_get_info(0);assert free>19.2*1024**3,'GPU too busy'
    torch.cuda.set_per_process_memory_fraction(18.5*1024**3/total,0)
    p=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model=Qwen2AudioForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
              attn_implementation='sdpa',local_files_only=True).to('cuda:0').eval();model.requires_grad_(False)
    model.generation_config.do_sample=False;model.generation_config.temperature=None;model.generation_config.top_p=None;model.generation_config.top_k=None
    directory=ROOT/'records';directory.mkdir(exist_ok=True);start=time.monotonic()
    def run(rows):
        results=[]
        for i,row in enumerate(rows):
            dst=directory/(row['sample_id']+'.json')
            if dst.exists():results.append(json.loads(dst.read_text()));continue
            raw=p.apply_chat_template([{'role':'user','content':[{'type':'text','text':row['input']}]}],add_generation_prompt=True,tokenize=False)
            raw=re.sub(r'\A<\|im_start\|>system\n.*?<\|im_end\|>\n','',raw,count=1,flags=re.S)
            inputs=p(text=raw,return_tensors='pt').to('cuda:0')
            with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=96,use_cache=True,do_sample=False)
            ids=out[0,inputs['input_ids'].shape[1]:].tolist();response=p.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            pred=parse(response);r=dict(row,response=response,prediction=pred,correct=pred==row['gold'],output_token_ids=ids,hit_token_limit=len(ids)==96)
            tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(r)+'\n');os.replace(tmp,dst);results.append(r)
            if i%27==0:print(row['split'],i+1,'/',len(rows),row['task'],flush=True)
        return results
    dev=cases(['cat','dog','cow'],'dev',['direct','reasoned'])
    (ROOT/'dev_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in dev))
    dr=run(dev);devscores={s:metrics([r for r in dr if r['style']==s]) for s in ['direct','reasoned']}
    selected=max(['direct','reasoned'],key=lambda s:np.mean([v['balanced_accuracy'] for v in devscores[s].values()]))
    held=cases(['frog','hen','sheep'],'held_concepts',[selected])
    (ROOT/'held_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in held))
    hr=run(held);heldscores=metrics(hr)
    result=dict(selected_style=selected,dev=devscores,held_concepts=heldscores,
                passes_audio_extension_gate=all(v['balanced_accuracy']>=.95 and min(v['per_truth_accuracy'].values())>=.9
                    for group in [devscores[selected],heldscores] for v in group.values()))
    (ROOT/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in dr+hr))
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (ROOT/'metadata.json').write_text(json.dumps(dict(status='complete',model='Qwen/Qwen2-Audio-7B-Instruct',revision=MODEL.name,
        count=len(dr)+len(hr),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),torch=torch.__version__,
        transformers=transformers.__version__,elapsed_seconds=round(time.monotonic()-start,1),peak_allocated_bytes=torch.cuda.max_memory_allocated()),indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()

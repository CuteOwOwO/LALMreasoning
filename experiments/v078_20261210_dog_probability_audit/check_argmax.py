"""Verify the native greedy first token, including ties in BF16 logits."""
import json
import torch
from replay import HERE,V74,Model,batches,write
@torch.inference_mode()
def main():
    old=json.loads((V74/'natural_off.json').read_text())['results']
    q=json.loads((V74/'runtime.json').read_text())['questions'][1]
    model=Model();tail=model.ids(model.suffix(q));rows={}
    for group in batches(model):
        logits=model.step(list(group.values()),[tail]*len(group))
        for k,z in zip(group,logits):
            top=int(z.argmax());token=model.proc.tokenizer.decode([top]);rows[k]=dict(first=token,matches=old[k]['open'][1].startswith(token),ties=int((z==z.max()).sum()))
    write(HERE/'greedy_audit.json',rows)
if __name__=='__main__':main()

"""Batch variable native Omni prefixes; keep original three-axis positions."""
from pathlib import Path
import re
import sys
import torch
from torch.nn.utils.rnn import pad_sequence
HERE=Path(__file__).resolve().parent
V64=next(HERE.parent.glob('v064_*'))
sys.path.insert(0,str(V64))
from engine import Runner,START,END
from design import ANIMALS,MODES,sha,write

TERMS={
 'dog':r'dogs?|pupp(?:y|ies)|canines?|barks?|barking|woofs?',
 'cat':r'cats?|kittens?|felines?|meows?|meowing|mews?',
 'frog':r'frogs?|croaks?|croaking|ribbits?',
 'bird':r'birds?|birdsong|avian|chirps?|chirping|sparrows?|songbirds?|parrots?|pigeons?|crows?|ducks?|roosters?|chickens?|seagulls?|gulls?|owls?'}
def label(s):
    if re.search(r"\b(no|not|cannot|unknown|unsure|unclear|maybe|either|possibly|unable)\b|n't\b",s,re.I):
        return None
    found=[a for a,pat in TERMS.items() if re.search(r'\b(?:'+pat+r')\b',s,re.I)]
    return found[0] if len(found)==1 else None


class Model(Runner):
    def suffix(self,question,stem=''):
        return ' '+question+'<|im_end|>\n<|im_start|>assistant\n'+stem

    def step(self,prefixes,tails):
        xs=[];ps=[]
        for (emb,pos),ids in zip(prefixes,tails):
            suffix=self.emb(torch.tensor(ids,device='cuda'))
            xs.append(torch.cat([emb,suffix]))
            ps.append(torch.cat([pos,pos[:,-1:]+torch.arange(1,len(ids)+1,device='cuda')],dim=1).T)
        sizes=torch.tensor([len(x) for x in xs],device='cuda')
        x=pad_sequence(xs,batch_first=True)
        mask=torch.arange(x.shape[1],device='cuda')[None,:]<sizes[:,None]
        positions=pad_sequence(ps,batch_first=True).permute(2,0,1)
        h=self.net.model(inputs_embeds=x,attention_mask=mask,position_ids=positions,use_cache=False).last_hidden_state
        return self.net.lm_head(h[torch.arange(len(xs),device='cuda'),sizes-1]).float()

    def free(self,prefixes,q):
        base=self.ids(self.suffix(q))
        seq=[[] for _ in prefixes];pending=list(range(len(seq)))
        end={self.proc.tokenizer.eos_token_id,self.proc.tokenizer.convert_tokens_to_ids('<|im_end|>')}
        for _ in range(12):
            ids=self.step([prefixes[i] for i in pending],[base+seq[i] for i in pending]).argmax(1).tolist()
            more=[]
            for i,t in zip(pending,ids):
                if t not in end:
                    seq[i].append(t);more.append(i)
            pending=more
            if not pending:break
        return [self.proc.tokenizer.decode(x,skip_special_tokens=True) for x in seq]

    def choices(self,prefixes,qs):
        tails=[];labels=[]
        for q in qs:
            s=self.suffix(q['prompt'],q['stem']);ids=self.ids(s)
            words=[self.ids(s+(' ' if q['stem'] else '')+w) for w in q['labels']]
            assert all(v[:-1]==ids for v in words)
            tails.append(ids);labels.append([v[-1] for v in words])
        logits=self.step(prefixes,tails)
        results=[]
        for z,ii in zip(logits,labels):
            picked=z[ii]
            results.append(dict(logits=picked.tolist(),full=(picked-z.logsumexp(0)).exp().tolist()))
        return results

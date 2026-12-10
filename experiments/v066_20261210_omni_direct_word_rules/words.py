from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
V64=next(HERE.parent.glob('v064_*'))
sys.path.insert(0,str(V64))
from design import ANIMALS, TERMS, questions
from engine import Runner


def bank(animal):
    pair=ANIMALS[:2] if animal in ANIMALS[:2] else ANIMALS[2:]
    result=questions()[:2]
    for e,(u,v,x,y) in enumerate(TERMS):
        for family in ('map','chain'):
            for inv in (0,1):
                p,q=pair if e%2==0 else pair[::-1]
                first,second=((x,y) if not inv else (y,x))
                if family=='map':
                    prompt=f'Use this rule: the {p} gets {first}; the {q} gets {second}. Which label does the animal in the input get?'
                else:
                    prompt=f'The {p} gets {u}; the {q} gets {v}. Then {u} leads to {first}; {v} leads to {second}. Follow both rules. Where does the animal in the input end?'
                result.append(dict(id=f'{family}_{e}_{inv}',prompt=prompt,stem='According to the rule, the answer is',
                                   labels=(x,y),gold={p:inv,q:1-inv},family=family,program=e,inverse=inv))
    return result


class WordRunner(Runner):
    def set_bank(self,animal):
        self.qs=bank(animal)
        self.suffixes=[' '+q['prompt']+'<|im_end|>\n<|im_start|>assistant\n'+q['stem'] for q in self.qs]
        self.tokens=[self.ids(s) for s in self.suffixes]
        self.labels=[]
        for q,s,t in zip(self.qs,self.suffixes,self.tokens):
            full=[self.ids(s+' '+x) for x in q['labels']]
            assert all(x[:-1]==t for x in full)
            self.labels.append([x[-1] for x in full])


def values(row,animal,family,programs,corrected=False):
    table={q['id']:q for q in bank(animal)[2:]}
    scores=[]
    for e in programs:
        ms=[]
        for inv in (0,1):
            k=f'{family}_{e}_{inv}'
            a,b=row['answers'][k]['logits']
            ms.append((a-b)*(-1)**table[k]['gold'][animal])
        scores.append(float((np.sign(np.mean(ms))+1)/2) if corrected else float(((np.sign(ms)+1)/2).mean()))
    return np.array(scores)

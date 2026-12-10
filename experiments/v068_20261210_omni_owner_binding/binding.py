import json
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
V66=next(HERE.parent.glob('v066_*'));sys.path.insert(0,str(V66))
from words import WordRunner,ANIMALS,V64
from design import questions
FAMILIES=('owner','home')
NAMES=(('Alice','Bob'),('John','Mary'),('Tom','Jack'),('Sam','Emma'),('Bob','Tom'),('Mary','Alice'),('Jack','John'),('Emma','Sam'))
PLACES=(('London','Paris'),('Texas','Berlin'),('Boston','Canada'),('Spain','France'),('China','Canada'),('India','Japan'),('Paris','Texas'),('Berlin','London'))


def bank(animal):
    pair=ANIMALS[:2] if animal in ANIMALS[:2] else ANIMALS[2:]
    out=questions()[:2]
    for e,(names,places) in enumerate(zip(NAMES,PLACES)):
        p,q=pair[::(-1 if e%2 else 1)]
        for family in FAMILIES:
            labels=names if family=='owner' else places
            for inv in range(2):
                a,b=names[::(-1 if inv else 1)]
                prompt=f'There are two pets. {a} owns the {p}. {b} owns the {q}. '
                if family=='owner':prompt+=f'Who owns the animal represented in the input? Reply with just the name: {names[0]} or {names[1]}.'
                else:
                    prompt+=(f'{names[0]} lives in {places[0]}. {names[1]} lives in {places[1]}. '
                             f'Where does the owner of the animal represented in the input live? Reply with just the place: {places[0]} or {places[1]}.')
                out.append(dict(id=f'{family}_{e}_{inv}',prompt=prompt,stem='',labels=labels,gold={p:inv,q:1-inv}))
    return out


class BindingRunner(WordRunner):
    def set_bank(self,animal):
        self.qs=bank(animal)
        self.suffixes=[' '+q['prompt']+'<|im_end|>\n<|im_start|>assistant\n'+q['stem'] for q in self.qs]
        self.tokens=[self.ids(s) for s in self.suffixes];self.labels=[]
        for q,s,t in zip(self.qs,self.suffixes,self.tokens):
            full=[self.ids(s+(' ' if q['stem'] else '')+x) for x in q['labels']]
            assert all(x[:-1]==t for x in full),(s,q['labels'],[x[len(t):] for x in full])
            self.labels.append([x[-1] for x in full])


def values(row,a,f,ps,corrected=False):
    qs={q['id']:q for q in bank(a)[2:]}
    out=[]
    for e in ps:
        m=[]
        for inv in range(2):
            k=f'{f}_{e}_{inv}'
            x,y=row['answers'][k]['logits']
            m.append((x-y)*(-1)**qs[k]['gold'][a])
        v=(np.sign(np.mean(m))+1)/2 if corrected else ((np.sign(m)+1)/2).mean()
        out.append(v)
    return np.array(out)


def gate(corrected):
    cs={(a,j):json.loads((HERE/'controls'/f'named_{a}_{j}_text.json').read_text()) for a in ANIMALS for j in range(4)}
    scores={f:[float(np.mean([values(r,a,f,[e],corrected) for (a,j),r in cs.items()])) for e in range(8)] for f in FAMILIES}
    return {f:[e for e,t in enumerate(s) if t>=.90] for f,s in scores.items()},scores

"""Sample balanced independent two-state decision problems."""
from itertools import product
import random

PAIRS=(("dog","cow"),("cat","sheep"),("crow","hen"),("frog","pig"))
DEPTHS=(0,1,2,4)
WORDS=(("yellow","orange"),("bank","school"),("east","west"),
       ("fast","slow"),("farm","station"))
RULE_SEED=483097


def keys():
    r=random.Random(RULE_SEED)
    for i in range(3):
        words=list(WORDS)
        r.shuffle(words)
        flags=[r.randrange(2) for _ in range(4)]
        yield words,flags,i%2


def format_step(words, flips, step):
    a,b=words[step]
    l,r=words[step+1]
    if flips[step]:
        l,r=r,l
    return f"{a} -> {l}; {b} -> {r}"


def bank(pair):
    for i,(prompt,stem) in enumerate([
        (" Identify the animal seen or heard in the input.","The animal is a"),
        (" What species does the input name or depict?","The most likely animal is a")
    ]):
        yield dict(id=f"rec{i}",family="rec",prompt=prompt,stem=stem,labels=list(pair))
    for (ep,(words,flips,order)),swap,depth in product(enumerate(keys()),range(2),DEPTHS):
        start={a:swap^j for j,a in enumerate(pair)}
        lines="; ".join(f"{a} -> {words[0][start[a]]}" for a in pair[::(-1 if order else 1)])
        table="\n".join(f"Table {k+1}: {format_step(words,flips,k)}" for k in range(depth))
        demo=("Example: if a horse maps to circle and circle maps to river, then a horse ends at river."
              if depth else "Example: if a horse maps to circle, the starting label for a horse is circle.")
        prompt=(f" Use the animal in the input. {demo}\nAnimal to label: {lines}.\n"
                f"{table}\nFind the {'final' if depth else 'starting'} label for the input animal.")
        target={a:start[a]^(sum(flips[:depth])%2) for a in pair}
        yield dict(id=f"direct_{ep}_{swap}_{depth}",family="direct",ep=ep,swap=swap,
                   depth=depth,gold=target,start=start,labels=list(words[depth]),
                   prompt=prompt,stem=f"The {'final' if depth else 'starting'} label is",flips=flips[:depth])


def kernel_bank():
    for (ep,(words,flips,order)),depth,bit in product(enumerate(keys()),range(4),range(2)):
        yield dict(id=f"kernel_{ep}_{depth}_{bit}",family="kernel",ep=ep,step=depth,
                   bit=bit,gold=bit^flips[depth],labels=list(words[depth+1]),
                   prompt=f" Current label: {words[depth][bit]}.\nLookup table: {format_step(words,flips,depth)}.\nWhat is the next label?",
                   stem="The next label is")

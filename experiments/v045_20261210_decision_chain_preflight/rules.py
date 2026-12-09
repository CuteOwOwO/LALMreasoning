"""Finite-horizon binary decision problems with analytic counterfactual labels."""
from itertools import product
import random

ANIMALS=("cat","cow","crow","dog","frog","hen","pig","rooster","sheep")
DEPTHS=(0,1,2,4)
DEV_LEX=(("red","blue"),("white","black"),("green","yellow"),("gold","silver"),("pink","brown"))
TEST_LEX=(("left","right"),("north","south"),("high","low"),("open","closed"),("inner","outer"))


def bank(styles, episodes, seed, lex):
    rng=random.Random(seed)
    for epi in range(episodes):
        start={a:rng.randrange(2) for a in ANIMALS}
        order=list(ANIMALS)
        rng.shuffle(order)
        flips=[rng.randrange(2) for _ in range(4)]
        words=list(lex)
        rng.shuffle(words)
        for style,swap,d in product(styles,range(2),DEPTHS):
            state={a:start[a]^swap for a in ANIMALS}
            inv=sum(flips[:d])%2
            gold={a:state[a]^inv for a in ANIMALS}
            if style=="switch":
                labels=words[0]
                steps=", ".join(f"gate {i+1} {'SWAP' if s else 'KEEP'}" for i,s in enumerate(flips[:d]))
                rules=f"States are {labels[0]} and {labels[1]}. SWAP changes to the other state. KEEP leaves it unchanged."
                demo="Example with separate labels: tea starts at hot. SWAP, then KEEP, gives cold. KEEP, then KEEP, gives hot."
                program=f"Gates in travel order: {steps}." if d else "There are zero gates."
            else:
                labels=words[d]
                rules="Each row maps the current label to a label in the next column. Apply the columns in order."
                demo="Separate example: square -> hill, hill -> rain. Starting at square ends at rain."
                program="\n".join(f"Gate {i+1}: {words[i][0]} -> {words[i+1][s]}; {words[i][1]} -> {words[i+1][1-s]}."
                                  for i,s in enumerate(flips[:d])) if d else "There are zero gates."
            initial="; ".join(f"{a} -> {words[0][state[a]]}" for a in order)
            content=(f" Use the species in the input. Compute its final state.\n{rules}\n{demo}\n"
                     f"Current assignment: {initial}.\n{program}\nWhat is the final state of the input animal?")
            yield dict(id=f"{style}_{epi}_{swap}_{d}",style=style,ep=epi,swap=swap,depth=d,
                       prompt=content,stem="The final state is",labels=list(labels),gold=gold,
                       flips=flips[:d])


def recognition():
    return [dict(id=f"rec{i}",style="recognition",depth=-1,prompt=p,stem=s,labels=list(ANIMALS))
            for i,(p,s) in enumerate([
                (" Identify the animal seen or heard in the input.","The animal is a"),
                (" What species does the input name or depict?","The most likely animal is a")
            ])]

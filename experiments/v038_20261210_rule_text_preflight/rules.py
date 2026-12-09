"""Balanced one- and two-hop rules with no dependence on animal knowledge."""
from itertools import product

DEV = [("red blue","park school"),("green black","hotel beach")]
TEST = [("white yellow","bank church"),("pink orange","farm station"),
        ("purple brown","market hospital"),("silver gold","airport museum")]


def query_bank(styles, pairs):
    for style, (group, (colors, places)), swap1, swap2 in product(
            styles, enumerate(pairs), range(2), range(2)):
        color = colors.split()
        place = places.split()
        rules = (
            f"A dog gets the {color[swap1]} tag. A cow gets the {color[1-swap1]} tag.",
            f"The {color[0]} tag goes to the {place[swap2]}. The {color[1]} tag goes to the {place[1-swap2]}."
        )
        for step in (1,2):
            kind = "tag color" if step==1 else "destination"
            ask = f"What is the target animal's {kind}?"
            tokens = color if step==1 else place
            answer = f"The target animal's {kind} is"
            if style=="compact":
                context = " ".join(rules[:step])
                content = f" Identify one target animal from the input. Follow the rules below.\n{context}\n{ask}"
            else:
                context = "\n".join(rules[:step])
                content = (f" Use the animal from the input as your target.\nRules:\n{context}\n"
                           f"{ask} First identify the animal, then follow the rules. Give only one word.")
            yield dict(id=f"{style}_{group}_{swap1}_{swap2}_{step}",style=style,group=group,
                       swap1=swap1,swap2=swap2,step=step,prompt=content,stem=answer,
                       labels=tokens,dog=swap1 if step==1 else swap1^swap2)

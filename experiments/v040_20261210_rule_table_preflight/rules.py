"""Symbolic lookups with independent swaps of the two dictionaries."""
from itertools import product

DEV=[("red blue","park school"),("green black","hotel beach")]
TEST=[("white yellow","bank church"),("pink orange","farm station"),
      ("purple brown","market hospital"),("silver gold","airport museum")]


def query_bank(styles, pairs):
    for style,(group,(colors,places)),swap1,swap2,step in product(
            styles,enumerate(pairs),range(2),range(2),(1,2)):
        tags=colors.split()
        places=places.split()
        tag1,tag2=tags[swap1],tags[1-swap1]
        place1,place2=places[swap2],places[1-swap2]
        rules=f"Animal to tag:\ndog -> {tag1}\ncow -> {tag2}"
        if step==2:
            rules+=f"\nTag to destination:\n{tags[0]} -> {place1}\n{tags[1]} -> {place2}"
        requested="tag" if step==1 else "destination"
        if style=="example":
            demo="\nWorked example (separate rules): sheep -> circle, horse -> square."
            if step==2:
                demo+=" circle -> river, square -> forest. For a sheep, the destination is river."
            else:
                demo+=" For a sheep, the tag is circle."
        else:
            demo=""
        content=(f" Use the input animal to look up its {requested}. Only the current rules apply.{demo}\n"
                 f"Current rules:\n{rules}\nFor the animal represented in the input, what is its {requested}?")
        yield dict(id=f"{style}_{group}_{swap1}_{swap2}_{step}",group=group,step=step,style=style,
                   swap1=swap1,swap2=swap2,prompt=content,stem=f"The {requested} is",
                   labels=tags if step==1 else places,dog=swap1 if step==1 else swap1^swap2)

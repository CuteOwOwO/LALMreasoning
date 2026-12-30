"""What did the model say it heard, and which option did it choose? Plain word rules, no language model. Usage: read_answers.py checks itself on made-up sentences."""
import re
WORDS = dict(
 Animal=dict(dog='dogs?|pupp(?:y|ies)|canines?|hounds?', cat='cats?|kittens?|kitty|felines?', pig='pigs?|piglets?|hogs?|swine|boars?', cow='cows?|cattle|calf|calves|bulls?|bovines?', frog='frogs?|toads?', hen='hens?', rooster='roosters?|cockerels?|cocks?', sheep='sheeps?|lambs?|ewes?|rams?', crow='crows?|ravens?|rooks?', _chicken='chickens?|chicks?|poultry|fowls?', _bird='birds?',
  other='ducks?|goats?|horses?|donkeys?|lions?|tigers?|bears?|wolf|wolves|fox(?:es)?|owls?|parrots?|seagulls?|gulls?|geese|goose|turkeys?|monkeys?|elephants?|whales?|dolphins?|seals?|snakes?|insects?|crickets?|cicadas?|bees?|mosquito(?:e?s)?|mouse|mice|rats?|rabbits?|squirrels?|pigeons?|doves?|eagles?|hawks?|sparrows?|cuckoos?|peacocks?|woodpeckers?|camels?|deer|zebras?|hyenas?|humans?|person|man|woman|fish'),
 Gender=dict(female='female|woman|women|girl|lady|feminine', male='male|man|men|boy|gentleman|masculine'),
 Emotion=dict(angry='angry|anger|angrily|furious|fury|rage|irritat\\w+|annoy\\w+|frustrat\\w+|mad', sad='sad|sadness|sadly|sorrow\\w*|grief|depress\\w+|melanchol\\w+|unhapp\\w+|disappoint\\w+', fear='fear|fearful|afraid|scared|fright\\w*|terrif\\w+|terror|panic\\w*|anxi\\w+|nervous\\w*|worr\\w+', disgust='disgust\\w*|revuls\\w+|repuls\\w+', happy='happy|happiness|happily|joy\\w*|cheer\\w*|excite\\w*|delight\\w*|amuse\\w*|content(?:ment)?|pleased', other='neutral|calm\\w*|surpris\\w+|confus\\w+|bor(?:ed|edom)|curio\\w+|serious|indifferen\\w+|urgen\\w+|shock\\w*|love'),
 Language={**{k: k for k in ('English', 'German', 'Spanish', 'French', 'Italian', 'Japanese', 'Korean')}, 'Chinese': 'Chinese|Mandarin|Cantonese', 'other': 'Portuguese|Russian|Arabic|Dutch|Hindi|Turkish|Polish|Swedish|Danish|Norwegian|Finnish|Greek|Vietnamese|Thai|Indonesian|Romanian|Hungarian|Czech|Latin|Catalan|Ukrainian|Hebrew|Persian|Urdu|Bengali|Malay|Welsh|Irish|Basque|Galician'})
FIND = {t: re.compile(r'(?<![\w-])(?:'+'|'.join(f'(?P<{k}>{v})' for k, v in w.items())+r')(?![\w])', re.I) for t, w in WORDS.items()}
VAGUE = dict(_chicken={'hen', 'rooster'}, _bird={'hen', 'rooster', 'crow'})
def heard(text, track):
    """First thing of the right kind that the answer mentions, before the final 'Answer:' line; None if it never says."""
    body = re.split(r'answer\s*:', text, flags=re.I)[0] if re.search(r'answer\s*:', text, re.I) and not re.match(r'\W*answer\s*:', text, re.I) else re.sub(r'answer\s*:.*', '', text, flags=re.I|re.S)
    for m in FIND[track].finditer(body):
        if re.search(r'\b(?:not|no|than|unlike|rather than|instead of)\s+(?:an?\s+|the\s+)?$', body[:m.start()], re.I): continue
        return m.lastgroup
    return None
def same(name, label): return name == label or label in VAGUE.get(name, ())
def options(q): return dict(re.findall(r'\(([a-h])\)\s*(.*?)\s*(?=\([a-h]\)|$)', q, re.S))
def chosen(text, q):
    """Letter of the option chosen: last 'Answer: (x)', else the only letter mentioned, else the only option text quoted; None if unclear."""
    O = options(q); m = re.findall(r'answer(?:\s+is)?\s*:?\s*\**\s*\(?([a-h])\b\)?', text, re.I)
    if m and m[-1].lower() in O: return m[-1].lower()
    tail = re.split(r'answer\s*:', text, flags=re.I)[-1]; L = {l.lower() for l in re.findall(r'\(([a-h])\)', tail, re.I)} or {l.lower() for l in re.findall(r'^\W*([a-h])\b(?:[).:]|\s*$)', tail, re.I)}
    if len(L) == 1: return L.pop()
    if L: return None
    hit = [l for l, o in O.items() if o and re.search(r'(?<!\w)'+re.escape(o.strip(' .').lower())+r'(?!\w)', tail.lower())]; hit = [l for l in hit if not any(l != k and O[l].strip(' .').lower() in O[k].lower() for k in hit)]; return hit[0] if len(hit) == 1 else None
if __name__ == '__main__':
    T = [('I hear a dog barking. Dogs have claws. Answer: (c)', 'Animal', 'dog'), ('The sound is a rooster, not a hen. Answer: (a)', 'Animal', 'rooster'), ('It is not a cat but a sheep.', 'Animal', 'sheep'), ('Answer: (b) dog', 'Animal', None), ('The animal has feathers. Answer: (a)', 'Animal', None), ('A chicken is clucking.', 'Animal', '_chicken'), ('The speaker is a woman.', 'Gender', 'female'), ('The speaker is male.', 'Gender', 'male'), ('She sounds unhappy.', 'Emotion', 'sad'), ('The speaker sounds happy.', 'Emotion', 'happy'), ('The language is Mandarin Chinese.', 'Language', 'Chinese'), ('A crowd of people with a caterpillar', 'Animal', None)]
    for t, k, w in T: assert heard(t, k) == w, (t, heard(t, k))
    q = 'Which? (a) Feathers (b) Scales (c) Claws (d) Horns'
    for t, w in (('Answer: (c)', 'c'), ('(b) Scales', 'b'), ('Claws', 'c'), ('It could be (a) or (b).', None), ('The options (a) and (b) are wrong. Answer: (d) Horns', 'd'), ('c', 'c'), ('The correct answer is (a) Feathers.', 'a'), ('First, a dog. **Answer: (c)**', 'c')): assert chosen(t, q) == w, (t, chosen(t, q))
    print('ok')

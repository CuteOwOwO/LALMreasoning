"""Independent recount: other parsers (last bracketed letter, bare letter or quoted option; first name before the answer line), no import from this folder. Prints the frozen quantities next to summary_MODEL.json."""
import json, re
W = dict(Animal=r'dog|pupp|cat\b|cats\b|kitten|pig|cow|cattle|frog|toad|hen\b|hens\b|rooster|sheep|lamb|crow|raven|chicken|bird|duck|goat|horse|goose|seagull|gull|lion|tiger|bear|monkey|wolf|donkey|insect|cricket|owl|parrot|turkey', Gender=r'female|woman|male|\bman\b', Language=r'English|German|Spanish|French|Italian|Japanese|Korean|Chinese|Mandarin|Russian|Portuguese|Arabic|Dutch|Hindi|Turkish')
OK = dict(sheep=('sheep', 'lamb'), hen=('hen', 'hens', 'chicken', 'bird'), rooster=('rooster', 'chicken', 'bird'), crow=('crow', 'raven', 'bird'), cat=('cat', 'cats', 'kitten'), dog=('dog', 'pupp'), cow=('cow', 'cattle'), frog=('frog', 'toad'), female=('female', 'woman'), male=('male', 'man'), chinese=('chinese', 'mandarin'))
X = json.load(open('items.json', encoding='utf-8')); worst = 0
for m in ('qwen2_audio', 'omni', 'omni7b', 'audio_flamingo3'):
    A = {(r['way'], r['n']): r['text'] for r in map(json.loads, open(f'{m}.jsonl', encoding='utf-8'))}; S = json.load(open(f'summary_{m}.json'))
    def letter(t, q):   # last bracketed letter, else a bare letter, else the one option whose text appears
        v = re.findall(r'\(\s*([a-hA-H])\)', t) or re.findall(r'(?:answer(?: is)?:?\s*["\']?)([a-hA-H])\b', t, re.I) or re.findall(r'^\W*([a-hA-H])\W*$', t)
        if v: return v[-1].lower()
        parts = re.split(r'\(([a-h])\)', q); O = {parts[k]: parts[k+1].strip().rstrip('.').lower() for k in range(1, len(parts)-1, 2)}; hit = [k for k, o in O.items() if o and re.search(r'(^|\W)'+re.escape(o)+r'(\W|$)', t.lower())]
        hit = [k for k in hit if not any(O[k] != O[j] and O[k] in O[j] for j in hit)]; return hit[0] if len(hit) == 1 else ''
    for t in ('Animal', 'Gender', 'Language'):
        I = [i for i, x in enumerate(X) if x['track'] == t]; R = [i for i in I if letter(A['single', i], X[i]['single']) == X[i]['single_gold'][1].lower()]
        def says(w, i): b = re.split(r'answer\s*:', A[w, i], flags=re.I)[0]; h = re.search(W[t], b, re.I); return None if not h else h.group(0).lower() in OK.get(X[i]['label'].lower(), (X[i]['label'].lower(),))
        acc = {w: sum(letter(A[w, i], X[i]['multi']) == X[i]['multi_gold'][1].lower() for i in R)/len(R) for w in ('cot', 'name_first', 'text_cot')}; wrong = {w: sum(says(w, i) is False for i in R)/len(R) for w in ('open', 'name_first')}; s = S[t]['of single right']
        d = [abs(acc[w]-s['accuracy'][w][0]) for w in acc]+[abs(wrong[w]-s['name'][w]['wrong']) for w in wrong]; worst = max(worst, *d); print(m, t, 'n', len(R), S[t]['single_right'], {w: (round(v, 3), s['accuracy'][w][0]) for w, v in acc.items()}, 'wrong name', {w: (round(v, 3), s['name'][w]['wrong']) for w, v in wrong.items()})
print('largest difference', round(worst, 3))

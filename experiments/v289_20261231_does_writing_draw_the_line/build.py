"""Run once, locally. Checks the material and lists which recordings to fetch. Usage: build.py PYPINYIN_FOLDER FOLDER_WITH_FILE_LISTS
Three native speakers: two read every syllable of Mandarin (audio-cmn 'syllabs'; mp3-chinese-pinyin-sound), one reads single characters (audio-cmn 'hsk'), for which only characters with one reading are used."""
import json, sys
from pathlib import Path
from urllib.parse import quote
sys.path.insert(0, sys.argv[1])
from pypinyin import pinyin, Style
from words import rows
HERE = Path(__file__).resolve().parent; LISTS = Path(sys.argv[2]); A, B = 'hugolpz/audio-cmn/3b48e380c5eb5d23c1d3d815d52c182a812c81c8', 'davinfifield/mp3-chinese-pinyin-sound/aa25ecce7b7fb02757b2c2b8e3c01aa975812edc'
# Readings found only in old books, looked at one by one: they do not count as leaks or second readings.
OLD = set('郝shi4 耗mao2 耗mao4 众yin2 虫hui3 被pi4 被bi4 被pi1 墨mei4 逢peng2 逢pang2 掉nuo2 赚zuan4 招qiao2 招shao2 增ceng2 增zeng4 甘han1 区ou1 取qu1 扑pi4 瀑bao4 瀑bo2 硬geng3 拆ca1 拆chi4 拆che4 姓sheng1 站zhan1 沾tian1 沾chan1 沾dian4 蛇chi2 蛇tuo2 蛇yi2 脚jue2 绿lu4 餐sun1 脖bo1 鲜xian3 灌huan4 雨yu4 抱pou3 抱pao1 高gao4 牙ya4'.split())
read = lambda c: {r for r in pinyin(c, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True)[0] if c+r not in OLD}
R = rows()
for r in R:
    x, y = r['x'], r['y']; assert r['use'] == 'dev' and x in read(r['c']) or {x, y} <= read(r['c']), r
    if r['use'] == 'test': assert read(r['p']) == {x}, (r, read(r['p']))
    assert read(r['q']) == {y}, (r, read(r['q']))
    for k in ('a', 'b', 'mp', 'mq'):
        for ch in r.get(k, ''): assert not ('\u4e00' <= ch <= '\u9fff') or not (read(ch) & {x, y} or ch in (r['c'], r.get('p'), r['q'])), ('leak', r['c'], k, ch)
a, b = (json.loads((LISTS/f).read_text(encoding='utf-8')) for f in ('a.json', 'b.json')); single = [p.split('cmn-')[1][0] for p in a if p.startswith('64k/hsk/cmn-') and len(p.split('cmn-')[1]) == 5]; by = {}
for c in single:
    if '\u4e00' <= c <= '\u9fff' and len(read(c)) == 1: by.setdefault(next(iter(read(c))), []).append(c)
used = [r[k] for r in R for k in ('p', 'q') if k in r]; rec = []; url = lambda repo, p: f'https://raw.githubusercontent.com/{repo}/{quote(p)}'
for s in sorted({r[k] for r in R for k in 'xy'}):
    f = [('syllables_1', A, f'64k/syllabs/cmn-{s}.mp3', a), ('syllables_2', B, f'mp3/{s}.mp3', b)]; c = sorted(by.get(s, []), key=lambda c: (c not in used, c))
    if c: f.append(('characters', A, f'64k/hsk/cmn-{c[0]}.mp3', a))
    for who, repo, p, names in f:
        q = next((q for q in (p, p.replace('v4', 'ü4'), p.replace('v4', 'uu4'), p.replace('v4', 'u:4')) if q in names), None)
        if q is None: print('missing', who, s, p); continue
        rec.append(dict(speaker=who, syllable=s, url=url(repo, q), file=f'{who}_{s}.wav'))
(HERE/'items.json').write_text(json.dumps(dict(words=R, recordings=rec), ensure_ascii=False, indent=0)+'\n', encoding='utf-8', newline='\n')
have = {(r['speaker'], r['syllable']) for r in rec}; from collections import Counter
print(Counter(r['use'] for r in R), Counter(r['speaker'] for r in rec), 'test characters with both readings:', {w: sum((w, r['x']) in have and (w, r['y']) in have for r in R if r['use'] == 'test') for w in ('syllables_1', 'syllables_2', 'characters')}, 'tone only:', sum(r['x'][:-1] == r['y'][:-1] for r in R if r['use'] == 'test'))

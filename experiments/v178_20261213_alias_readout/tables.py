from build import ROOT,json
r=json.loads((ROOT/'report.json').read_bytes())
c=r['cells']
cols=['name/name','name/novel','novel/name','novel/novel','name/sound','novel/sound']
def score(key):
    d=c[key]
    return str(d['correct'])+'/'+str(d['n'])
print('| 寫入 / 查詢 | 直接信號 | 選門 A/B | 選門詞 | A/B 兩目標皆對 | 詞兩目標皆對 |')
print('|---|---:|---:|---:|---:|---:|')
for col in cols:
    keys=[k+'/'+col+'/bf' for k in ('direct/letter','gate/letter','gate/word')]
    print('|',' | '.join([col]+[score(k) for k in keys]+[str(c[k]['both'])+'/'+str(c[k]['pairs']) for k in keys[1:]]),'|')
print()
print('| 條件 | BF16 | 原行序 | 翻行序 | BF16 平手 | BF16 格式錯 | FP32 輸出層 | FP32 平手 |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for mode in ('letter','word'):
    for k in [f'gate/{mode}/'+col for col in cols]+[f'hint/{mode}/name/name']:
        a=k+'/bf'
        z=k+'/fp'
        print('|',' | '.join([k,score(a),score(a+'/rev0'),score(a+'/rev1'),str(c[a]['tie']),str(c[a]['invalid']),score(z),str(c[z]['tie'])]),'|')

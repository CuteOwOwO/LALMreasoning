import json
from pathlib import Path

stats=json.loads((Path(__file__).parent/'report.json').read_bytes())['stats']
print('| 字典 / 寫入 / 查詢 | 無指派答原名 | 相容 | 衝突 | FP32 衝突 | b | α | β | α−β |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
def count(v):
    return f'{round(v*48)}/48'

for key,d in stats.items():
    if not key.endswith('/bf'):
        continue
    fp=stats[key[:-2]+'fp']
    print('|',' | '.join([key[:-3]]+[count(d[k]) for k in ('usual','agree','conflict')]+[count(fp['conflict'])]+[f'{d[k]:.2f}' for k in ('b','alpha','beta','selectivity')]),'|')
print()
print('| BF16 衝突 | 狗貓 | 牛羊 | 豬蛙 |')
print('|---|---:|---:|---:|')
for key in stats:
    if key.endswith('/bf'):
        print('|',' | '.join([key[:-3]]+[str(round(stats[key+'/'+str(i)]['conflict']*16))+'/16' for i in range(3)]),'|')

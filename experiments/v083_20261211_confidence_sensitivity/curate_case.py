"""A fully indexed example from the complete sensitivity table, not a new test."""
import json
import numpy as np
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;V81=next(HERE.parent.glob('v081_*'));V82=next(HERE.parent.glob('v082_*'))
sys.path.insert(0,str(V81))
from common import bank,sha,write

def main():
    meta=next(r for r in json.loads((V81/'manifest.json').read_text()) if r['id']=='01_34')
    q=bank('pig')[2+2*2+1];assert q['id']=='u2_1' and q['gold']==1
    ds={m:json.loads((V82/'shard1'/f'01_34_{m}.json').read_text())['raw']['original'] for m in ('text','tts')}
    from analyze import recognition,utility,distance
    rr={m:recognition(d) for m,d in ds.items()}
    example=dict(id='01_34',category='pig',description=meta['phrase'],tts_voice=meta['voice'],
        question=q['prompt'],labels=q['labels'],gold_name='Ben',program=2,inverse=1,
        decoder='FP32',recognition_tv=distance(rr['text'],rr['tts']),
        max_log_odds_delta=float(max(abs(rr['text']['odds']-rr['tts']['odds']))),
        results={},posthoc_illustration=True)
    for mode,d in ds.items():
        ans=d['answers']['u2_1'];z=np.array(ans['logits']);p=np.exp(z-z.max());p/=p.sum()
        example['results'][mode]=dict(free=d['free'],recognition=rr[mode]['sig'][:,0].tolist(),
            predicted_name=q['labels'][int(z.argmax())],correct_name_conditional_prob=float(p[1]),
            name_probs_full_vocabulary=ans['full'],candidate_mass=sum(ans['full']),
            correct_margin=float(z[1]-z[0]))
    assert example['results']['text']['predicted_name']=='Ben'
    assert example['results']['tts']['predicted_name']=='David'
    assert all(d['candidate_mass']>.9 for d in example['results'].values())
    write(HERE/'pig_case_fp32.json',example)
    text=['# 豬的文字／TTS 案例（FP32，同資料事後示例）','',
       '輸入文字及 TTS 的逐字稿完全相同：','', '> '+meta['phrase'],'',
       '題目：Ben 負責豬叫、David 負責牛叫，問誰負責本輸入。兩邊自由描述都回答 pig。','',
       '| 路徑 | 辨識1 | 辨識2 | 正確名字 Ben 的候選內機率 | Ben 的全詞表機率 | 實際最高機率的姓名 |','|---|---:|---:|---:|---:|---|']
    for m,d in example['results'].items():
        text.append(f'| {m} | {100*d["recognition"][0]:.5f}% | {100*d["recognition"][1]:.5f}% | {100*d["correct_name_conditional_prob"]:.2f}% | {100*d["name_probs_full_vocabulary"][1]:.2f}% | {d["predicted_name"]} |')
    text+=['','全詞表中，被選姓名機率分別為68.72%及62.52%，均大於50%，所以這次名字選擇也一定是全詞表第一個輸出token的argmax，不只是候選重正規化造成的錯覺。',
       '', '辨識欄是四個候選內正規化的辨識機率，不是自由生成pig一詞的機率；自由描述則是獨立無選項問題的greedy回答。有限候選和單一自由描述仍有未測到的辨識差異。',
       '', '這是開放式命名、兩題辨識與固定單步規則下的存在例；不能證明所有語意等價、普遍正確率差或一個新的推理機制。它出自事後九格敏感度分析，但輸入與FP32重測在閱讀這個案例前已固定、全部執行。',
       '', '[精確題幹、原始機率與索引](pig_case_fp32.json)']
    (HERE/'PIG_CASE.md').write_text('\n'.join(text)+'\n')

if __name__=='__main__':main()

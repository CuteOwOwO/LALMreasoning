#!/usr/bin/env python3
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    s=json.loads((ROOT/'summary.json').read_text());selected=s['selected_style']
    lines=['# v011 結果：原關係推理支線的文字控制','',
           f'完整486個dev條件，按dev選方式`{selected}`，再跑243個held-concept條件。全量生成及題目保留；未執行本版的audio推理。','',
           '| split／方式 | task | 正確 | balanced accuracy | YES／NO正確率 | 格式失敗 | 忽略位置的bag oracle命中上限 |',
           '|---|---|---:|---:|---|---:|---:|']
    for label,score in [('dev/direct',s['dev']['direct']),('dev/reasoned',s['dev']['reasoned']),('held/'+selected,s['held_concepts'])]:
        for task,r in score.items():
            lines.append(f'| {label} | {task} | {r["correct"]}/{r["n"]} | {100*r["balanced_accuracy"]:.1f}% | {r["per_truth_accuracy"]} | {r["unparsed"]} | {100*r["bag_of_names_oracle_accuracy"]:.1f}% |')
    lines += ['',f'事前audio擴展門檻是否全部通過：**{s["passes_audio_extension_gate"]}**。','',
              '門檻為每task balanced accuracy≥95%且每真值≥90%，dev與held-concept都要通過。未通過時，不能以少量文字成功題擴大audio並宣稱發現模態推理缺陷。通過也只是此文字控制可用，尚未證明任何audio機制。','',
              '完整truth table及同bag不同順序例子保留，bag oracle僅是對本均勻有限題組、忽略位置時的最佳參考上限，不是模型已用該策略的證據。這支線保留使用者要求嘗試的原想法，三模態主線並未被取代。']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))

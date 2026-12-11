"""Render summaries from measured outputs; no invented coordinates or scores."""
import json
import numpy as np
from common import *

def percent(x):return '—' if x is None else f'{100*x:.2f}%'
def ci(x,scale=100):
    if x is None:return '—'
    return f'{scale*x["mean"]:.2f} [{scale*x["ci95"][0]:.2f}, {scale*x["ci95"][1]:.2f}]'

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary=json.loads((HERE/'summary.json').read_text());assert summary['status']=='complete'
    assert json.loads((HERE/'audit.json').read_text())['complete']
    pred=summary['prediction'];colors=dict(sound='#0072B2',text='#D55E00',tts='#009E73')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(15,4.1),constrained_layout=True)
    ds=summary['per_mode']
    for i,m in enumerate(MODES):
        axes[0].bar(i-.2,ds[m]['recognized']/ds[m]['n'],width=.35,color=colors[m],alpha=.5)
        axes[0].bar(i+.2,ds[m]['utility']['mean'],width=.35,color=colors[m])
    axes[0].set(xticks=range(3),xticklabels=MODES,ylim=(0,1),ylabel='Rate',title='A  Recognition / held-rule utility')
    axes[0].text(.02,.02,'Light: recognition gate; dark: utility\nUnfiltered test fold; control-qualified rules',transform=axes[0].transAxes,fontsize=8,
                 bbox=dict(facecolor='white',edgecolor='none',alpha=.85))
    keys=['sound_vs_text','sound_vs_tts','text_vs_tts','cross_record_sound','cross_record_text','cross_record_tts']
    axes[1].barh(range(len(keys)),[summary['matched'][k]['n'] for k in keys],color='#666666')
    axes[1].set(yticks=range(len(keys)),yticklabels=[k.replace('_vs_',' / ').replace('cross_record_','Within ') for k in keys],
         xlabel='Matched pairs',title='B  Strict recognition + free naming')
    axes[1].invert_yaxis()
    if pred['status']=='complete':
        sel=pred['models']['source_heldout']['selection']
        names=['fixed_best_mode','highest_recognition','recognition_length_mode_concept','entrance','spread','middle','final','oracle']
        vv=[sel[n]['mean'] for n in names]
        axes[2].barh(range(len(names)),vv,color=['#999999']*3+['#CC79A7']*4+['#BBBBBB'])
        axes[2].set(yticks=range(len(names)),yticklabels=['Fixed route','Recognition','Strong baseline','Input mean + baseline','Input std (primary)','Middle + baseline','Final + baseline','Oracle (not deployable)'],
              xlim=(0,1),xlabel='Held-rule accuracy',title='C  Select a route before answering')
        axes[2].invert_yaxis()
    fig.savefig(HERE/'results.png',dpi=200);fig.savefig(HERE/'results.svg');plt.close(fig)
    if pred['status']=='complete':
        with np.load(HERE/'atlas_projection.npz' if (HERE/'atlas_projection.npz').exists() else ASSETS/'atlas_projection.npz') as a:
            fig,axes=plt.subplots(1,3,figsize=(13.5,4.4),constrained_layout=True)
            for ax,kind in zip(axes,('entrance','middle','final')):
                for mode in MODES:
                    ix=(a['mode']==mode)&(a['fold']==5);v=a[kind][ix]
                    ax.scatter(v[:,0],v[:,1],s=12,alpha=.6,color=colors[mode],label=mode)
                ax.set(title=kind,xlabel='Training PC 1',ylabel='Training PC 2')
            axes[0].legend(frameon=False)
            fig.suptitle('Held-out natural inputs; PCA fit on training only. Overlap is not semantic equivalence.',fontsize=11)
            fig.savefig(HERE/'atlas.png',dpi=200);fig.savefig(HERE/'atlas.svg');plt.close(fig)
    lines=['# v081 結果：自然表示、辨識匹配與推理可用性','',
       '本報告由保存的原始結果生成。3,000 個輸入全部完成；1,000 段真聲、1,000 個類別描述與其 TTS，共 781 個音訊原始來源。主結果是 fold5；模型與前期資料有重疊，不稱全新模型複現。','',
       '## 問題一：能否找到自然表示，辨識相近但規則答題不同？','',
       '| 比較（後者減前者） | 嚴配對數 | 原始來源／類別 | 正確率差（百分點，來源群聚95% CI） | 翻轉／總比較 | 強翻轉 |','|---|---:|---:|---:|---:|---:|']
    for k,v in summary['matched'].items():
        lines.append(f'| {k} | {v["n"]} | {v["sources"]} / {v["concepts"]} | {ci(v["accuracy_delta"])} | {v["flips"]}/{v["comparisons"]} | {v["robust_flips"]} |')
    lines+=['','強翻轉要求兩邊的正確姓名 logit margin 絕對值都 > .25。這是固定問題上的翻轉，不能當成表示在所有問題都較好。跨錄音配對只用辨識資料選，且每個概念內原始來源不重複；信賴區間以共享來源的連通群聚計算。不同欄目的配對彼此可能重疊，不能相加當成獨立樣本。',
        '','辨識匹配是兩個問法與有限候選的操作性檢驗；自由描述還有自動詞典誤判風險，重要案例需人工核對。即使有強例，也沒有證明完整任務資訊嚴格相同。','',
        '## 各路徑的整體表現','',
        '| 路徑 | 雙問辨識通過 | 自由描述詞典命中 | 留出規則答對（95% CI） |','|---|---:|---:|---:|']
    for m,d in summary['per_mode'].items():
        lines.append(f'| {m} | {d["recognized"]}/{d["n"]} | {d["free_name"]}/{d["n"]} | {ci(d["utility"])} |')
    lines+=['','這些是未做辨識匹配的描述性數字，不用來單獨判斷推理能力。整體比較只適用於本模型、類別與指定規則。','',
        '## 問題二：是否找到事前可預測的好用位置？','']
    if pred['status']=='complete':
        lines+=['主向量特徵只用 fold4 開發規則的 MSE 選定：`'+pred['primary_feature_selected_by_validation']+'`。其餘向量模型完整列出作探索，不按測試結果挑贏家。','']
        for split in ('source_heldout','concept_and_source_heldout'):
            sub=pred['models'].get(split,{})
            lines+=['### '+split,'','| 選點方法 | 留出規則正確率（95% CI） |','|---|---:|']
            for name,d in sub.get('selection',{}).items():lines.append(f'| {name} | {ci(d)} |')
            lines+=['','| 向量特徵 | 對固定最佳路徑增益（百分點） | 對強基線增益（百分點） | 通過事前門檻 |','|---|---:|---:|---:|']
            for name,g in sub.get('gains',{}).items():
                lines.append(f'| {name} | {ci(g["comparisons"]["fixed_best_mode"])} | {ci(g["comparisons"]["recognition_length_mode_concept"])} | {g["passes_predeclared"]} |')
        lines+=['','另外，在辨識嚴配的兩段自然聲音之間選點，避免「固定選文字」的天花板遮住同模態差異：','',
           '| 子集 | 配對數 | 主向量模型對強基線增益（百分點） | 對辨識最高者增益 |','|---|---:|---:|---:|']
        for tag,ss in pred.get('matched_within_sound_selection',{}).items():
            lines.append(f'| {tag} | {ss["n"]} | {ci(ss["primary_gains"]["recognition_length_mode_concept"])} | {ci(ss["primary_gains"]["highest_recognition"])} |')
        lines+=['','訓練只用 fold1–3 的開發規則，fold4 用開發規則挑正則化；fold5 預測新的名字／措辭。五個保留概念不參與主預測器訓練與 PCA。強基線已知模態、類別、長度與辨識 signature；其勝出會限制對高維幾何的主張。Oracle 只表示三路可選空間，不能當實際選點效果。','',
            '### 幾何診斷','',
            '| 特徵 | 訓練近似有效秩（最多64軸） | 訓練類別／來源子空間夾角（度） | 原始來源留出概念讀出 | 來源路徑讀出 |',
            '|---|---:|---|---:|---:|']
        for name,g in pred['geometry'].items():
            lines.append(f'| {name} | {g["effective_rank"]:.2f} | {str([round(x,1) for x in g["concept_source_angles_degrees"]])} | {percent(g["source_heldout_concept_accuracy"])} | {percent(g["source_heldout_mode_accuracy"])} |')
        lines+=['','有效秩由最多64個近似訓練奇異值算 participation ratio，不是完整2,048維的本徵維度。概念讀出使用20個訓練類別；不是原模型回答，也不是因果證據。主分析的入口均值／標準差與各層向量都只是完整 token 序列的有損觀測。']
    else:lines.append('預測未完成：'+pred['status'])
    examples=[(k,e) for k,d in summary['matched'].items() for e in d['examples']]
    lines+=['','## 強例與可重現性','']
    if examples:
        k,e=examples[0]
        lines+=['以下為依固定比較順序、固定配對順序出現的第一個強翻轉，沒有挑最大差距：','',
             '```json',json.dumps(dict(comparison=k,**e),ensure_ascii=False,indent=2),'```']
    else:lines+=['本輪沒有符合雙邊 margin > .25 的嚴配翻轉。']
    lines+=['','## 限制與下一步','',
       '- 這輪推理是類別條件的臨時紀錄分配，並不涵蓋所有推理操作。caption 僅包含類別所需資訊，不能用於需要細節的問題。強基線也包含聲學及表面句型／聲線特徵；內部 JSON 名稱 `recognition_length_mode_concept` 保留原代碼標記。',
       '- 文字與 TTS 的差異包括輸入通道與感知難度；source mode 可分不代表已找到抽象模態神經變數。',
       '- 此輪是自然輸入觀察，不對表示施加介入，不能宣稱因果分離出「推理神經元」。',
       '- BF16 結果中的強例仍應以 FP32 decoder 複核；若只出現邊界翻轉，應報弱證據。',
       '- 更大的樣本支援觀察自然覆蓋，並不支援描述整個高維空間的邊界；若高維特徵輸給信心／長度基線，要保留此負結果。',
       '', '[完整數值與案例](summary.json) · [原始逐點預測](point_predictions.json) · [資料與輸出稽核](audit.json) · [數學定義與推導](MATH.md)',
       '', '![結果](results.png)','','![訓練PCA上的留出點](atlas.png)']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    for name in ('results.svg','atlas.svg'):
        svg=HERE/name
        if svg.exists():svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    write(HERE/'report_provenance.json',dict(summary_sha256=sha(HERE/'summary.json'),
       analysis_sha256=sha(HERE/'analyze.py'),report_sha256=sha(__file__),
       artifact_hashes={p.name:sha(p) for p in [HERE/'RESULTS.md',HERE/'results.png',HERE/'results.svg',HERE/'atlas.png',HERE/'atlas.svg'] if p.exists()}))

if __name__=='__main__':main()

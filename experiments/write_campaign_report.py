#!/usr/bin/env python3
"""Synthesize existing results; no inference or selection by test accuracy."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
V=lambda n:next(ROOT.glob(f'v{n:03d}_*'))
def read(p):return json.loads(Path(p).read_text())
def link(n,name='REPORT.md'):return f'../experiments/{V(n).name}/{name}'
def main():
    af=read(V(13)/'summary.json');audit=read(PROJECT/'MD/campaign_audit_20261209.json');assert audit['status']=='passed'
    afr=af['selected_probes']['anchor'];afm=af['selected_probes']['content_mean']
    text=f'''# 這一輪找到什麼：同一個動物，三種表示

2026-12-09，探索性過夜研究紀錄。使用者的問題：「明明都表示一個東西，為什麼拿來推理的好用程度不同？」

**這個想法有可量測的支持。這一輪看到了：表示裡都讀得出動物種類，來源也仍然分得開；同一個模型接著答題，成績會隨輸入方式而變。造成答題差異的機制還沒被找出來。**

最清楚的行為證據來自Qwen2-Audio的文字／TTS比較：兩者說的是同一句描述，三種輸入都認對動物的固定50組裡，平衡選項位置並改用中性題幹後，文字答對57.5%，TTS答對46.0%。這是知識問答的差異，不能直接改名叫純推理能力。

## 先用白話說實驗

選九種動物，每種36個音檔，總共324個配對。每個配對有真實動物聲、描述它的文字，以及把那句文字念出來的TTS，共972個輸入條件。文件把這三種來源條件簡稱三模態；嚴格說文字／音訊是兩種模態，真實動物聲與TTS共享audio入口，來源分類也可能讀到動物聲／語音的差異。真實聲音和一句動物名稱提供的全部資訊並不相同；我們對照的共同內容是動物種類。TTS由同句文字合成，尚未人工逐檔聽驗／轉錄；測試只用一個held-out Flite voice，不能推廣到各種TTS品質或人類語音。

先在模型還沒看到問題時保存表示，再訓練很簡單的分類器，分別問「它是哪種動物？」及「它來自哪種輸入？」。接著讓原模型自己辨識動物、回答知識題。分類器讀得出來，只能證明被測資訊能由這種分類器取出，不能保證原模型在答題時已經使用它。

主模型沒有訓練，沒有做adapter。線性分類器用train訓練、validation選超參數／位置；test固定保留。每種動物train/validation/test配對數為24/6/6；測試還保留新完整文字模板和TTS聲音。自然音檔324個SHA皆不同，但原始錄音來源沒有ID，可能是同一原始來源的不同片段。

## 1. 你提出的分類器實驗：確實分得開

Qwen2-Audio問題前的共同anchor，第31層由validation選定：

| 讀取問題 | 固定test結果 |
|---|---:|
| 三模態來源分類 | 100% |
| 九種動物概念分類 | 99.38% |
| 把向量長度正規化後，來源分類 | 100% |
| 只用token長度、音訊長度、向量norm等簡單線索分類來源 | 87.65% |

所以來源可分與概念可讀可以同時成立。100%來源分類也含長度、格式等線索，不能把全部效果稱為深層語意分離。

我另外把真實聲音和TTS都只在末尾補靜音到17秒，讓兩者的audio token數、共同anchor位置及總長相同。在原本選定的anchor位置，sound/TTS仍可100%分開，動物分類也為100%。這排除了「只靠這兩類的總長／token位置就能解釋全部可分性」；聲音活動長度、頻譜、語音內容仍不同。詳見[v006]({link(6)})與[v008]({link(8)})。

同一概念分類器跨模態也有差別：第31層，文字訓練→真實聲音測試83.3%，文字→TTS74.1%；各模態只減去training均值後，變成92.6%、96.3%。早層內容平均即使能很好分類動物，跨模態轉用仍較差。這支持「讀取相容性值得研究」，不等於這個均值偏移造成問答錯誤。

## 2. 接回原模型答題：控制後仍有差異

固定54個test配對，每題做四種選項循環排列，正確內容各出現在a/b/c/d一次。題幹改成「target animal」，避免TTS人聲被理解成題目要找的發聲動物。四排列是同一題的重測，216條件不能當成216個獨立錄音。

| 輸入 | 中性題正確／216 | 正確率 |
|---|---:|---:|
| 真實動物聲 | 112/216 | 51.9% |
| 文字 | 128/216 | 59.3% |
| TTS | 103/216 | 47.7% |

文字−TTS差11.57個百分點，九概念群集bootstrap描述性95%區間為[2.31,21.30]pp。文字−真實聲音差7.41pp，區間[-1.85,17.13]pp包含零。只有九個概念，區間與資料泛化都有限；這些控制也是觀察舊test後提出的探索性分析。

再固定只看原本三模態native辨識都正確的50配對：

| 輸入 | 中性題正確／200 | 正確率 |
|---|---:|---:|
| 真實動物聲 | 101/200 | 50.5% |
| 文字 | 115/200 | 57.5% |
| TTS | 92/200 | 46.0% |

文字−TTS差11.5pp，群集描述性區間[2.94,20.92]pp。辨識皆對仍不保證內部任務資訊完全等價，也有條件化選擇偏差。原始生成／嚴格格式解析／截斷皆保存，這裡沒有只看第一個token。詳見[v007]({link(7)})、[選項位置控制v010]({link(10)})、[中性題v012]({link(12)})及[固定辨識子集]({link(12,'FIXED_RECOGNITION.md')})。

兩個方便理解、事後選出的例子：

- frog_34：文字是「This is a frog, as stated in this example.」。三模態辨識皆對。問典型身體特徵，文字四個位置都選到Webbed feet；TTS四個位置都答錯。
- hen_35：文字是「Here the animal is a hen.」。三模態辨識皆對。問典型叫聲，文字四個位置都選到Clucking；TTS四個位置都答錯。

例子用於說明，結論依全量配對分析。全部22個文字／TTS四位置總分不同的固定子集配對已保存於[逐例檔]({link(12,'fixed_recognition_discordant_examples.jsonl')})，也包含TTS較好的情況。

一個重要限制：完全不給動物資訊，只給題目／選項，也命中80/216個參考答案，有5個格式失敗。這表示題目／選項先驗很強；它不是可靠的純推理benchmark，原SAKURA知識標註也未逐題重新驗證。

## 3. 我有試著問「為什麼」，這次介入沒有成功解釋

只用training表示計算「文字均值−音訊均值」，在第8層audio內容位置加入這個方向；沒有訓練轉換器。強度只用validation動物辨識保留來選，再測test知識題，另有三個等大小隨機方向。

| 輸入 | 原辨識→介入辨識／54 | 原知識→介入知識／54 |
|---|---:|---:|
| 真實聲音 | 51→53 | 25→25 |
| TTS | 53→48 | 23→16 |

這個方向沒有修復知識差距，TTS連辨識也受損，因此不能解釋為只破壞推理。方向混有內容／格式／其他因素，隨機控制也不完美。**「讓audio往文字平均位置移動，就會更好推理」沒有得到這輪支持。** 詳見[v009]({link(9)})。

此外，同音訊末尾補靜音就會改變原生辨識／作答，雖然某些prefix probe仍能讀出動物。表示是否可被外部分類器讀取，與原模型如何使用它，需要各自測量。

## 4. 原先的關係推理想法也有保留並實測

跑了729個完整文字控制條件，包括兩對動物名稱是否相同、兩個關係是否一致，以及未見動物名稱替換。事前規定文字控制要先可靠才擴大audio。結果未過門檻，模型常請求更多資訊或沒有依格式回答；輸入render/tokenization稽核確認四個動物名稱實際都有傳入。

因此這條支線停在文字控制，不把大量拒答算成純邏輯能力為零，也不把不可靠的文字任務拿去證明audio比較差。原想法、所有失敗與完整truth table都在[v011]({link(11)})及[格式稽核]({link(11,'FORMAT_AUDIT.md')})。

## 5. 第二個本機checkpoint的複核與邊界

Audio Flamingo3也用同972輸入、同split，並保留其原生共同system prompt。權重載入無missing/unexpected/mismatched keys，每個audio都確認真的合併了audio embedding。

| view | validation選層 | 九動物test分類 | 三模態test分類 |
|---|---:|---:|---:|
| anchor | {afr['layer']} | {afr['concept']['test_accuracy']:.2%} | {afr['modality']['test_accuracy']:.2%} |
| content mean | {afm['layer']} | {afm['concept']['test_accuracy']:.2%} | {afm['modality']['test_accuracy']:.2%} |

但training每類一例的文字九選一smoke只有{af['smoke']['text']['correct']}/9嚴格正確，包含格式問題與明確概念錯誤。依事前門檻，沒有跑它的文字／audio知識差距比較；test162個native辨識輸出仍完整保存。這個checkpoint只增加表示幾何的觀察，**沒有提供行為差距的跨模型驗證**。兩者也都屬Qwen語言骨幹系譜，環境與native prompt不同。詳見[v013]({link(13)})。

## 與CV、world model文獻的關係

計算受限下的[usable information](https://arxiv.org/html/2002.10689)提供合適視角：資訊的可用性取決於可用的預測器／運算；我們沒有把一個凍結模型的正確率稱為已量到V-information。

[Mind the Gap](https://arxiv.org/html/2203.02053)提醒模態間幾何差距可與跨模態對齊共存。[DINO-WM](https://arxiv.org/html/2411.04983v2)把patch表示接到動態預測／規劃，啟發我們測「支援哪些操作」，但patch與global表示可能保存不同資訊，不能當作等資訊因果證明。CV、V-JEPA2與value equivalence的閱讀、適用範圍及方法啟發保留在[v003文獻紀錄]({link(3,'README.md')})；本輪音訊知識問答沒有因此變成world model。

## 接下來真正要分辨的事

現在已經有「來源可分」「概念可讀」「部分答題差異」三種測量。要解釋原因，下一個關鍵是找到**特定問題需要的中間變數／操作**，確認各模態都能可靠讀出，再以內容保留的交換／介入，預測或改變未見問題的答案。成功標準必須同時要求保留內容、跨問題泛化、勝過隨機／格式控制，不能只有adapter分數上升。

這輪尚未驗證這個因果鏈；目前最有根據的說法是「表示對特定讀取與答題流程的可用性不同」。不能由分類器100%就推論某種模態天然更會推理，也不能由一次均值介入失敗否定所有機制。

## 紀錄與資源

- [完整版本索引](../experiments/INDEX.md)：v001–v005前導／文獻設計，v006–v013執行與控制；新版本均有README，本次已跑模型實驗另有REPORT，原始程式與輸出保留。
- [完整性稽核](campaign_audit_20261209.json)：972配對條件／split、來源與TTS SHA、三批共2916個activation檔SHA與有限值、所有行為條件數／parser重算、程式SHA及rotation gold內容對應均通過。
- 大型activation／TTS／padding檔在RLG99本機`/mnt/local/i_Angus/lalm_reasoning/v006`、`v008`、`v013`；工作區保存路徑與SHA，尚未建立可攜大型資產備份。
- 實際使用RLG99 GPU2，單模型依序執行、18.5GiB allocator上限。RLG00唯讀檢查發現兩張GPU已有i_Angus帳號工作，沒有新增工作或停止程序。
- [Qwen執行環境](runtime_20261209.json)；AF3的環境、manifest來源revision、config SHA、loading info與相容性失敗在v013。沒有下載新模型或訓練主模型。
'''
    (PROJECT/'MD/overnight_findings_20261209.md').write_text(text)
    print('Wrote',PROJECT/'MD/overnight_findings_20261209.md')
if __name__=='__main__':main()

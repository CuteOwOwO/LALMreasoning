# v014 — 自辨識再作答：文字重編碼、保留音訊及內容對照

日期2026-12-09 Asia/Taipei。父版本v007/v012。狀態：2160條件完成，分析與完整性稽核通過。見[REPORT.md](REPORT.md)及[白話判讀](INTERPRETATION.md)。

## 問題與前版限制

使用者確認並授權實測「丟audio，模型自己辨識動物，再把它自己的動物資訊交回去作答」。v007已有初步自辨識重編碼增益，但使用舊題幹，沒有完整選項位置平衡；也無法分辨丟掉audio、提供明確名稱及額外文字格式等因素。本版沿用v012中性題幹及四選項循環，直接測此方法，另檢查保留audio加上同一自辨識資訊是否仍有效。不訓練adapter或主模型。

## 資料與條件

固定54個既有test配對、sound與tts兩種audio來源，各4個選項排列。每來源54×4=216條件，兩來源合計432；每個條件做以下五種處理，共2160筆。沒有新增獨立錄音，已看過的test上做探索性控制。

第一階段：直接引用v007同模型／同audio的九選一辨識完整輸出。名稱由模型預測字母映射而來，不用gold修正；不依知識題效果篩樣本。新執行以每個概念第一個test配對的兩來源共18個辨識及18個直接問答重跑做parity稽核。重跑如有correctness不一致，停下分析差異，不能默認舊cache完全可比。

第二階段使用全新context，不保留第一輪對話：

| 條件 | 第二階段內容 | 目的 |
|---|---|---|
| direct | 原audio＋同一道中性知識題 | 完全相同條件引用v012原始生成 |
| self_text | 只有`The target animal is a {預測名稱}.`＋同題 | 直接測自辨識→文字再答，不帶audio |
| audio_self | 原audio＋完全相同的自辨識文字＋同題 | 是否保留audio仍可使用文字動物資訊 |
| audio_generic | 原audio＋`The target animal is an animal.`＋同題 | 控制額外文字／格式，不提供具體類別；不能稱所有token完全相同 |
| audio_rotated | 原audio＋把預測動物循環替換成下一類的文字＋同題 | 觀察答案對提供名稱的敏感性；不是以gold製造錯誤 |

循環替換固定為cat→cow→crow→dog→frog→hen→pig→rooster→sheep→cat。若原辨識錯誤，rotated可能剛好為真，全部保留並另報一致性；不得把rotated全部稱成錯誤動物。若辨識unparsed，使用generic文字回退，不刪除樣本。

audio_self/generic/rotated的計算記帳也計同一份第一階段辨識，即使generic不使用內容。跨呼叫不共享KV或對話歷史；因此「多做一次但丟掉結果」不會改變direct第二階段輸出，無須重複製造同一條件。self_text相同文字／問題可精確cache共享，保存來源；不能將共享輸出當獨立樣本。

## 事前判準

1. 主要比較self_text−direct與audio_self−audio_generic，分來源報全部54配對的四位置平均、配對救回／傷害、九概念群集描述性95%區間；不挑最好test模板或強度。
2. 正方向且描述性區間不跨0才稱這批資料有較清楚增益；區間跨0則稱不確定，不能用來證明等價或無效果。
3. 若只有self_text有效而audio_self無效／低於self_text，表示丟掉audio或第二階段的輸入結構值得進一步分解，不能直接稱幾何不相容。
4. 若audio_self優於generic且rotated改變答案，支持提供的類別內容在這種提示下影響作答；不證明原native運行使用同一內部變數。
5. 固定v007三來源皆辨識正確的50配對作補充，並報每來源辨識成功子集；主結果仍保留全部54。辨識成功不是內部資訊等價證明。
6. raw response／生成tokens／格式失敗／截斷／input token／第一階段與第二階段成本分開保存。錯誤辨識也不使用gold修正。原知識題標註與先驗限制沿用v012，不稱純推理benchmark。

## 模型、來源與算力

凍結Qwen2-Audio-7B-Instruct，revision `0a095220c30b7b31434169c3086508ef3ea5bf0a`；v007原生preamble、system移除方式、完整greedy生成max64及同一parser。第二階段統一名稱句是本版新prompt，不把v007舊重編碼分數當作本版結果。

資料v012 manifest與v007 recognition，SHA及各自程式SHA在metadata。主環境`/home/i_Angus/angus_MAI/.venv-research/bin/python`。只用RLG99 GPU2，啟動前檢查free>19.2GiB、allocator上限18.5GiB；不使用RLG00、不停止其他工作。第一次唯讀GPU檢查GPU2有636MiB程序，隨後程序已結束；正式啟動仍需重新檢查。

## 實際執行命令

```sh
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /home/i_Angus/angus_MAI/.venv-research/bin/python -u experiments/v014_20261209_self_identify_recode_controls/run.py > experiments/v014_20261209_self_identify_recode_controls/run.log 2>&1
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /home/i_Angus/angus_MAI/.venv-research/bin/python experiments/v014_20261209_self_identify_recode_controls/analyze.py > experiments/v014_20261209_self_identify_recode_controls/analysis.log 2>&1
```

## 結果／失敗／下一步

結果已完成，見REPORT.md與INTERPRETATION.md。每筆原始生成與provenance存records/；完成後產生REPORT.md，不修改已完成v007/v012。依條件差異決定需分解音訊干擾、名稱提示或原任務品質；不能只因方法提高分數就宣稱機制已解釋。

## 2026-12-09 執行更新

啟動前GPU2為4MiB、無其他compute程序，通過19.2GiB門檻。18辨識＋18直接知識題回答與舊版完全一致，parity_audit.json保留逐筆回答。主執行session58755，postprocess等待metadata完成後跑analysis，session6307。條件與判準不因中途分數更改；原設計README副本保存protocol_snapshot.md。

方法與Concept Bottleneck Models、Socratic Models的概念關係及差異，見[RELATED_WORK.md](RELATED_WORK.md)。文獻核對在執行中完成，沒有改動條件與事前判準。

## 2026-12-09 完成記錄

2160條件、1528新第二階段生成、200精確cache、432引用v012；另36條件parity生成，回答完全一致。模型執行465.1秒、峰值17041878528 bytes。全部輸入名稱依預測而非gold；audit重建1728提示與108音檔SHA通過。

主結果audio_self：sound60.6%、TTS63.0%，direct51.9%／47.7%；generic50.9%／48.1%。audio_self對direct與generic兩來源全量主比較皆正區間；self_text真實聲音增益區間跨0、TTS為正。固定50辨識皆對子集的真實聲音audio_self−direct區間仍跨0，因此保留不確定性，不將全量結果宣稱普遍機制。詳細數字與限制見INTERPRETATION。

已執行audit命令：
```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /home/i_Angus/angus_MAI/.venv-research/bin/python experiments/v014_20261209_self_identify_recode_controls/audit.py
```

GPU模型程序已結束，未停止其他工作；結束時GPU2已有其他程序，不將其稱為整卡空閒。final_resource_check.json保存只讀快照。

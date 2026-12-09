# v008 — 固定音訊總長度，控制模態分類的格式線索

日期2026-12-09 Asia/Taipei。父版本v006/v007。狀態：已完成972輸入萃取與分析，見[REPORT.md](REPORT.md)。

## 為什麼做

v006的三模態可分與概念可讀同時成立，但長度／norm也能分辨不少來源。這版保留同樣324配對、模板、聲音與split，將真實聲音及TTS都只在末尾補零到同一個總長度（至少10秒，若任何原檔較長則全體選更長整秒），不截斷、不重複內容。文字條件不變。

這固定兩種audio路徑的input IDs數量、audio token位置、mask長度與共同anchor位置，檢查speech與natural sound的表示可分性是否仍存在。它不控制實際活動聲音長度、頻譜、說話內容、音色；也不讓文字與音訊長度相同。自然聲音和描述不是全資訊等價。

## 方法與判準

沿用v006凍結Qwen2-Audio、34層×2view萃取及相同probe分析。文字activation完全相同，重用v006已完成的檔案並記provenance；648個audio/TTS狀態重新計算。shared anchor仍在問題之前。

主要關注sound-vs-TTS pairwise分類在相同audio token長度下是否仍高，及九概念讀取是否保留。再將原始資料training的probe直接測新padding test，檢查可分性是否只是原長度分布。模型推理變化另開後續版，不能從本版probe宣稱因果推理機制。

沿用原來train/validation/test，不重新挑選樣本。padding不保證各層表示或辨識不變。只對語意要求是動物概念的題目，額外末尾靜音可視為不改標註的控制；對節奏／時長任務不適用。

## 執行

大型檔案在`/mnt/local/i_Angus/lalm_reasoning/v008`。`run.py prepare`建資料，`run.py extract`以固定SHA的v006萃取實作執行，`analyze.py`使用同版分析；wrapper記錄來源SHA，不修改已完成v006程式。等v007釋放GPU、再次確認空間後才啟動。

結果見REPORT.md，前版原始結果保留。

## 2026-12-09 完成記錄

共同長度實際為17秒；648audio重新萃取、324text精確重用。相同audio結構長度下，anchor31的sound/TTS分類仍100%。

執行紀錄在本資料夾的`run.log`／`metadata.json`（v008使用`extraction.log`／`extraction_metadata.json`），詳細分析與限制見REPORT.md。

實際階段：`run.py prepare`、`run.py extract`、`analyze.py`、`compare.py`。執行者為`experiments/overnight_controller.py`，完整env與命令見其程式及`experiments/overnight_controller.log`。GPU命令共用README v007的CUDA_VISIBLE_DEVICES=2與offline／4thread限制。

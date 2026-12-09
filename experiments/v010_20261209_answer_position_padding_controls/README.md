# v010 — 選項位置與靜音padding的行為控制

日期2026-12-09 Asia/Taipei。父版本v007/v008。狀態：已完成972條件，見[REPORT.md](REPORT.md)。

v007有三模態行為差距，v008固定長度後模態仍可分。這版檢查兩個替代解釋，不訓練模型或adapter。

## A. 選項完整循環平衡

固定v007的test54配對，將四個原選項作0/1/2/3個位置循環位移，維持題幹及選項內容。每一題的正確內容會各出現在a/b/c/d一次，三模態共同使用同一重排。rotation0直接引用已完成v007結果；其他三種排列實際完整生成。輸出letter轉回原選項內容，報四種排列的平均正確率與答案內容的一致性。

若差距在四位置平均後消失，不能繼續把原差距全解釋為概念讀取或推理；若仍存在，只排除這個特定字母／順序偏好解釋。不同排列可能改變題目難度／attention，這是控制而非完整機制證明。

## B. 同一聲音末尾補靜音

以v008的17秒音訊回答原始rotation0問題，另做相同九選一辨識。文字條件完全不變，引用v007。比較原始與padding在固定pair的救回／傷害、以及原先辨識成功子集。v008已表明第31層prefix概念probe可跨原資料→padding test可靠讀取；不能因此省略原生辨識測量。

padding保留原聲音而新增無聲區段，但同時改變有效audio token數、問題位置及注意力等；若作答變化，不能只歸因於其中一項。這批題目的任務概念是動物種類，靜音不改標註；不外推至節奏／時長問題。

## 評分與限制

沿用v007完整greedy生成、64新tokens、同一prompt與明確選項parser。原始回答、token、選項重排與gold映射全部存檔。test原樣重用，此為已觀察資料上的探索性控制，不宣稱新獨立測試。以base pair和概念群集報告，不把重複排列當獨立錄音。

執行前確認GPU2空間，等v009釋放後才啟動；不使用RLG00。結果見REPORT.md。

## 2026-12-09 完成記錄

702個實際新生成、270條件精確引用v007。四選項位置平均後文字132/216、真實聲音110/216、TTS101/216；重排不可當216獨立錄音。

執行紀錄在本資料夾的`run.log`／`metadata.json`（v008使用`extraction.log`／`extraction_metadata.json`），詳細分析與限制見REPORT.md。

使用以下命令，由controller依序呼叫，沒有重疊載入模型：
```sh
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /home/i_Angus/angus_MAI/.venv-research/bin/python -u experiments/v010_20261209_answer_position_padding_controls/run.py
```
分析命令：`/home/i_Angus/angus_MAI/.venv-research/bin/python experiments/v010_20261209_answer_position_padding_controls/analyze.py`；CPU thread限制同上。

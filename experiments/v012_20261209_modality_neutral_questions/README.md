# v012 — 模態中性題幹：排除TTS被當成「發聲者」的歧義

日期2026-12-09 Asia/Taipei。父版本v007/v010。狀態：已完成864新生成條件及分析，見[REPORT.md](REPORT.md)。

## 動機

檢查v007的test錯例時，發現原SAKURA題幹常稱「錄音中發出聲音的動物」。對真實動物聲與命名動物的TTS，這句話可能指涉不同對象；雖然共同preamble已說明target animal，仍需更直接的控制。不能把這個歧義當成已證實的表示推理障礙。

## 控制

保留同54配對、文字／TTS／真實音檔、所有選項與gold。依題幹原意將54題歸入care/behavior/physical/movement/reproduction/vocalization/diet/taxonomy八類，用不含audio、sound、recording的固定target-animal題幹改寫。改寫不包含目標動物名字或答案；每一模態使用完全同一題。原題→新題與分類在manifest存檔供審查。

仍做四種循環選項重排，共54×3模態×4=648個條件，全量重新生成，沒有引用舊題答案作新題答案。改寫原意已逐題看過54個stem，選項與標註不作人工修正；原資料可能有知識歧義，這版不消除所有標註問題。

另加216個question-only條件：同題同選項但不提供動物描述，僅量參考標註的命中與格式失敗，檢查題目／選項的先驗有多強。此條件沒有足夠資訊回答，不能把其命中率稱為真正任務能力；共同preamble仍存在，也可能導致拒答。資料另存question_only_manifest，主要三模態manifest保持648筆。

## 事前判讀

比較v010原題與本版同一pair／modality／rotation，報救回與傷害，另報四位置平均的文字／TTS／真實聲音差距。若差距大幅縮小，原結果有相當提示／指涉依賴；若仍存在，也只排除這個特定措辭解釋。v006問題前表示完全不變，因此若作答因題幹變動，表示可用性應視為表示×問題×讀取方式的關係，不能只給embedding一個固有推理分數。

這個控制是在觀察舊test後提出，屬探索性解釋檢查，非全新獨立驗證。不重新挑選正確題目，結果不利也完整報。等前面GPU工作完成才啟動。

## 2026-12-09 完成記錄

648中性題+216question-only。文字128/216、真實聲音112/216、TTS103/216；question-only80/216參考命中。追加固定原辨識成功50配對分析，見FIXED_RECOGNITION.md。

執行紀錄在本資料夾的`run.log`／`metadata.json`（v008使用`extraction.log`／`extraction_metadata.json`），詳細分析與限制見REPORT.md。

使用以下命令，由controller依序呼叫，沒有重疊載入模型：
```sh
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /home/i_Angus/angus_MAI/.venv-research/bin/python -u experiments/v012_20261209_modality_neutral_questions/run.py
```
分析命令：`/home/i_Angus/angus_MAI/.venv-research/bin/python experiments/v012_20261209_modality_neutral_questions/analyze.py`；CPU thread限制同上。

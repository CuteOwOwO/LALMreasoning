# v007 — 把三模態表示接回辨識／知識推理

日期2026-12-09 Asia/Taipei。父版本v006。狀態：已完成972輸入的完整辨識／知識問答與分析，見[REPORT.md](REPORT.md)。

使用者希望先做真實聲音／文字／TTS的分類器分析，也要求保留原本想法。本版是接續支線，不以順序題取代主線。資料沿用v006的324個配對、972個輸入及既定train/validation/test。

## 設計與事前判準

同模型、同描述、同音檔，對每個輸入問兩件事：九選一動物辨識，以及原SAKURA該片段的multi_instruction知識題。所有模態共用相同提示，明確說明目標動物可由文字／語音命名或由自然聲音表達，避免把TTS的人聲誤當題目要找的動物。問題出現在v006的中性anchor之後；先驗證token前綴不變，才能把v006的內容表示與此運行連結。

生成完整回答，要求選項字母；保留所有token、截斷與格式失敗。規則解析僅接受明確選項，不將first-token的受限argmax冒充自由生成答案。解析失敗計錯並另報率。既有題意或標註有歧義的樣本保留並標註，不因模型答錯而刪除。

另把模型自己辨識出的動物（非標註）填回同一個文字模板，再回答同一推理題。若該文字與原文字條件完全一樣，直接引用同條件確定性輸出並記下cache來源；其他預測實際跑模型。不使用test標註生成這個條件。這是有額外辨識步驟的兩階段baseline，計入額外計算，不視為純embedding機制證明。

## 分析

報全部資料及固定test，按概念群集、不把三模態／同錄音當獨立樣本。報文字對／聲音錯及反向的配對次數，及三模態均辨識正確的同一子集。這個辨識篩選仍不保證完整資訊等價，且可能帶有選擇偏差。

與v006的probe相連：先用validation選定位置／特性，再在test看概念可讀、模態可分是否仍伴隨推理差異。不使用同批test的正確率挑層再宣稱驗證。沒有差距、只有辨識差距、格式錯誤解釋差距，都會是有用的否定結果。

## 命令與執行

```bash
cd /home/i_Angus/angus_LALM
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
 /home/i_Angus/angus_MAI/.venv-research/bin/python -u \
 experiments/v007_20261209_trimodal_reasoning/run.py --limit 9
# 檢查原始回答、parser歧義與prefix一致性後，以同程式省略--limit跑全量；跳過相同九筆。
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
 /home/i_Angus/angus_MAI/.venv-research/bin/python -u \
 experiments/v007_20261209_trimodal_reasoning/run.py
```

逐筆結果即時原子寫入`records/`，完成後才生成全量`predictions.jsonl`。完整生成、最多64新tokens，截斷保留旗標。工具session97175已完成，metadata.json與REPORT.md保存全量分數。

## 原先規劃與後續完成狀態

初始規劃是依結果考慮train-only模態均值方向的診斷性干預、同概念不同模態donor控制，或原本的關係推理支線；不直接訓練adapter，也不因模態可分就稱其造成推理差距。

## 2026-12-09 完成記錄

972筆原始逐例輸出完整；固定test54配對與三模態辨識皆對50配對分開報。v009完成均值介入；v010/v012完成位置與題幹控制，解讀應以後續控制為準。

執行紀錄在本資料夾的`run.log`／`metadata.json`（v008使用`extraction.log`／`extraction_metadata.json`），詳細分析與限制見REPORT.md。

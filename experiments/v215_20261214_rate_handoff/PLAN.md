# v215 把任務改成語速比較

2026-12-14 台北。以 v196 選出的 32 位 up/down 說話者，沿用 v182 的語速問句與同低音高的快慢音檔。每題測兩種音訊順序和兩種 A/B 映射。凍結權重。預先固定音訊進前文的第 19–23 層，以及移除或恢復第 26–27 層的文字到答案；另測早、晚各五層的直接音訊讀取。乾淨 X/Y 各需至少 22/32 來源的四排列合成方向正確。未通過時只將介入結果作診斷。主要看乾淨基準通過後，第 19–23 層 Y 到前文能否使輸出移向 Y，其 26–27 的移除與恢復是否同時排除零。前後等長窗口及最後位置直接取得 Y 為對照。

RLG00 repo 根目錄執行 `CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v214_20261214_sentence_handoff/measure.py experiments/v215_20261214_rate_handoff rate`。

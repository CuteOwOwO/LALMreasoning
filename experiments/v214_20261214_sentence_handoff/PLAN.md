# v214 真人短句是否重現第 26–27 層的文字傳遞？

2026-12-14 台北。沿用 v209 32 位 LibriSpeech 說話者的 ±500 cents 短句，原序以 +500 作 X，−500 作 Y，每組交叉音訊順序和字母映射。這些說話者測過加法，尚未用於 v211–213 的傳遞判準。凍結權重、音高問句與 v203 第 19–23 層指派。保留 v213 的純文字路徑干預。選擇窗口 26–27 與第 27 層來自 v213。分別只關閉、只恢復這些層，並以 24–25 和 28–29 為兩個等寬對照。另保留直接供最後位置及 Q＋M 原始證據路徑。全窗關閉應精確重現 X。四排列的乾淨 X/Y 各需至少 22/32 個來源方向正確。主要比較以所有 32 個來源、配對 bootstrap 2,000 次量移除和恢復 26–27 的方向性效果，並報乾淨兩邊首選都答對的子集。

RLG00 repo 根目錄執行 `CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v214_20261214_sentence_handoff/measure.py experiments/v214_20261214_sentence_handoff sentence`。

# v211 直接音訊干預是否先影響作答位置？

2026-12-14 台北。父版 v203。沿用 64 個開發來源與其四個排列、v188 對齊輸入、凍結 Qwen2.5-Omni-3B。以 v203 第 19–23 層的反向音訊，對照只供應末尾換行位置、只供應音訊後的 33 個非最後文字位置。逐層保存末尾殘差狀態的讀出分差、同題乾淨反向狀態投影與干預差距。層號自零開始。Logit Lens 僅用於描述中間讀出。

將乾淨反向模型或只換最後位置模型在第 18、23、28、34、35 層的最後位置殘差，移入同題原始模型繼續運算。自體第 23 層及完整反向第 35 層移植須逐位重現 A/B logits 與全詞表首選。只換最後、只換文字條件須重現 v203。主要比較第 23 層時的翻轉方向、下游是否保留，以及乾淨反向供體是否比只換最後位置供體改答更多。用末尾殘差的差距和後段移植作為敏感度對照。解讀限於上述干預、模型及聲學任務。

命令在 RLG00 repo 根目錄執行。CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v211_20261214_pitch_answer_state/measure.py > experiments/v211_20261214_pitch_answer_state/run.log 2>&1

# v217 留出驗證挑出的 attention heads

2026-12-14 台北。從 v216 的開發分數先固定 4 頭（兩個最強頭與另外兩頭）。在 v196 的 32 位說話者，測前二、前四的恢復和移除；各與同層同數目的非入選頭比較。恢復即在其餘位置使用乾淨 X 的前文 K/V 時，只讓選定頭使用受干預的前文。移除則僅讓選定頭讀乾淨前文。主比較配對說話者重抽 2,000 次。另量入選頭相對 26–27 層所有頭的效果比例。所有模型權重凍結。

RLG00 執行 `CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v216_20261214_head_screen/measure.py heldout experiments/v217_20261214_head_validation`。

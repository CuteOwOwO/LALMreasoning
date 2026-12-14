# v217 留出驗證挑出的 attention heads

2026-12-14 台北。從 v216 的開發分數先固定 4 頭（兩個最強頭與另外兩頭）。在 v196 的 32 位說話者，測前二、前四的恢復和移除；各與同層同數目的非入選頭比較。恢復即在其餘位置使用乾淨 X 的前文 K/V 時，只讓選定頭使用受干預的前文。移除則僅讓選定頭讀乾淨前文。主比較配對說話者重抽 2,000 次。另量入選頭相對 26–27 層所有頭的效果比例。所有模型權重凍結。

RLG00 執行 `CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v216_20261214_head_screen/measure.py heldout experiments/v217_20261214_head_validation`。

## 完成結果

32 位留出說話者、128 個排列。54 個原始雙對排列中，正常傳遞或恢復第 26–27 層全頭均 43/54。只恢復排名前四頭為 31/54，同層匹配四頭 2/54。正常傳遞時移除前四頭降至 14/54，移除匹配四頭為 44/54。只恢復前二頭為 15/54，匹配二頭為 1/54。前四與匹配四的平均恢復效應差 .13861，95% 說話者配對區間 [.08854,.19296]。移除效應差 .14048，區間 [.08978,.19595]。端點精確一致。

分析使用 `OPENBLAS_NUM_THREADS=1 python3 experiments/v216_20261214_head_screen/analyze.py experiments/v217_20261214_head_validation heldout`。入選身份、匹配頭、模型 revision 及來源見 [runtime.json](runtime.json)。[分差與區間](summary.json)

2026-12-14 補充。執行碼選取的匹配對照是同層排名最靠後的未入選頭，因此數值表示入選頭相對低開發分數頭的差異。v222 加入預先固定的隨機非入選頭。

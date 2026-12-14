# v216 逐頭追查第 26–27 層的文字傳遞

2026-12-14 台北。沿用 v213 的 24–27 層恢復設定。前文於第 19–23 層讀 Y，末尾位置只在指定頭能利用修改過的前文。其他頭、其他層用乾淨 X 的前文 K/V 重算末尾 attention。逐個測第 26–27 層的 query heads。另測該頭在正常傳遞下的單獨移除及 26–27 全頭恢復。前 16 個 v188 批次作開發（32 說話者），依移除及恢復的平均有向分差排前 4 頭。全窗安慰劑須精確回到 X。排名及層內選擇固定後才可進 v217，使用同層同數目的其他頭作匹配對照。層內排名不等於獨立機制。

RLG00 執行 `CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v216_20261214_head_screen/measure.py dev`。

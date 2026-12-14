# v216 逐頭追查第 26–27 層的文字傳遞

2026-12-14 台北。沿用 v213 的 24–27 層恢復設定。前文於第 19–23 層讀 Y，末尾位置只在指定頭能利用修改過的前文。其他頭、其他層用乾淨 X 的前文 K/V 重算末尾 attention。逐個測第 26–27 層的 query heads。另測該頭在正常傳遞下的單獨移除及 26–27 全頭恢復。前 16 個 v188 批次作開發（32 說話者），依移除及恢復的平均有向分差排前 4 頭。全窗安慰劑須精確回到 X。排名及層內選擇固定後才可進 v217，使用同層同數目的其他頭作匹配對照。層內排名不等於獨立機制。

RLG00 執行 `CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v216_20261214_head_screen/measure.py dev`。

## 完成結果

16 個 v188 開發批次，32 人、128 個排列。第 26–27 層各有 16 個 query heads，共 32 個單頭，每個分別量選擇性移除與恢復。全關閉和每頭原樣保留在所有批次精確重現兩個端點。依兩個效應的平均選出（層，頭）(26,0)、(27,1)、(26,5)、(27,7)，平均有向影響依序為 .02687、.02143、.01689、.01645。這些排名來自開發資料。[完整排名](summary.json)

分析命令為 `OPENBLAS_NUM_THREADS=1 python3 experiments/v216_20261214_head_screen/analyze.py experiments/v216_20261214_head_screen dev`。

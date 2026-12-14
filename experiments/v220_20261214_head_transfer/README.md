# v220 由短詞音高挑出的頭能否遷移？

2026-12-14 台北。固定使用 v216 選出的頭與 v217 的同層匹配方式。測試語速短詞（v215）、真人短句音高（v214）兩組各 32 位說話者。保留相同錄音、問句及第 19–23 層前文干預。只比較全頭、26–27 層全頭、全關閉、四個選定頭與四個匹配頭的恢復，以及同一組頭的移除。主要報告選定頭相對匹配頭的配對分差與相對 26–27 全頭的恢復比值。選擇固定，不用這兩組輸出調整。

RLG00 以凍結 Omni、batch=8，執行 CUDA_VISIBLE_DEVICES=0（sentence）或 1（rate） OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v220_20261214_head_transfer/measure.py MODE。

## 完成結果

兩組各 32 人，無變更入選頭。語速短詞的 42 個乾淨雙對條件，正常 36 個改答，第 26–27 層全頭恢復 33 個，入選四頭恢復 24 個，同層低開發分數四頭 2 個。真人音高短句的 48 個乾淨雙對條件，正常及第 26–27 層全頭恢復均為 44 個，入選四頭 24 個，同層低分四頭 0 個。兩組相對低分配對對照的有向恢復差分別 .03544 [95% CI .01166,.05800] 及 .23079 [.12876,.33818]。兩組全關閉均逐批精確重現 X。相對第 26–27 層全頭的平均分差恢復幅度，語速為 80.6%，音高短句為 71.6%。

實際在 RLG00 GPU 1 依序完成兩組。從 repo 根目錄執行以下命令。

```sh
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v220_20261214_head_transfer/measure.py rate > experiments/v220_20261214_head_transfer/rate.log 2>&1
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v220_20261214_head_transfer/measure.py sentence > experiments/v220_20261214_head_transfer/sentence.log 2>&1
OPENBLAS_NUM_THREADS=1 python3 experiments/v216_20261214_head_screen/analyze.py experiments/v220_20261214_head_transfer/rate heldout
OPENBLAS_NUM_THREADS=1 python3 experiments/v216_20261214_head_screen/analyze.py experiments/v220_20261214_head_transfer/sentence heldout
```

[語速結果](rate/summary.json) · [音高短句結果](sentence/summary.json)

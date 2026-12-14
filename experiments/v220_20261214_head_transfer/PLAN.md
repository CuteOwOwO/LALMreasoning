# v220 由短詞音高挑出的頭能否遷移？

2026-12-14 台北。固定使用 v216 選出的頭與 v217 的同層匹配方式。測試語速短詞（v215）、真人短句音高（v214）兩組各 32 位說話者。保留相同錄音、問句及第 19–23 層前文干預。只比較全頭、26–27 層全頭、全關閉、四個選定頭與四個匹配頭的恢復，以及同一組頭的移除。主要報告選定頭相對匹配頭的配對分差與相對 26–27 全頭的恢復比值。選擇固定，不用這兩組輸出調整。

RLG00 以凍結 Omni、batch=8，執行 CUDA_VISIBLE_DEVICES=0（sentence）或 1（rate） OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v220_20261214_head_transfer/measure.py MODE。

# v123 回填事件描述

2026-12-12 事前設計。父版 v121。固定 7B 和 v121 三路辨識達 .90 的 194 段錄音。先單獨讓同模型自由生成一則事件短語，再在原錄音後、原問句前加一行描述。每段比較自行產出的文字、正確類別、另一類別、通用中性句及原表無新增行的 v121 基準。正確及矛盾文字為對應兩類短語，中性詞有相同欄位標頭與句子框架，詞數容許有差異。生成使用 greedy、最多 16 token，只截第一行。不把詞是否正確當資料選取門檻。各錄音完全交叉兩列序、兩欄序和兩班別。主要看事件列與班別欄首 token 正確率各自變動，另看錯誤描述是否把答案拉往其所指事件。95% 區間按類別對重抽。自產文字來源是獨立問答，回填是額外提供文字及計算。可證明 prompt 改動的效果，無法由此定位原模型內部表示。

ESC-50 revision e3e2a63ffff66b9a9735524551e3818e96af03ee。v121 音源、金標及輸出逐段核對。模型 Qwen2-Audio-7B-Instruct 0a095220c30b7b31434169c3086508ef3ea5bf0a，BF16/SDPA，seed 1231212。預期 194 次生成與 6,208 次回填作答。

## 命令

本資料夾執行 `python3 freeze_templates.py`。在 RLG00 透過 v122 的 `CUDA_VISIBLE_DEVICES=0 bash followups.sh 0` 執行以下流程，兩次模型載入前各自重查 GPU。

```sh
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=/mnt/local/i_Angus/mai-latent-venv/bin/python
"$p" -u captions.py > captions.log 2>&1
"$p" freeze.py
"$p" -u ../v122_20261212_intro_and_query/run_batches.py . audio 0 1 > audio.log 2>&1
python3 analyze.py
```

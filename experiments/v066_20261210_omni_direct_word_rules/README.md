# v066 直接終點詞的規則測試與 Omni 多入口選點

[設計與判準](protocol.md)。已完成，結果見下方。

## 2026-12-10 完成

凍結 Qwen2.5-Omni-3B，用 v064 的 160 組 × 五來源與 16 具名控制，各問 34 個條件，合計 27,744。模型、資料、環境、seed、原始媒體來源與 split 詳見 [v064](../v064_20261210_omni_crossmodal_rules/README.md)。各分片的 runtime 記錄實際主機、卡號與雜湊。兩族的原生直接終點詞陽性控制，單步通過程式 1、4，兩步零個通過；原生只有一個留出程式可看。以正反指派的兩次模型查詢做差分，單步通過 0、1、2、4、6，其中 4、6 是留出。附加具名模板在兩個留出程式有 100% 與 66.67% 的落差。

以兩次查詢評分，五選一的入口選點器在留出單步題為 97.27%，對開發折最佳固定文字 89.84%，差 7.42 點、來源與程式重抽的 95% 區間 [0.00, 20.14] 點。限真聲／照片則為 95.31% 對固定照片 93.75%。區間含零、留出程式只有兩個且模板敏感。轉 v068 改做有原生控制支持的自然物主規則。[完整評分與每筆選點](summary.json)

版本目錄中執行下列命令。PY 為 v064 記錄的對應主機 Python，全部推論 CUDA BF16。分片 0、2 分別在 RLG00 卡 0、1，分片 1 與控制在 RLG99 卡 3。使用現有結果時，可只重做 CPU 評分。

```sh
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -u run.py 0 --controls
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -u run.py 0
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -u run.py 1
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -u run.py 2
OPENBLAS_NUM_THREADS=1 "$PY" evaluation.py
```

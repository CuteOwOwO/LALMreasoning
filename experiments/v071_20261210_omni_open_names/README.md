# v071 五種來源，讓 Omni 自己說它看見什麼

父版 v064/v068。2026-12-10，執行前登記。前版兩個問題均列出四個物種，本版在沒有選項與答案開頭時，獨立問兩次「哪種動物」，保存逐字生成。採 v064 全部開發 fold 1/2 及測試 fold 4/5，合計 128 組 × 5 入口，另有白圖、靜音、空字串。相同凍結 Qwen2.5-Omni-3B Thinker 與原生位置。greedy 最多 12 tokens。事前固定英語物種／同義詞與其聲音的字典，兩題都命中同一物種才記為辨識，含其他已列物種、否定與不確定詞計失敗。報分母、逐來源、狗的異類誤報與空白；這僅約束兩個語言行為。對共享 manifest 和預測做 hash。開發折結果供 v072 取種子，測試折只描述自然輸入。沒有模型訓練。

## 2026-12-10 完成

在 RLG99 GPU 3 確認沒有 compute process 後，使用凍結的 Qwen2.5-Omni-3B Thinker（revision f75b40e3da2003cdd6e1829b1f420ca70797c34e，torch 2.8.0+cu128，seed 721210），對 640 個天然或渲染入口和 3 個空白，各做兩次逐 token 生成。保留 1,286 個完整輸出（每個最多 12 tokens）。資料、音檔和影像 hashes 沿用 [v064](../v064_20261210_omni_crossmodal_rules/README.md)；本次逐來源輸出 hashes 在 [summary.json](summary.json)。

| 來源 | 留出 64 組雙問正確 | 其中 16 組狗 | 其他 48 組雙問均誤認狗 |
|---|---:|---:|---:|
| 真聲 | 61 | 16 | 0 |
| 照片 | 56 | 14 | 2 |
| 文字 | 64 | 16 | 0 |
| TTS | 63 | 16 | 0 |
| 印字圖 | 64 | 16 | 0 |

共有 53/64 組五路皆命中；狗 14/16。白圖、靜音第一問皆提到狗，第二問分別答無特定生物與魚；空文字第一問拒答，第二問答龍。原 v064 四選一有額外信心門，11/16 與本版 14/16 衡量不同辨識標準。語意評分為詞典；自由回答可以含未收錄犬種／鳥名。這輪可支持這些原始輸入的物種命名，但不能只問一題就證明未知點是狗。[留出每組狗及空白逐字結果](summary.json)

在本版本目錄執行。下列環境指 RLG99。

```sh
PY=/home/i_Angus/angus_MAI/.venv-research/bin/python
CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -u run.py
OPENBLAS_NUM_THREADS=1 "$PY" report.py
```

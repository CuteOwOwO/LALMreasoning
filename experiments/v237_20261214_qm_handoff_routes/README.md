# v237 在第二階段因果分離問句、映射、及其餘前文

2026-12-14 台北。固定 v233 同題與各模型的第一和第二階段窗口。v235 是問句與映射各自取得的音訊；本版讓整段前文在第一階段讀反向供體，在第二階段按前文區段控制最後位置讀到的文字 K/V。三區由 v235 的 tokenizer 對齊方式識別。只移除指定區段時，其餘讀取保持自然；只恢復指定區段時，該區段僅在已封存的第二階段窗恢復，其餘層和其餘前文讀乾淨 X。保留全關閉的精確端點及只恢復整窗。固定 16 個留出來源對。主要比較 Q-only 及 M-only 復原占整窗的分差比例，報來源對配對區間。四排列的首選翻轉亦保留。先以其他家族 Voxtral、AF3 測試。

## 完成結果

兩模型的 16 組留出來源對均有 64/64 乾淨雙對排列。兩者全關閉逐批精確驗收。下表的百分比相對於各模型已選四層窗的所有前文恢復分差。

| 模型 | 只回復 Q | 只回復 M | 只回復其餘 | M-only 改答 | 留下全部但關掉 M |
|---|---:|---:|---:|---:|---:|
| Voxtral | −.13% | 91.1% | 3.3% | 34/64 | 1/64 |
| Audio Flamingo 3 | −.8% | 72.7% | 22.8% | 5/64 | 0/64 |

Voxtral 的整窗恢復 36/64，AF3 整窗 24/64，正常傳遞分別 38/64、51/64。AF3 的 M-only 恢復大部分平均分差，但只翻轉五題，顯示剩餘路徑對硬閾值有影響。原題的兩段逐字稿位於 M。v236 改其位置的實驗干預的是前段聲學取得；此處報的是原提示下的後段傳遞，兩者的結果分開解讀。

RLG00：GPU 1 Voxtral、GPU 0 AF3，環境沿用 v233。執行 `CUDA_VISIBLE_DEVICES=INDEX OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v237_20261214_qm_handoff_routes/measure.py MODEL`。分析 `OPENBLAS_NUM_THREADS=1 python3 experiments/v237_20261214_qm_handoff_routes/analyze.py`。[區間與逐條件結果](summary.json)

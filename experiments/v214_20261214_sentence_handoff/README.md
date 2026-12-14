# v214 真人短句是否重現第 26–27 層的文字傳遞？

2026-12-14 台北。沿用 v209 32 位 LibriSpeech 說話者的 ±500 cents 短句，原序以 +500 作 X，−500 作 Y，每組交叉音訊順序和字母映射。這些說話者測過加法，尚未用於 v211–213 的傳遞判準。凍結權重、音高問句與 v203 第 19–23 層指派。保留 v213 的純文字路徑干預。選擇窗口 26–27 與第 27 層來自 v213。分別只關閉、只恢復這些層，並以 24–25 和 28–29 為兩個等寬對照。另保留直接供最後位置及 Q＋M 原始證據路徑。全窗關閉應精確重現 X。四排列的乾淨 X/Y 各需至少 22/32 個來源方向正確。主要比較以所有 32 個來源、配對 bootstrap 2,000 次量移除和恢復 26–27 的方向性效果，並報乾淨兩邊首選都答對的子集。

RLG00 repo 根目錄執行 `CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v214_20261214_sentence_handoff/measure.py experiments/v214_20261214_sentence_handoff sentence`。

## 完成結果

2026-12-14 台北完成。32 人的乾淨合成方向兩邊分別 26/32、24/32，兩者通過門檻。48 個乾淨雙對排列中，改答 44/48。令第 26–27 層最後位置改回讀原版前文後為 1/48，只保留這兩層為 44/48。全來源平均分差的移除效應 .29729，95% 配對區間 [.16980,.42935]；恢復效應 .29820，[.16893,.43550]。等寬對照第 24–25、28–29 層單獨恢復各只有 0、1 個改答。只恢復第 27 層為 21/48。全窗隔離精確重現 X。

準備短句時，沿用 v208 編碼函式對中性參考的對齊檢查。首次啟動在前檢停止，之後修正入口的模組匯入名稱並保留日誌。成功命令與分析如下。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v214_20261214_sentence_handoff/sentence.py experiments/v214_20261214_sentence_handoff > experiments/v214_20261214_sentence_handoff/run_aligned.log 2>&1
OPENBLAS_NUM_THREADS=1 python3 experiments/v214_20261214_sentence_handoff/analyze.py experiments/v214_20261214_sentence_handoff
```

[逐條件分差與區間](summary.json) · [資料雜湊與執行環境](runtime.json)

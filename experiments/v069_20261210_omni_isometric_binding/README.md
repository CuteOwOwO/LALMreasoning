# v069 可逆入口在原生物主綁定規則上的表現

[事前條件](protocol.md)。38,080 個條件與逐筆審核已完成。

## 2026-12-10 完成

以 v065 同一個封存基底、v068 已通過物主陽性控制的題目，160 個真聲 × 7 臂 × 34 問共 38,080 條件。各臂的物種辨識與題目重算。留出 64 段中 62 段有至少兩個非恆等臂通過原生信心嚴配，其中狗 16、貓 15、蛙 16、鳥 15；達預設覆蓋量。identity 與 v068 真聲各候選 logit 最大差為零。A+0.35 相對移動量中位 9.56%，校驗以 FP32 計算逆旋轉的相對誤差最大 5.60e−8，入口轉 BF16 後最大 0.00167，對指定參照距離的最大相對誤差 0.00033。近似資訊等價限於這個固定變換與精度。[數學與資料來源](../v065_20261210_omni_isometric_audio/protocol.md)

在原生物主的四個留出程式、兩種指派，364 個嚴配的介入／原版配對共 2,912 次二選一。2,810 次同向且無平手；87 次至少一邊平手；15 次兩邊排序完全相反（5 改對、10 改錯；蛙 12、鳥 3；涉及 8 段、7 個原始來源）。狗與貓沒有嚴格翻轉。兩邊 logit margin 絕對值都大於 0.25 的翻轉數亦為零；因此 v070 對所有 15 次做 FP32 數值複核。原版 BF16 的例子在 [matched_cases.json](matched_cases.json)。

入口選點器在物主題 88.87%，原版與開發最佳固定臂各 88.38%。相對原版 +0.49 點，98.75% 區間 [−1.04, 2.41] 點；相對固定臂 98.75% 區間 [−1.02, 3.53] 點。64 段中 40 段七臂的平均物主準確率全部相同；即使事先知道四個程式的答案，事後挑每段最佳臂亦只有 90.04%。選中及固定臂均嚴配的 60 段中，入口選點 90.42%、原版 90.10%、固定臂 90.52%。沒有通過雙基線 5 點的選點判準。原生兩步住處只有一個留出程式通過控制，兩查詢校正另列表。保留 fold 3 只用通過的開發程式，32 段／26 來源，原版單次物主 78.91%。

在版本目錄用各主機的 v064 Python 環境與相同資料、seed 641210、同一模型 revision。依序列出三個分片，分片 0 在 RLG00 卡 0，1 在 RLG99 卡 3，2 在 RLG00 卡 1；啟動前均讀取該卡行程。分析只讀原始預測與雜湊。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -u run.py 0
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -u run.py 1
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -u run.py 2
OPENBLAS_NUM_THREADS=1 "$PY" analyze.py
OPENBLAS_NUM_THREADS=1 "$PY" case_audit.py
OPENBLAS_NUM_THREADS=1 "$PY" validation.py 69
```

[全部候選與誤差](summary.json) · [未調參驗證折](validation.json) · [數值複核](../v070_20261210_omni_flip_precision/README.md)

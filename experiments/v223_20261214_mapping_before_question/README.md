# v223 將選項映射和問句交換順序

2026-12-14 台北。重做 v219 的音高／語速交叉證據聯合介入，交換提示中的選項映射和問句，兩段仍置於音訊之後。比較 v219 原順序與本版，同題同音訊同答案映射，逐路徑量主效應，再各自在聯合運算前封存加法預測。原本 Q 可經因果注意力影響後方 M；交換順序重新安排這個文字順序。兩者仍可能透過後續位置間接交互。主要比較 P／R 交叉兩格的分差預測誤差，並報乾淨 X 基準與端點驗收。聲學證據與模型權重沿用 v219。

RLG00 執行 CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v223_20261214_mapping_before_question/measure.py。

## 完成結果

32 人，先封存再跑 2,304 筆聯合干預，96 個對角線驗收為零。交換次序後，音高任務 X 的四排列合成方向由 v218 同一順序基準的 27/32 降到 18/32；語速由 19/32 變成 18/32。音高題 Q 與 M 的單獨干預 RMS 從 .1903、.1736 變為 .0705、.0247。P／R 衝突組的加法 RMSE .02376，較強單路 .02289，MSE 差 95% CI [−.000054,.000144]。原本問句在前時為 .04094 對 .08571。交換後絕對加法誤差仍低，兩個單路基線與乾淨表現同時改變。語速乾淨能力同樣偏低。不可把結果直接當成交換先後消除了語意交互作用。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v223_20261214_mapping_before_question/measure.py > experiments/v223_20261214_mapping_before_question/run.log 2>&1
OPENBLAS_NUM_THREADS=1 python3 experiments/v223_20261214_mapping_before_question/analyze.py experiments/v223_20261214_mapping_before_question
python3 experiments/v223_20261214_mapping_before_question/solo_magnitude.py
```

分析初次輸出因 NumPy 整數不能直接序列化中斷，修正型別後重算，保留部分分析輸出。模型原始資料與封存 SHA 檢查通過。[完整分析](summary.json)

# v219 問句與選項得到不同聲學屬性的反向證據

2026-12-14 台北。在 v218 的同一組錄音下，讓問句 Q 和選項 M 各自在第 19–23 層讀 X、P、R 或 Y。P 只反轉音高排序，R 只反轉語速排序，Y 兩者反轉。原輸入固定 X（同一端同時較高、較快）。分別用音高或語速問句。凍結模型。先執行 X 與六種單區段替換，封存對全部九組聯合介入的加法預測與較強單路基線，才跑聯合介入。主比較是 Q=P、M=R 及 Q=R、M=P 兩組，其餘七組量預測的外推範圍。保留兩種音訊順序與兩種答案映射。評估所有 32 人、每題四排列及說話者重抽。兩路合用同一音訊時須逐筆重現原本單供體的聯合位置交換。

RLG00 執行 `CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v219_20261214_disagreeing_features/measure.py`。

## 完成結果

32 位說話者，兩種任務，先封存 2,304 筆預測，才跑同數量聯合 forward。雙方同供體的 96 個批次條件驗收全部誤差為零。音高問題的 P／R 交叉條件，256 個排列中加法吻合 241，較強單路 228，分差 RMSE .04094 對 .08571。MSE 差 −.00567，95% 說話者配對 CI [−.01005,−.00276]。音高全部 1,152 筆為 1,091 對 1,003，RMSE .04441 對 .11421。語速交叉條件為 240 對 221，RMSE .02530 對 .03796。語速的預測目標是模型首選與分差，其乾淨聲學基準在 v218 只達 19/32。

執行分析 `OPENBLAS_NUM_THREADS=1 python3 experiments/v219_20261214_disagreeing_features/analyze.py`。見 [預測封存](seal.json)、[端點驗收](audit.json) 及 [所有結果](summary.json)。

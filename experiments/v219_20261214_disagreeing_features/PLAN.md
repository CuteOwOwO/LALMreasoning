# v219 問句與選項得到不同聲學屬性的反向證據

2026-12-14 台北。在 v218 的同一組錄音下，讓問句 Q 和選項 M 各自在第 19–23 層讀 X、P、R 或 Y。P 只反轉音高排序，R 只反轉語速排序，Y 兩者反轉。原輸入固定 X（同一端同時較高、較快）。分別用音高或語速問句。凍結模型。先執行 X 與六種單區段替換，封存對全部九組聯合介入的加法預測與較強單路基線，才跑聯合介入。主比較是 Q=P、M=R 及 Q=R、M=P 兩組，其餘七組量預測的外推範圍。保留兩種音訊順序與兩種答案映射。評估所有 32 人、每題四排列及說話者重抽。兩路合用同一音訊時須逐筆重現原本單供體的聯合位置交換。

RLG00 執行 `CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v219_20261214_disagreeing_features/measure.py`。

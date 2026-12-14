# v236 Voxtral 的逐字稿角色與順序對照

2026-12-14 台北。v235 Voxtral 的原版詞句比對在衝突格裡加法略劣於較強單路；選項區藏有兩個逐字稿，問句則只描述任務。重做同一音檔、說話者對與 Z。將兩段候選逐字稿列於問句，映射只標 A/B 分別代表先列或後列的逐字稿。兩個順序保有相同文字和選項意義，其一 Q 在 M 前，其二 M 在 Q 前。比對 v235 的原版（逐字稿放於 M）。每個布局都以獨立封存的單路效果預測同一布局的雙路結果，並比較乾淨 X/Y 與問句/映射的單路效果。用於區分逐字稿角色改變與 Q/M 左右次序的效應。此為看過 v235 發現後設計的診斷，不主張預先指定。所有替換窗口維持 v232–235 的固定模型窗。

## 結果

16 來源對，各布局保留相同初始 Z 音訊，並各自先封存全部單路預測。兩個布局雙方同供體的驗收均精確通過。

| Voxtral 提示 | 乾淨兩向各正確 | Q 效應 RMS | M 效應 RMS | 衝突加法 RMSE | 較強單路 RMSE |
|---|---:|---:|---:|---:|---:|
| 逐字稿列在選項（v235） | 64/64（v228 相同單錄音題） | .3501 | 4.4195 | .5168 | .3395 |
| 逐字稿列在問句，問句先 | 51/64 | 1.6008 | .1747 | .1768 | .1570 |
| 逐字稿列在問句，映射先 | 31/64 | 1.1520 | .2370 | .1888 | .2915 |

任務訊息移到 Q 時，較大的單路效應由 M 換成 Q。在固定文字、交換位置後 Q 仍較大。映射先的加法 RMSE 較低，配對 MSE 差區間 [−.07325,−.02686]，但首選吻合 126/128 對較強單路 128/128，且乾淨逐字稿任務降至接近機率。問句先的 MSE 差區間 [−.00757,.01904]。因此將映射先結果當作特定干預輸出的診斷，不能由預測誤差優勢推論穩健聲學理解。

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v236_20261214_voxtral_qm_prompt_order/measure.py both
OPENBLAS_NUM_THREADS=1 python3 experiments/v236_20261214_voxtral_qm_prompt_order/analyze.py
```

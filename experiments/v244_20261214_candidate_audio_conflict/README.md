# v244 兩個候選逐字稿接收相反聲音

2026-12-14 台北。沿用 v238 的兩種候選排列、映射及提示布局，與 v235 的三段定長來源。受體音訊是候選皆無法匹配的 Z。在 Voxtral 原選的 L9–13，分別將第一個與第二個候選的逐字稿 token 接到 X 或 Y 的音訊 K/V。各候選可讀對應自己、對應另一候選或維持 Z。先記各單路效果並封存雜湊，再跑雙路。主分析只用兩個相衝的供體組合，其餘雙路同供體作控制。檢查全關與原 Z 相符。以每個來源對為統計單位，比較加法和較強單路 RMSE、交互作用、與單路效應是否依規則交換一起反向。四排列保留兩種映射與兩種候選順序。首選一致率以全詞表首選記錄，並報 A/B 符號分類。

若單路同時很強且符號相反才可檢驗強證據抵消。若少數樣本達到此條件，保留覆蓋與原始效果，v245 的強度分析按單路實測位移篩條件。

狀態為預先設計，執行結果見 README。

## 完成結果

16/16 個來源區塊完成，逐塊的單路雜湊與事先封存預測全部核對。Z→Z 及同供體拆分端點精確通過。相反供體的兩種排列各納入每提示配置 128 筆。

| 提示順序 | 加法 RMSE | 較強單路 RMSE | 加法減較強單路 MSE 的 95% 區間 | A−B 符號吻合 |
| --- | ---: | ---: | ---: | ---: |
| 問句先 | 0.205 | 0.415 | [−0.237, −0.050] | 123/128 |
| 規則先 | 0.291 | 0.496 | [−0.307, −0.052] | 127/128 |

兩路單獨變化均超過 0.5 logits、方向相反且較小對較大比值至少 0.5 的子集，問句先 16/128、規則先 21/128。此子集加法和較強單路 RMSE 分別為 0.412 對 0.924，以及 0.476 對 0.952。

單臂效果平均依真規則校正符號後，問句先的兩種映射皆為正（第一候選 0.438、0.186；第二候選 0.641、0.391）。規則先的反轉映射下兩者皆為負（−0.350、−0.271），正向映射下仍為正（0.424、0.322）。因此同一個規則先提示族在聲音效果依真規則錯向時，兩條聲學證據仍能提高聯合 logit 的預測。A−B 符號預測是干預後輸出的描述，沒有把人為矛盾錄音賦予唯一正解。固定兩個供體強度，此版仍未完整拆開尺度與平衡度，後續用 v245 掃強度。詳見 [summary.json](voxtral/summary.json)。

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v244_20261214_candidate_audio_conflict/measure.py --output experiments/v244_20261214_candidate_audio_conflict/voxtral
python3 experiments/v244_20261214_candidate_audio_conflict/analyze.py experiments/v244_20261214_candidate_audio_conflict/voxtral
```

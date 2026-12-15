# v273 逐字稿選擇中的候選 Key

2026-12-15 台北。父版 v246/v267/v271。v271 首個完成模型顯示正常供體的 K-only 足以改答，V 與跨層 Q 更新的量較小。為了比較不同模型在同任務中被哪種來源帶動，三個模型在 v271 的 16 對真人錄音題測相同固定 W。以明確字元邊界分段，按每筆候選順序把前文分為原錄音所對的候選、反向供體所對的候選、其他前文。每次只變最後位置對選定來源的 K、V 或兩者。主比較固定 W，K-only 可由兩候選聯合收回多少全前文 K-only 效應，以及只移植原答案候選或新答案候選的效果。兩候選聯合、其餘前文、全前文與自換為對照，另測固定乾淨 Q。紀錄每窗用 FP32 診斷計算的平均 query-head attention mass 相對自換的改變，不以 attention 分析代替干預。基線跨版本逐位核對。使用 v271 同素材，不視為額外獨立複驗。

## 完成結果

三個模型各 16 對真人錄音、64 排列。全 X 自換通過，原生 X/Y、全前文 K-only、V-only、KV 與 v271 逐題一致。下表是作答 Q 自然更新時，只交換前文 K 的反向位移。候選行包括字母標籤和文字。

| 模型 | 原錄音的候選 | 供體錄音的候選 | 兩候選一起 | 其餘前文 | 全前文 | 兩候選佔全前文效應 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Omni-3B | 3.753 | 3.131 | 6.173 | .527 | 6.302 | 98.0% [97.7,98.2] |
| Voxtral | 3.352 | 3.092 | 6.145 | .605 | 6.629 | 92.7% [91.0,94.3] |
| Qwen2-Audio | 2.378 | 2.304 | 4.824 | .295 | 5.383 | 89.6% [88.8,90.4] |

只換兩候選改答 64/64、46/64、28/62，交換其餘前文皆零。當 W 中的作答位置 Q 固定為原版，兩候選 K-only 效果仍為 6.120、6.285、5.700 logits，改答 64/64、42/64、29/62。這個操作只改該層 K；保留該層同一受體的 V，其他層繼續計算。固定 Q 下把兩候選 K 轉向反向供體，在三模型均可見若干層的平均 attention mass 朝供體候選移動。例如 Omni L24 約減原候選 6.64 個百分點，增另一候選 6.56 個百分點。平均 attention mass 是描述性診斷，干預分差提供因果作用，兩者未細分同一行的字母和實際逐字稿。

兩路對首選的影響有模型差異。Voxtral 單換原候選改答 30/64、單換反向候選 3/64；Qwen2-Audio 分別 4/62、22/62。兩路以 logit 相加仍有殘差（依序 −.711、−.299、+.143），所以不以選擇結果來排序哪個候選永遠較重要。

```sh
# RLG00，MODEL 使用 omni、voxtral 或 qwen2_audio。
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v273_20261215_candidate_key_roles/measure.py MODEL
python3 experiments/v273_20261215_candidate_key_roles/analyze.py MODEL
```

Voxtral 使用 `PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages`。逐題輸出附 attention mass 資料。各模型目錄另含模型和資料雜湊、環境與分析。

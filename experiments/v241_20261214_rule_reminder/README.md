# v241 規則置後與重複的行為修復

2026-12-14 台北。v238 中規則在前時，兩種映射下聲音都偏向文字中先出現的候選。沿用 v238 Voxtral 和原句，在同題比較原規則在前、末尾重複規則、在末尾放等 token 長度的無關句子、在末尾重複候選，並對照只把規則挪到後方的 v238。等長以實際模型輸入驗收。主要指標為兩種規則的聲音分差是否重新反轉，以及兩個相反規則能否在同一音檔都答對。單純偏某答案字母無法通過兩個指標。對規則重複、無關文字以及候選重複各自記錄輸出與長度。

## 完成結果

| Voxtral 規則置前 | 答對 | 同錄音兩種規則都答對 | 兩種候選順序都依規則反轉 |
| --- | ---: | ---: | ---: |
| 原始 v238 | 64/128 | 4/64 | 0/16 |
| 等長無關文字 | 62/128 | 2/64 | 0/16 |
| 重複候選 | 63/128 | 3/64 | 0/16 |
| 重複規則 | 83/128 | 19/64 | 0/16 |

128 題的重複規則與無關文字輸入長度逐題一致。重複規則後平均規則效果由等長對照的 0.238 增至 0.680 logits，平均第一候選位置效應由 2.629 降到 1.043。這是部分恢復。命中分差方向門檻仍有兩種候選順序的限制。只把規則移到後面的 v238 問句先有 110/128 答對及 16/16 的雙候選順序反轉。資料與指標見 [summary.json](voxtral/summary.json)。

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v241_20261214_rule_reminder/measure.py --output experiments/v241_20261214_rule_reminder/voxtral
python3 experiments/v238_20261214_candidate_mapping_factorial/analyze.py experiments/v241_20261214_rule_reminder/voxtral
```

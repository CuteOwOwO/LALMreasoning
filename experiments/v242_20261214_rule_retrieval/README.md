# v242 直接查規則與作答的分離

2026-12-14 台北。v239 請 Voxtral 用數字描述 A 的映射，全詞表首選皆落在格式外。本版保持 v238 完整候選、音訊、規則與順序，分別問「第一句要回覆哪個字母」及「A 指哪一個候選」。第一種直接讓模型用熟悉的 A/B 格式回答。第二種要求使用 first/second，並貪婪生成最多 8 個 token。先檢查是否首次出現 first 或 second，若兩者都出現則列為無法判讀。兩種問法都不需要辨識音訊。另看規則查詢同題可答、位置辨識同題可答，且原 A/B 題答錯的數量。不同輸出請求可改變模型計算，此版量行為可存取性，後續介入才直接測使用哪段讀取。

狀態為預先設計，執行結果見 README。

## 完成結果

| 查詢方式 | 問句先 | 規則先 |
| --- | ---: | ---: |
| 哪個字母代表第一句 | 62/128 | 71/128 |
| A 代表第幾句 | 71/128 | 26/128 |
| 原配置中辨識和兩種規則查詢全對 | 36/128 | 20/128 |
| 前項合格但原 A/B 作答錯誤 | 11/36 | 7/20 |

第二種自然作答仍有不可判讀輸出（42/128、96/128）。整體缺乏兩種提示順序都能穩定提取規則的證據。表中三項通過但答錯的子集屬行為診斷，受到額外提示與篩選。逐題包含原始文字首選。參見 [summary.json](voxtral/summary.json)。

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v242_20261214_rule_retrieval/measure.py
python3 experiments/v242_20261214_rule_retrieval/analyze.py
```

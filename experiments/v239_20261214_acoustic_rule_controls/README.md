# v239 音訊、文字與分開作答的控制

2026-12-14 台北。v236 的聲音影響仍在，但原始 A/B 規則在提示前段時不可靠。沿用 v238 的同樣錄音與完整交叉。文字對照直接給相同的逐字稿，保留候選與映射排列。另以相同錄音和候選直接答 1 或 2 來檢查候選辨識，並從相同完整輸入追問 A 代表第幾個候選來檢查規則可查詢性。輸出自然 logits 與全詞表首選。各診斷的輸出格式和任務負擔有差異，只用於定位可用資訊。重點比較音訊與文字的配對規則效應落差，以及兩個分開的作答任務與完整 A/B 任務的分數。

## 完成結果

直接播放音訊問第一或第二句，Voxtral 答對 63/64。直接提供逐字稿時，問句先 128/128，規則先 69/128。文字組 16/16 與 0/16 在兩種候選順序下均呈現規則要求的分差方向。原始音訊相同配置為 110/128 與 64/128。提示順序失效可在純文字觀察到。音訊與文字輸入變換會改變前綴及位置，全數比較以配對描述為主。

規則查詢的全詞表首選 256/256 使用其他格式（A 188、The 53、B 15），其 1/2 二選一亦接近機率。此診斷留下答案格式混淆，獨立規則查詢需要用可接受的自然詞重測。詳見 [summary.json](voxtral/summary.json)。

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v238_20261214_candidate_mapping_factorial/measure.py voxtral --conditions text position rule_query --output experiments/v239_20261214_acoustic_rule_controls/voxtral --design experiments/v239_20261214_acoustic_rule_controls/PLAN.md
python3 experiments/v238_20261214_candidate_mapping_factorial/analyze.py experiments/v239_20261214_acoustic_rule_controls/voxtral
```

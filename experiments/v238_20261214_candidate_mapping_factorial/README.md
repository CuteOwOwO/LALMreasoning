# v238 候選順序與答案規則的完整交叉

2026-12-14 台北。v236 的候選文字順序固定，規則在前時兩種映射下的聲音分差都為正。本輪使用同一批 16 個來源對及凍結的 Voxtral，在每對交叉播放哪段、候選順序、映射與提示順序，共 256 次。先比對原候選順序的 v236 logits 及全詞表首選。程式沿用 v233 模型載入及 v227 音檔來源與驗證，直接讀模型最後 prompt 位置的 logits。

對每個提示順序與候選順序，計算兩段音訊對 A−B 分差的差 D，統一為候選第一句減第二句。比較兩種規則下的 D。主要指標為每對錄音在兩種候選順序下是否均出現規則要求的方向反轉。若兩種映射均為正，且交換候選後仍然朝第一個候選，符合預設位置映射。另報實際首選答對和規則配對答對。對每個來源對加權相同，預定用 5,000 次來源對配對重抽描述區間。這是沿用 v236 音檔的診斷。獨立因素與新錄音複驗分開處理。

模型 revision、權重 hash、資料 hash、seed 與環境寫入 runtime.json。保存全詞表首選、A/B 原始 logits、prompt 與每題正確答案。

## 完成結果

Voxtral 問句先 110/128 答對，16/16 對錄音在兩種候選順序下都隨映射反轉。規則先 64/128，0/16 隨映射反轉，16/16 兩種候選順序都固定偏向先列候選。以來源對重抽，規則效果（兩規則的聲音分差差值除以二）分別為 4.371 [3.861, 4.916] 和 0.301 [0.223, 0.381] logits。全詞表答對使用實際首選，同錄音與候選順序下兩種映射都答對為 46/64 和 4/64。

原候選順序的 v236 首選吻合 63/64 和 62/64，單字母 logit 最大誤差 0.375。此版用 native 完整 forward，v236 用 decoder 重建，未強制使用同樣分批。原配置的聲音分差方向與 v236 一致。原候選順序與互換順序的詳細數字見 [summary.json](voxtral/summary.json)。獨立錄音驗證在 v240。

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v238_20261214_candidate_mapping_factorial/measure.py voxtral --output experiments/v238_20261214_candidate_mapping_factorial/voxtral --design experiments/v238_20261214_candidate_mapping_factorial/PLAN.md
python3 experiments/v238_20261214_candidate_mapping_factorial/analyze.py experiments/v238_20261214_candidate_mapping_factorial/voxtral --check-v236
```

# v260 跨答案符號移植交互作用向量

父版本 v257/v258/v259。用同題 WXYZ 供體估計中心化向量，加到 ABCD 受體第 27 層最後提示位置。供、受體的四個答案 token 全部不同。對齊同段錄音、同候選位置與映射的抽象排列，向量範數匹配同符號受體自己的交互向量。所有選擇在看結果前固定，見 [PLAN.md](PLAN.md)。

| 來源 | 重映射答對／480 | 普通映射答對／80 | 受體正解對預設分差增量 |
| --- | ---: | ---: | ---: |
| 原生 ABCD | 4 | 80 | 0 |
| 同符號 ABCD | 31 | 80 | +0.214 |
| 跨符號 WXYZ，規則對齊 | 29 | 80 | +0.233 |
| 跨符號 WXYZ，同錄音錯規則 | 27 | 80 | +0.218 |
| 跨符號 WXYZ，不同錄音 | 2 | 80 | −0.088 |
| 隨機方向 | 3 | 80 | −0.001 |

跨符號相比原生，答對率提高 5.21 個百分點，說話者配對區間 [+3.54,+6.88]。相比同錄音錯規則只提高 0.42 個百分點，區間 [−0.83,+1.88]。對齊規則的向量，讓受體正解對錯規則指定字母的分差多升 0.117 logits，[0.096,0.138]。兩個跨符號條件均未出現供體字母作為全詞表首選。支持同錄音訊號可移植，部分規則資訊反映在輸出分差。正確率增益有相當部分也可用同錄音錯規則取得。此輪不能據此主張已移植完整抽象規則。

原生結果與 v259 同批次完全一致，零向量端點通過。RLG00 GPU 1。雜湊與固定條件見 [runtime.json](runtime.json)。保存 [逐題結果](scores.jsonl) 與 [配對分析](summary.json)。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v259_20261215_interaction_patching/patch.py cross
python3 experiments/v260_20261215_cross_symbol_interaction/analyze.py
```

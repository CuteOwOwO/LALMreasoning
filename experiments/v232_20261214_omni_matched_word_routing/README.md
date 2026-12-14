# v232 Omni 在同一單錄音逐字稿題的路徑

2026-12-14 台北。沿用 v228/v230 的逐字稿內容、錄音、選項映射、6 組開發與 16 組留出，加入 Qwen2.5-Omni-3B。沿用 Omni 原生三軸 position IDs、v182 的 FP32 分差讀出。凍結權重。開發掃 4–8、9–13、14–18、19–23、24–28 的供體窗口，照 v228 以前文可讀供體時的位移選窗，再測留出。主要比較只讓音訊後前文讀反向 K/V 與只讓最後作答位置讀反向 K/V，保留全層驗收與乾淨對照。

## 結果

兩個乾淨方向的首選皆 64/64。六個開發對選中第 19–23 層，與 Omni 先前音高／語速窗口相同；外部模型在相同詞句任務的窗口為 Qwen2-Audio 與 Voxtral 9–13、AF3 14–18。只讓 Omni 的前文讀取反向音訊時，留出最終改答 19/64，從原始方向平均分差 4.30954 降至 .96733。只讓末尾直接讀反向為 0/64，前文比末尾多往反轉方向 3.33637（95% 配對區間 [3.02438,3.66249]）。原始及全層供體的重播驗收為零誤差。留出首批原生 logits 與重播的最大差 .06221，詞表首選四筆相同。Omni 的窗口在此五窗設計沒有隨詞句題前移。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v232_20261214_omni_matched_word_routing/measure.py
OPENBLAS_NUM_THREADS=1 python3 experiments/v227_20261214_qwen_word_routing/analyze.py experiments/v232_20261214_omni_matched_word_routing
```

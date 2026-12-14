# v230 逐筆音訊編碼後重做 AF3 的原生單錄音路徑

2026-12-14 台北。v228/v229 使用 Transformers 5.3.0，短音訊批次的 projector 輸出先保留約兩倍於 placeholder 所需的向量，forward 再把整批向量搬至全部 placeholder。這使第二筆起可能取到不屬於該筆的音訊向量。此版維持 v228 AF3 的錄音、兩個逐字稿選項、全資料和干預。逐筆走原生模型取得 decoder inputs_embeds；確認每個批次音訊遮罩一樣，再將已對齊的 decoder 輸入疊成批次。用原生逐筆輸出主要候選的最大分差及首選驗證重播。額外查看第一個留出批的音訊 projector 數與 placeholder 數，以及原生四筆輸入的候選 logits。

用 v208 六個開發來源對選五層窗口，固定後在 v209 16 對測全位置、只最後與只前文位置。兩種 X/Y 方向至少各 12/16 的四排列分差方向正確才解讀機制。保留 v228 同一模型的舊結果及程式，該版 Qwen2-Audio 與 Voxtral 的結果不經 AF3 音訊 encoder。

## 完成結果

同一前處理下，每筆短錄音有 87 個音訊 placeholder，舊版 AF3 native forward 在遮罩後仍提供 175 個編碼向量。四筆批次攤平後填入，第一筆留下的多餘向量會佔到後續錄音的欄位。第一個開發批次，批次與逐筆原生 forward 的 A/B 候選 logits 最大差 4.5。取用正確錄音的方法是先在 native 模型逐筆生成 decoder embeddings，再將已正確對齊的 embeddings 放進同一 decoder 批次。[逐筆與批次驗收](alignment_audit.json)

六個開發來源對選中第 14–18 層。留出組兩個乾淨方向均為 64/64，四排列合成方向各 16/16。全位置或只前文讀反向的條件都使 51/64 改答，只最後位置讀取時為 0/64。兩個讀取位置條件的平均位移差 5.20117，95% 說話者對配對區間 [4.85151,5.58789]。原版、全層供體的 decoder 端點精確通過；留出首批逐筆 native 與 decoder 批次重播首選一致，最大候選 logit 差 .125。這是 v228 相同的單錄音逐字稿比對任務，該版的 AF3 結果以本版更正。

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/af3_7d4bae6/deps CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v230_20261214_af3_isolated_word_routing/measure.py
OPENBLAS_NUM_THREADS=1 python3 experiments/v227_20261214_qwen_word_routing/analyze.py experiments/v230_20261214_af3_isolated_word_routing
```

[逐條件結果](summary.json)

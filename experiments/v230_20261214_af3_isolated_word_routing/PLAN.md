# v230 逐筆音訊編碼後重做 AF3 的原生單錄音路徑

2026-12-14 台北。v228/v229 使用 Transformers 5.3.0，短音訊批次的 projector 輸出先保留約兩倍於 placeholder 所需的向量，forward 再把整批向量搬至全部 placeholder。這使第二筆起可能取到不屬於該筆的音訊向量。此版維持 v228 AF3 的錄音、兩個逐字稿選項、全資料和干預。逐筆走原生模型取得 decoder inputs_embeds；確認每個批次音訊遮罩一樣，再將已對齊的 decoder 輸入疊成批次。用原生逐筆輸出主要候選的最大分差及首選驗證重播。額外查看第一個留出批的音訊 projector 數與 placeholder 數，以及原生四筆輸入的候選 logits。

用 v208 六個開發來源對選五層窗口，固定後在 v209 16 對測全位置、只最後與只前文位置。兩種 X/Y 方向至少各 12/16 的四排列分差方向正確才解讀機制。保留 v228 同一模型的舊結果及程式，該版 Qwen2-Audio 與 Voxtral 的結果不經 AF3 音訊 encoder。

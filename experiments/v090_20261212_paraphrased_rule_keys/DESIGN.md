# v090 規則改用同類別的另一種說法

## 事前設計

v085 每類取前兩個待測事件（每對數目平衡）。兩列文字規則的事件用 v081 原短語或事前寫好的同類別改寫；待測文字仍是 v081 原句，另測配對真聲。兩個列序與兩種人名映射皆測。另有每類原詞、改寫詞的二選一文字辨識控制，選項順序反轉。主要量為規則改寫前後，文字待測的正確率與正解 logit margin 變化，以及真聲的對應變化。報兩個位置及差中之差，確認語詞辨識控制。改寫也改變 token 與語用，結果限此組字詞。

沿用 Qwen2.5-Omni-3B BF16，revision f75b40e3da2003cdd6e1829b1f420ca70797c34e，ESC-50 revision e3e2a63ffff66b9a9735524551e3818e96af03ee。seed 861212。候選 logits 並列時平均分配，另報全詞表首選和正解相對最大錯誤 logit 的分差。對共享來源及類別對以配對／群聚方式描述。程式與凍結題目在推論前記錄。

凍結題目共 20 組，728 次新模型作答。原始模型輸出以 block 檔保存，與 jobs.json 以相同索引逐列對應。

準備命令於 v086 目錄執行 `python3 -u prepare.py`。RLG00 兩卡各自從 v086 同一目錄執行 `CUDA_VISIBLE_DEVICES=<卡號> OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure.py <卡號>`，卡號為 0 與 1。每個 worker 先檢查資源，逐輪處理它負責的組別。

# v086 同一題的事件辨識、查表與指派

## 事前設計

沿用 v085 全部 88 個目標、每個表格順序與兩種人名映射。四種規則／目標模態皆測。原版問人名的作答直接連到 v085 原始紀錄，從同一份題幹獨立測目標事件（A/B 選項對調兩次）、對應列（數字 1/2）、兩列各自的人名。主要比較文字規則下真聲目標、正解首列與末列的事件／列／人名答對情形與聯合分布。事件辨識兩次皆嚴格答對才通過。不同問題可改變模型讀取方式，各項診斷只能定位可讀出的資訊。

沿用 Qwen2.5-Omni-3B BF16，revision f75b40e3da2003cdd6e1829b1f420ca70797c34e，ESC-50 revision e3e2a63ffff66b9a9735524551e3818e96af03ee。seed 861212。候選 logits 並列時平均分配，另報全詞表首選和正解相對最大錯誤 logit 的分差。對共享來源及類別對以配對／群聚方式描述。程式與凍結題目在推論前記錄。

凍結題目共 44 組，7040 次新模型作答。原始模型輸出以 block 檔保存，與 jobs.json 以相同索引逐列對應。

準備命令於 v086 目錄執行 `python3 -u prepare.py`。RLG00 兩卡各自從 v086 同一目錄執行 `CUDA_VISIBLE_DEVICES=<卡號> OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure.py <卡號>`，卡號為 0 與 1。每個 worker 先檢查資源，逐輪處理它負責的組別。

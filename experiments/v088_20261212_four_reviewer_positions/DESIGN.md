# v088 擴成四個可選人名

## 事前設計

將 v085 類別對依序每兩對合併成四個類別（用前十對），每類取第一個目標。文字規則下，每個目標輪過四個列位置，人名方案循環位移 0 或 1，答案列表循環位移 0 或 2；真聲與文字目標都測。基準保留同一原始兩類、從四列表保留相對次序、兩個名字及其答案選項順序。兩列基準去除重複題。主要報四列位置正確率與錯誤分到哪個列，以及兩列基準。五個類別組、兩種循環方向（第二個姓名方案反轉環的閱讀順序），結果作描述性分析。

沿用 Qwen2.5-Omni-3B BF16，revision f75b40e3da2003cdd6e1829b1f420ca70797c34e，ESC-50 revision e3e2a63ffff66b9a9735524551e3818e96af03ee。seed 861212。候選 logits 並列時平均分配，另報全詞表首選和正解相對最大錯誤 logit 的分差。對共享來源及類別對以配對／群聚方式描述。程式與凍結題目在推論前記錄。

凍結題目共 5 組，880 次新模型作答。原始模型輸出以 block 檔保存，與 jobs.json 以相同索引逐列對應。

準備命令於 v086 目錄執行 `python3 -u prepare.py`。RLG00 兩卡各自從 v086 同一目錄執行 `CUDA_VISIBLE_DEVICES=<卡號> OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure.py <卡號>`，卡號為 0 與 1。每個 worker 先檢查資源，逐輪處理它負責的組別。

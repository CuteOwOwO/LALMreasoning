# v087 反轉規則末列與答案選項的位置

## 事前設計

每類取 v085 第一個目標，固定每對的兩筆真聲與相同長度靜音。兩個表格列順序、兩種人名指派、兩個答案選項順序全交叉，規則列使用文字。沿用原始問題只反轉 David or Ben 與 Ben or David，將答案機率換算成選最後列的機率。報全詞表與兩候選正規化值。主要看等長靜音下平均末列機率，以及把答案選項反轉的影響。同一表格換兩類真聲後的選末列機率差及硬決策反應量測事件依賴程度。在最末列與最後提及人名指向不同人時另報。靜音只定義偏好，真聲可改變輸入分布。

沿用 Qwen2.5-Omni-3B BF16，revision f75b40e3da2003cdd6e1829b1f420ca70797c34e，ESC-50 revision e3e2a63ffff66b9a9735524551e3818e96af03ee。seed 861212。候選 logits 並列時平均分配，另報全詞表首選和正解相對最大錯誤 logit 的分差。對共享來源及類別對以配對／群聚方式描述。程式與凍結題目在推論前記錄。

凍結題目共 11 組，352 次新模型作答。原始模型輸出以 block 檔保存，與 jobs.json 以相同索引逐列對應。

準備命令於 v086 目錄執行 `python3 -u prepare.py`。RLG00 兩卡各自從 v086 同一目錄執行 `CUDA_VISIBLE_DEVICES=<卡號> OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure.py <卡號>`，卡號為 0 與 1。每個 worker 先檢查資源，逐輪處理它負責的組別。

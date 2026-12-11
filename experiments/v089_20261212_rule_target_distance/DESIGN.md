# v089 固定總文字量、移動填充位置

## 事前設計

沿用 v085 的 11 類別對與規則範例，每類用與 v084/v085 來源無交集的 v081 辨識嚴配目標，至多兩個，兩類數量取小；用 hash 排序，至少一類缺候選時整對不納入。文字規則填充條件為無、表格前、兩列之間、表格後，後三者用同一段與事件和姓名無關的文字，目標與問題固定，記錄 tokenizer 的列末到目標開頭距離。交叉兩列順序、兩種人名映射及真聲與文字目標。主量為真聲首列到末列的正確率差在兩列間填充相對表前填充增加多少。表後對表前同時平移兩列距離。填充仍可能影響注意力，亦報文字對照及總長。

沿用 Qwen2.5-Omni-3B BF16，revision f75b40e3da2003cdd6e1829b1f420ca70797c34e，ESC-50 revision e3e2a63ffff66b9a9735524551e3818e96af03ee。seed 861212。候選 logits 並列時平均分配，另報全詞表首選和正解相對最大錯誤 logit 的分差。對共享來源及類別對以配對／群聚方式描述。程式與凍結題目在推論前記錄。

凍結題目共 7 組，448 次新模型作答。原始模型輸出以 block 檔保存，與 jobs.json 以相同索引逐列對應。

準備命令於 v086 目錄執行 `python3 -u prepare.py`。RLG00 兩卡各自從 v086 同一目錄執行 `CUDA_VISIBLE_DEVICES=<卡號> OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure.py <卡號>`，卡號為 0 與 1。每個 worker 先檢查資源，逐輪處理它負責的組別。

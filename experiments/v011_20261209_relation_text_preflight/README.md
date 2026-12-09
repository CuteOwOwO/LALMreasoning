# v011 — 保留原關係推理想法：先做完整文字truth-table控制

日期2026-12-09 Asia/Taipei。父版本v004/v005，屬支線；三模態分類與知識問答仍是主線。狀態：已完成729文字條件；未通過audio擴展門檻，見[REPORT.md](REPORT.md)。

使用者說原本的想法不用捨棄、可以做做看。本版先測四事件的簡單關係與關係組合，避免沒有可靠文字能力就擴大audio順序題。

開發概念cat/dog/cow的全部3^4=81 tuples，每tuple問第一對是否相同、第二對是否相同、兩對的相同／不同關係是否一致。兩種回答方式：直接YES/NO，以及允許先比較、以Final結尾。完整生成，最多96tokens，同時計token與格式失敗。共486個dev條件，沒有訓練模型。

按dev三個task的平均balanced accuracy選一種方式（同分選direct），再於未見概念frog/hen/sheep的全部81 tuples跑三task，共243 held-concept條件。這個概念替換測試是字詞層級，不聲稱未見聲學概念或新知識。

以每task balanced accuracy≥95%、每真值正確率≥90%為後續audio擴展門檻，dev及held-concept都必須通過。未通過就記失敗，不篩少數好例子。完整truth-table涵蓋相同bag、不同順序可改變答案的情況；另報忽略位置、只看詞頻bag的oracle多數上限作sanity參考。

若通過才考慮下一版真實聲音／TTS的關係題，若失敗則這個模型／提示未提供可靠測試，不將其當成否定核心假說。這不取代主線，也不因使用者提出分類器便刪除原始設計。

已於v010釋放GPU後執行，結果見REPORT.md。

## 2026-12-09 完成記錄

486dev+243held-concept。文字管線包含完整四個動物名稱，但大量請求更多資訊／拒答，見FORMAT_AUDIT.md；未擴大audio，不能把失敗當成核心假說被否定。

執行紀錄在本資料夾的`run.log`／`metadata.json`（v008使用`extraction.log`／`extraction_metadata.json`），詳細分析與限制見REPORT.md。

使用以下命令，由controller依序呼叫，沒有重疊載入模型：
```sh
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /home/i_Angus/angus_MAI/.venv-research/bin/python -u experiments/v011_20261209_relation_text_preflight/run.py
```
分析命令：`/home/i_Angus/angus_MAI/.venv-research/bin/python experiments/v011_20261209_relation_text_preflight/report.py`；CPU thread限制同上。

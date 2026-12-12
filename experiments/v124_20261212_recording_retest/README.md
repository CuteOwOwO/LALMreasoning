# v124 同事件內錄音排名重測

2026-12-12 事前設計。父版 v121。沿用固定 7B、四格班表、三路辨識信心門檻。主要只選 v121 規則作答前定義的辨識子集 194 段，報更嚴的 185 段敏感度。每段真聲用四套新表，分 A、B 各兩套。每套四個姓名互異，同類別對各錄音用相同表。兩個熟悉姓名池換成互補配對；兩套措辭分屬 A、B。每套完整交叉列序、欄序、問班別，共 32 次每段。可用 v121 表但需與全新題本獨立對比，並做 A 對 B 的直接重測。評估所有同類別跨來源錄音對，以金標人名 logit 減最大非金標 logit，對班表等權平均。主要指標為去類別均值後，A 和 B 錄音得分的 Pearson 相關，同報類別內 Spearman 平均與 A 高於 B 的錄音對在另一半同向比例。類別對群聚區間及類別內置換測試，按原始音源為項目。附真聲獨立辨識最小候選 logit 差的預測基準，以及源級交叉驗證在控制辨識信心與 RMS、零交越率、頻譜重心及頻譜展寬後，A 對 B 的額外預測。若只有相同格式相關，限於班表作業，不稱通用推理能力或幾何。

ESC-50 revision e3e2a63ffff66b9a9735524551e3818e96af03ee，v121 的真聲及音源 hash。Qwen2-Audio-7B-Instruct 0a095220c30b7b31434169c3086508ef3ea5bf0a，BF16/SDPA，seed 1241212。預期 6,208 次作答。A、B 表使用全新姓名組合且每張語義映射互異。

## 命令

本資料夾執行 `python3 freeze.py`。RLG00 透過 v122 的 `CUDA_VISIBLE_DEVICES=1 bash followups.sh 1` 執行下列 GPU 指令，並核查卡資源。原始輸出封存後作 CPU 分析。

```sh
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u ../v122_20261212_intro_and_query/run_batches.py . audio 0 1 > audio.log 2>&1
/home/i_Angus/angus_MAI/.venv-research/bin/python analyze.py
```

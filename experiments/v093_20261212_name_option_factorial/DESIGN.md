# v093 人名和選項位置的完整交叉

## 事前設計

v086 回查 v085 後發現，文字規則加真聲的 36 次首列明確錯誤全部發生在正解是 Ben 時。正解是 David 的 88 次首列全對。原提示固定 David or Ben，因此姓名身分與答案選項先後完全混淆。

用 v085 全部 88 個目標、原始文字規則與錄音，交叉兩列順序、正反人名指派、兩種答案選項列法，以及三組各不重複的人名 David/Ben、Kate/Steve、Tony/Peter。每個條件保持原始錄音、類別、問題模板，只有上述操弄。共 2,112 次指派，兩候選平手半分，並報全詞表首選與正解分差。David/Ben 正向選項完整與 v085 校驗。主要報每組人名在每種選項列法的列差、兩個選項等權後的列差、個別名字的首末位置正確率、正解在選項首末的差。用類別對配對重抽 2,000 次。若效應在 David/Ben 以外也有同方向支持，就可檢查能複現的條件。若只在某組或某個名字出現，研究主張須限制在提示與標籤的交互作用。候選名皆須通過原生 token 邊界斷言。

模型、資料、seed 同 v086。準備命令 `python3 prepare_names.py`。RLG00 以同一 v091 worker 跑 v091–093，於 v091 目錄啟動 `CUDA_VISIBLE_DEVICES=<卡號> OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure_split.py <卡號>`，0/1 依奇偶分配。

# v127 保留班表的自由命名

2026-12-12 台北，事前設計。父版 v121/v125。就 v125 早期輸出看，文字對照在要求 A/B 轉碼時也常錯。加入同前綴的自由命名，可以在詞彙層直接讀事件。完整 220 段、三路、兩事件列序；固定 Day 欄先於 Night。各源作答兩種列序，沿用 v121 原來前綴及資產，末句改問主要事件的短語。沒有額外候選或答案提示。模型沿用 7B revision 0a095220c30b7b31434169c3086508ef3ea5bf0a、BF16/SDPA，seed 1271212。共 1,320 則生成。最長 16 新 token、greedy。主分法依 v081 凍結類別詞形規則，若只命中正確事件才過。另報零命中、多命中，未匹配可能包含同義詞。與同一前綴下 v121 Day/Night 兩問的人名結果對照。另使用相同自由命名問句、同一輸入但無班表，在 v127 內量同輸出格式的基線。前者與後者的差可由前綴及作答方式改變引起。總計 1,980 則生成。逐筆保存原文與 token。以原先無表二選三路高辨識條件和真聲文字信心相近子集分層。兩列皆通過的來源與人名失敗交集，以來源及類別對列出。

```sh
python3 freeze.py
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u captions.py > audio.log 2>&1
python3 analyze.py
```

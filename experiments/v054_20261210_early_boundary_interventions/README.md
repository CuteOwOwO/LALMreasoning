# v054 早層文字邊界與同信心介入

2026-12-10，v049/v050 的前置檢驗。無從原始問題假定晚層共同位置是正確介入點。用完全相同的約束與方式在 block 12、24 各擬合文字區（0–17 訓練、18–29 校正）與三來源的線性物種方向，執行閉式最短點與等幅隨機控制。事前固定測狗、牛、貓、羊各最後三個 test 編號 33–35，真實原聲和朗讀。每層可行者都跑，最多 24 個向量 × 2 層 × 3 臂。模型辨識兩問、原答題 0/1 同 v050，不以此解釋長程。評分分層、各來源分開，至少 90% 實際跨界；同位置信心容忍與正解率非劣條件按 v050。測兩層的結果為小型敏感度重現，沒有宣稱廣域機制，不依測試表現重挑層。模型固定 v006、同 seed 20261210，用可查空卡運行，逐層目錄保留原始紀錄。

## 完成結果

```sh
env OPENBLAS_NUM_THREADS=1 /home/i_Angus/angus_MAI/.venv-research/bin/python geometry.py > geometry.log 2>&1
env CUDA_VISIBLE_DEVICES=3 /home/i_Angus/angus_MAI/.venv-research/bin/python -u run.py --layer 12 > block12.log 2>&1
env CUDA_VISIBLE_DEVICES=3 /home/i_Angus/angus_MAI/.venv-research/bin/python -u run.py --layer 24 > block24.log 2>&1
/home/i_Angus/angus_MAI/.venv-research/bin/python score.py --layer 12 > block12_analysis.log
/home/i_Angus/angus_MAI/.venv-research/bin/python score.py --layer 24 > block24_analysis.log
```

RLG99 GPU3，兩次啟動前均 4 MiB、0%，兩層各 24 輸入、三臂、18 問。各層 runtime／complete 保存 hash、seed、原 revision 與軟體。block12 離線 24/24 可行，實際加上位移後 0/24 入區，原始距離與離線特徵偏差是主要原因。block24 實際真聲 10/12、朗讀 12/12 入區，對照全留在外。深度零在三臂幾乎相同，最清楚的 block24 朗讀均為 86.46%。v056 在實際向量直接重算，修正數值偏差，這一版不回寫原預測。

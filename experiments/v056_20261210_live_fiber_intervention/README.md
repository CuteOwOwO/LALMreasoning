# v056 在實際前向向量解等分切片，修正早期層偏差

2026-12-10，v054 的 layer12 實際前向和離線 v006 的 anchor 統計不完全相符，導致幾何雖靠近、跨界失敗。本版不預設離線算的位移可直接加入現場表示。仍用離線對應層的文字中心、方差、校正半徑、讀取器，實際前向在 hook 取得 y 後重新解 v049 的等分切片。算術以 GPU FP32、BF16 加回竄改，保存實際向量距離與分數殘差。預設半徑縮 2% 防量化；不可達保留不干預並列。對照同樣在現場以固定隨機方向、核內等尺度，不把走入球的對照悄悄剔除。評分資料與門檻、block 12/24、三臂、所有題和 seed 沿用 v054。有至少 90% 進入該區且辨識門檻不變，才比較原始終點答題；正解率兩個對照都需超過零的重抽區間。無法排除其他 token 仍保持音訊表示。僅允許已核對空閒的 GPU，原 Qwen2-Audio 7B BF16。

## 完成結果

```sh
env OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=3 /home/i_Angus/angus_MAI/.venv-research/bin/python -u run.py --layer 12 > block12.log 2>&1
env OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=3 /home/i_Angus/angus_MAI/.venv-research/bin/python -u run.py --layer 24 > block24.log 2>&1
/home/i_Angus/angus_MAI/.venv-research/bin/python ../v054_20261210_early_boundary_interventions/score.py --root . --layer 12 > block12_analysis.log
/home/i_Angus/angus_MAI/.venv-research/bin/python ../v054_20261210_early_boundary_interventions/score.py --root . --layer 24 > block24_analysis.log
```

本目錄執行，RLG99 GPU3，兩次啟動前均 4 MiB、0%。每層 24 個場景、三臂、18 問。兩層各來源向文字位移臂均 100% 入區、隨機與 baseline 0%。實際 BF16 三探針 logit 差最大 layer12 為 .00425、layer24 為 .01152。聲音深度零原始正確率在 layer12 為 64.06%→65.10%，隨機對照同為 65.10%。layer24 為 64.06%→64.58%，隨機 64.06%，區間下界 0。兩層朗讀均維持 86.46%。因此未達預設改善。結合 v050，否定在這三個受測層單一問前位置的文字接近是足夠介入，仍可能需要多 token、完整路徑或不同界線。

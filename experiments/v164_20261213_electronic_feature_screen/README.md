# v164 電子音單段屬性篩選

父版 v155/v162/v163。先驗設計，台北 2026-12-13。v162 的旋律可以被一位聽者認回，但單憑人的答題與策略自述，無法判定 Omni 自己聽取哪些差異。本版在新電子音上比較三個人為可驗證的二元差異。各自比較整體上行／下行、長音在前／在後、一聲／四聲。每對共用音色、長度與頻域或節奏的其餘設定（脈衝數改變時能量包絡也改變）。控制只主張此對中的線索足夠，不推廣至所有電子音或描述能力。

各類 6 個獨立參數組，兩段各自單獨輸入凍結 Qwen2.5-Omni-3B，反轉 A/B 文字選項再問。主評分為 A、B 候選中首 token logit 較高者；平手在單題固定取 A，另核對全詞彙首選。統計單位是材料對。先按兩段在兩種映射全部正確的對數挑一種特徵，再依總答對數，最後依 pitch、duration、count 順序破同分。在 6 對至少 4 對四答全對視為開發篩選通過。即使都不過，也只拿排序第一名做一次獨立留出檢查，不再搜尋。v165 在看結果前已定義設計。資料由 prepare.py 與 seed 重建；v153 runner 保存模型 revision、權重與 manifest hash、執行環境。狀態待執行。

## 結果

已完成。上升／下降與長短順序各 12/24，兩種選項對調仍全對的均為 0/6 對。單聲／四聲為 23/24，完整通過 5/6 對，以事前準則選中。全詞彙首選的正確數相同。這是三者中篩選所得，獨立重測見 v165。單聲是一段連續音，四聲由間隔隔開；不要求模型掌握抽象計數，一次辨出連續或間斷即可。開發組中另外兩項只有小樣本與單一問法，不能據此判定模型無法感知其音高或長短。

在 repo root 執行下列命令。GPU 命令於 RLG00，啟動前 GPU0 為 2 MiB、0%，無 compute process。18 區塊、72 次前向、推論階段 17.4 秒。seed 1641213；軟體、權重修訂與 hash、題本 hash 見 runtime_omni.json。

```sh
python3 experiments/v164*/prepare.py
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v153*/score.py experiments/v164*/ omni
python3 experiments/v164*/prepare.py score
```

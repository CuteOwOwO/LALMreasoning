# v116 在更廣的新來源測語音提問

## 事前設計

主要批次新來源的嚴配子集只涵蓋三對事件。另建來源與 v084、v085、v089、v096–115 主名單分離的廣覆蓋待測集合，但沿用 v085 的規則範例。保留 v081 各項原始辨識控制的測量，不用它篩掉候選。每類取至多十個 fold 2–5 原始來源，先依 hash 排序，同一對類別使用兩類可選數的較小值，來源全域唯一。報全體、v081 的聲音與文字均認得且能自由命名的子集、v081 原嚴配子集及分母。只在先前未參與這個作答格式的新錄音做泛化。類別與資料集本身沿用既有資產。

用文字規則，目標真聲或類別描述，問句打字或逐字 TTS，兩種聲線、兩個正解列、兩種姓名映射。與 v098/v099 完全相同的問句與作答介面。主要量是文字目標相對真聲目標的優勢從打字問到各 TTS 聲線各變多少，並分解兩個目標通道的變化。群聚重抽採類別對等權，另報按目標等權。弱辨識可能改變差異，完整結果以這兩個辨識子集補充。

模型、資料、seed 同 v096。準備命令 `python3 prepare_broad.py`。於 v096 正式跑完 20 個版本後，以本目錄的 `python3 -u controller_broad.py` 自動續跑。它會遠端於 RLG00 以 `CUDA_VISIBLE_DEVICES=<i> OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure_broad.py <i> <attempt>` 執行，先核對裝置資源。CPU 分析 `python3 analyze_broad.py`。

凍結 220 個待測事件、11 對類別、5,280 次作答。分離 session 執行 `python3 -u wait_for_campaign.py`，每 15 秒讀主控制器的 heartbeat，在主工作已完成後啟動本輪，若主工作失敗就把原因存到 queue.log。兩卡進程各自驗證空閒。重啟 controller_broad.py 時會重用已驗證的原始區塊。

恢復後實際從 v116 的 `python3 -u recover_after_primary.py` 排入 v116–118，共用 controller_broad.py。各版留獨立 log/hash 結果。完成後控制器依序執行 v116 `analyze_broad.py`、v118 `analyze_positions.py`、v116 `finalize_campaign.py`、`plot_campaign.py`、`report_campaign.py`。若只是報表步驟需要補跑，可依這個順序重算，模型原始輸出會保留。v118 使用另一份獨立的 speech_manifest.json，避免修改主矩陣資產。

## 主要結果

220 段來源、11 類別對、5,280 筆。按類別對等權，打字問的文字目標優勢 +3.30 點 [1.02, 6.25]。slt 語音問 +4.15 [1.59, 7.05]，awb +2.78 [0.62, 5.29]。優勢縮小量 slt −0.85 [−3.52, 1.36]、awb +0.51 [−1.70, 2.56]。兩種聲線的音訊目標點估計都較打字問下降約 1.2 點。不能以 awb 的相對差縮小解讀為真聲改善。125 段兩路高辨識子集方向一致，僅 10 段達嚴格信心配對，真聲三列皆 100%，有天花板。

按目標等權，打字問的文字目標 99.94%、真聲 96.65%，slt 99.60%／95.45%，awb 98.18%／95.40%。分數與區間見 summary.json。事後找出 41 次明確翻轉，兩邊首選答案的全詞表機率均過 50%，包含 6 次音訊目標救回，以及 35 次模型從答對變答錯。對同一段目標，重複的人名／位置或兩個聲線可貢獻多次。重算命令 `python3 analyze_examples.py`，強翻轉只是描述性案例。

## 自動執行結果

2026-12-12T03:32:59+08:00 完成 5,280 次作答。完整逐條件數字見 summary.json，原始資料及設定已用 v116 finalize_campaign.py 驗證。

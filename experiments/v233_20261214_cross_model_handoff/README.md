# v233 四模型同題上的前文到答案交棒窗口

2026-12-14 台北。v228/v230/v232 的相同單錄音詞句題。固定各模型在原開發對選出的音訊到前文五層窗。針對最後位置，把被干預前文的 K/V 換回當題原本的 K/V，其他狀態照算。開發掃四層寬、間隔兩層的窗口，從第一階段窗起點的下一層開始。選平均抑制最大的窗，先封存再跑留出。測基準傳遞、全關閉、只切掉入選窗、只開回入選窗、相鄰等寬對照及入選單層。全關閉須精確還原 X。主判準為 16 個留出來源對配對重抽後，移除和恢復的平均效應皆朝預期方向且 95% 區間排除零。此版選中窗口屬干預下的因果結果，使用相同任務比較四模型，頭級及 Q/M 驗證後續另做。

## 完成結果

相同 16 個留出錄音對、64 個平衡排列，分模型以原先開發窗介入前文，再以開發組選擇交棒窗。每個模型的全關閉端點均精確重現原始 X。

| 模型 | 音訊到前文 | 前文到末尾 | 自然傳遞改答 | 關鍵窗換回原版 | 只開回關鍵窗 | 分差恢復比 |
|---|---|---|---:|---:|---:|---:|
| Omni | 19–23 | 24–27 | 19/64 | 0/64 | 12/64 | 92.7% |
| Voxtral | 9–13 | 14–17 | 38/64 | 0/64 | 36/64 | 89.3% |
| Qwen2-Audio | 9–13 | 16–19 | 54/62 | 25/62 | 29/62 | 52.8% |
| Audio Flamingo 3 | 14–18 | 19–22 | 51/64 | 0/64 | 24/64 | 70.3% |

全體來源配對重抽下，四模型的移除和恢復效果區間均排除零。Qwen2-Audio 比 Voxtral 更依賴分布於入選窗以外的傳遞，AF3 的分差和首選恢復比例有落差。第 27 層在 Omni 單層移除後改答降為零，與音高研究的晚期層相符，但須由 v234 驗證是否是同一組頭。

執行命令為 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v233_20261214_cross_model_handoff/measure.py MODEL`，模型依序用 RLG00 GPU 0/1。Voxtral 用 `PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages`，AF3 用 `PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/af3_7d4bae6/deps`。分析命令為 `OPENBLAS_NUM_THREADS=1 python3 experiments/v233_20261214_cross_model_handoff/analyze.py experiments/v233_20261214_cross_model_handoff`。[原始數字與區間](summary.json)

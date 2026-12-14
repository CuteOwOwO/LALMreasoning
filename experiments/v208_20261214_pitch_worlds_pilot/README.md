# v208 三個聲音世界的加法預測先導

2026-12-14 台北。父版 v206/v207。凍結 Omni-3B 和原來 higher 問句，在零起算 j=19–23 將同一批當前 query 分別接到兩組乾淨聲音 K/V。問句 Q 與映射 M 的 token 取 v205 的逐 token 對齊。窗外和非 Q/M 位置固定讀乾淨 X。每層重新計算自然 Q 與非音訊的 K/V，故仍可能存在 Q 改變後續 M 的作用。不訓練。先導 12 個 LibriSpeech dev-clean 說話者，單一英文短語錄音用兩次獨立 DSP 渲染（同稿同 take），固定微小發音時長差及總 RMS，跨每個 donor 保持一致。不是兩次真人 take。先用強差距 −500、0、+500 cents。基準兩聲道的 F0 接近，X 的答案偏好照實量。

先驗證原生輸入位置，空選擇逐位重現乾淨 X，全 query、全層替換逐位重現相應乾淨 donor。Q 和 M 都接同一 donor 時，要逐位重現單 donor 的 Q∪M 原生 SDPA 輸出。保留兩種播放順序與兩種 A/B 映射。乾淨正、負 donor 至少各 8/12 個來源的四排列分差方向正確，才判讀聯合干預。

以當前排列的 FP32 A−B logits d，先做 X 及各方單獨接受正、負 donor；把逐筆預測 d_Q + d_M − d_X、單臂基線和保留 X 的基線先封存，逐檔保存 SHA，之後才呼叫任何 joint forward。衝突正反交叉為主要比較；同向共同交換為對照。主要量是逐排列預測 logit 差誤差和相對 Q-only、M-only、單臂變動幅度較大者及 X 的預測改善。同報 A/B 選項吻合率、非 A/B 輸出、方向交互作用和四排列合成分差。接近抵消預先以預測的 |d|≤.05 檢查，保留在全樣本和另列樣本數。統計在說話者分群，先導只作探索；若聲學門檻和程式驗收通過，下一輪以不同說話者擴展五級網格。

## 完成結果

2026-12-14 台北完成。12 位 [LibriSpeech](https://www.openslr.org/12/) dev-clean 說話者的 72 個 16 kHz WAV。取同一段原音做兩次 DSP 渲染，並以 0.99 與 1.01 的速度配置兩個聽覺位置。這個很小的時長差在三個 donor 都保留。三種方向的中位 F0 差為 −497.75、0、+504.42 cents；X 最大絕對估計差 76.85 cents。FLAC 來源與 WAV SHA 見 [manifest.json](manifest.json)。dev archive SHA-256 為 `76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3`，MD5 與 OpenSLR 發布檔相符。

RLG00 GPU 0 前檢通過。權重沿父版，端點誤差為零，雙路同 donor 和原單 donor 路徑輸出完全相同。乾淨 −500、+500 分別有 10/12、12/12 個來源方向正確，通過先導門檻。48 種錄音與排列，各有五種單臂/基準條件及四種雙臂條件。所有單臂輸出及 192 筆尚未執行的雙臂預測先寫入 [seal.json](seal.json) 封存；分析驗證檔案 SHA，並比對 [joint](joint/) 的原始輸出。全套模型、參數、SHA、GPU 資訊見 [runtime.json](runtime.json)。

| 96 個衝突排列 | A/B 分差的 RMSE | 首選吻合 |
|---|---:|---:|
| 加法預測 | .0688 | 92/96 |
| 只採用單臂分差變動較大者 | .1123 | 91/96 |
| 只看問句 | .1596 | 88/96 |
| 只看選項映射 | .2595 | 82/96 |
| 沿用 X | .2563 | 83/96 |

加法相對較強單臂的 MSE 差為 −.0079，說話者配對 bootstrap 95% 區間 [−.0138, −.0031]。同向的 96 個排列，兩種方法首選均 89/96，但 RMSE 分別 .0566 與 .1137。衝突而預測接近零（｜d｜≤.05）只有 7 題，加法與較強單臂都吻合 4 題。這支持分差預測的可行性，首選提升只有一題，無法從此宣稱能準確找出勢均力敵時的勝者。更換到另一批人並增加強度變化是 v209 的目的。[所有區間及合成分差](summary.json)

```sh
# RLG99，repo root，archive 取自 OpenSLR 的 dev-clean 鏡像
OPENBLAS_NUM_THREADS=1 python3 experiments/v208_20261214_pitch_worlds_pilot/make_audio.py /mnt/local/i_Angus/lalm_reasoning/pitch_worlds/dev-clean.fast.tar.gz --n 12 --levels -500 0 500 > experiments/v208_20261214_pitch_worlds_pilot/material.log 2>&1
# RLG00，repo root，既有結果勿覆寫
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v208_20261214_pitch_worlds_pilot/worlds.py experiments/v208_20261214_pitch_worlds_pilot pilot > experiments/v208_20261214_pitch_worlds_pilot/run.log 2>&1
OPENBLAS_NUM_THREADS=1 python3 experiments/v208_20261214_pitch_worlds_pilot/analyze.py experiments/v208_20261214_pitch_worlds_pilot
```

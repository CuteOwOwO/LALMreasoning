# v251 語音清晰度與四選一規則

父版本 v248/v249。使用 19 位保留說話者，兩個 Omni 模型各測四個噪音強度。相同錄音跨條件加入同一噪音序列，按 SNR 調整振幅。每段錄音跨條件共用峰值防裁切縮放。音檔來源、混音種子、混音前後與實際生成 WAV 雜湊均在各級的 manifest。乾淨組也經共用縮放。按 [事前設計](PLAN.md) 以直接列出 A/B/C/D 和逐字稿的題測辨識，再用規則先提示測 9 種完整重映射。模型沒有訓練。

| 模型與指標 | 乾淨 | +12 dB | +3 dB | −6 dB |
| --- | ---: | ---: | ---: | ---: |
| Omni-3B 直接辨識／152 | 152 | 152 | 152 | 151 |
| Omni-3B 直接辨識分差 | 4.022 | 3.938 | 3.888 | 3.075 |
| Omni-3B 重映射答對／1,368 | 54 | 48 | 45 | 35 |
| Omni-7B 直接辨識／152 | 152 | 152 | 152 | 152 |
| Omni-7B 直接辨識分差 | 8.167 | 8.012 | 7.885 | 7.016 |
| Omni-7B 重映射答對／1,368 | 172 | 178 | 162 | 110 |

直接辨識分差是正確字母相對最高錯誤字母的 logit，補充接近天花板的辨識正確率。兩個模型的主要對照都不支持預先指定的改善。+12 dB 相比乾淨組的重映射變化，3B 為 −0.44 個百分點 [−1.68, +0.58]，7B 為 +0.44 [−0.80, +1.68]。到 −6 dB 兩模型的重映射正確率都下降，3B −1.39 [−2.70, −0.07]，7B −4.53 [−6.29, −2.92]。白噪音可能同時影響辨識與利用語音的方式。此結果只測一種噪音與這套短句，無法估計任意聲學干預的效果。

RLG00 GPU 1。預處理用 v248 的音訊快取，另只計算最後提示位置的詞彙投影。兩模型首次批次比對原生四字母 logits 最大誤差均 0，全詞表首選相同。記錄見各模型的 launcher.json。完整統計在 [summary.json](summary.json)，逐題檔在各模型及強度子目錄。

```sh
cd experiments/v251_20261214_acoustic_strength
OPENBLAS_NUM_THREADS=1 python3 material.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON=/mnt/local/i_Angus/mai-latent-venv/bin/python
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u measure.py omni7b
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u measure.py omni
python3 analyze.py
```

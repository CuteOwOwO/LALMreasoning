# v204 同一批音高 K/V 能否跟著「較高／較低」改變答案？

2026-12-14 台北，父版 v194/v196。凍結 Omni-3B，無訓練。用原 v182 其餘未參與挑層的真人錄音，按 ID 固定選 12 位 up、12 位 down，排除 v188/v196 使用的全部來源。比較同樣聲音、同樣映射、同樣窗口 j=19–23，文字只把 higher 改為 lower。若同一筆供體音訊能按問句改變選擇，較能支持模型用的是與問題相關的相對音高資訊。所有音訊仍源於 v182 語料，不能指認用的是純 F0。

各題的音訊前綴放在問句之前。確認兩種問句的音訊 token、位置和逐層乾淨音訊 K/V 完全一致。K/V 只讀取一次，兩種問句共用較高問句算出的乾淨 bank。若因 token 長度或數值路徑不同而不一致，先調查原因再解讀。窗外所有音訊 K/V 鎖定 X。兩種問句各有 X、Y、C 乾淨參考及反向／同向中段介入。以相同提示計分端點驗收全 X、全 Y、全 C。

主分數先按 v188 四排列計較高方向的 S，再把 lower 的符號反轉，使每題 X 的正解方向都為正。每個問句的 X 與 C 基線排序門檻先定為 16/24。若較高與較低兩種問句都通過，且兩者換 Y 的區間均全負、換 C 的區間全正，視為問句反轉下延續效果。另報固定高音物理方向的原始分差、逐問句翻答及兩問句用同一個來源作配對重抽。這是較高／較低比較，沒有拓展到節奏或其他任務。

完成 960 筆。24 個來源與 v188/v194 與 v196 皆不重合，詳 [sources.json](sources.json)。每批兩種問句僅一個 token 不同，音訊前綴與全部 36 層音訊 K/V 逐位相同。逐批端點零誤差。RLG00 GPU 0，放置模型前確認空閒。權重、題本及程式雜湊、環境見 [runtime.json](runtime.json)，原始輸出與統計見 [results](results/) 和 [summary.json](summary.json)。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v204_20261214_pitch_query_polarity/measure.py > experiments/v204_20261214_pitch_query_polarity/run.log 2>&1
OPENBLAS_NUM_THREADS=1 python3 experiments/v204_20261214_pitch_query_polarity/analyze.py
```

| 問句 | 乾淨 X 排序 | 乾淨 C 排序 | Y 中段 S [95% 區間] | 改答 | C 中段 S |
|---|---:|---:|---:|---:|---:|
| higher | 21/24 | 21/24 | −.1002 [−.1654, −.0464] | 37/44 | +.1621 |
| lower | 14/24 | 12/24 | −.0280 [−.0656, +.0098] | 4/4 | −.0057 |

lower 的乾淨 X 與 C 都未達基線，C 的平均分差也沒有維持正向，所以未驗證雙問句下可用相同干預穩定翻答。lower 的 4/4 只涵蓋 96 個排列中的四個，不能代替全體分差。higher 則再次在新說話者重現中段反轉。因為音訊 K/V 固定，本輪排除了輸入端音訊隱向量變化作為兩個問句落差的解釋。沒有證明 lower 指令下完全不使用相對音高資訊。

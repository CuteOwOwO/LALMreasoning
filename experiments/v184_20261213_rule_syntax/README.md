# v184　保留幼獸詞組，只改兩行指派

2026-12-13 台北。父版 v180、v183，起點 20146b51。推論前設計。v183 中改用 baby name 可能引起小名歧義。本輪固定 v180 幼獸題的開頭、最後問句、選項。保留原詞組 a baby dog。模型仍為凍結的 Qwen2.5-Omni-3B。沒有權重更新。

* 文字沿用 v183 兩批共十二種動物，六個版本。0 原題、1 只加 The、2 只把冒號換成 is、3 同時加入 The 和 is、4 改成 In this game, a baby dog is called kitten.、5 改為 In this game, kitten is the word for a baby dog.。前四個是 2×2 形式測試，部分英文較像簡寫。後兩個皆保留幼獸詞組，分別在動物後或前給答案。每版都測正常與交換指派、兩種規則行序和兩種選項順序。總計 576 次。
* 真聲以固定 seed 1841213 從 v180 六類每類依 ID 排序抽八段，無放回、不依模型分數篩選。抽樣來源已用於 v180。對 0、3、4 三版逐段跑同樣的八次，合計 1,152 次。0 逐題對照已儲存的 v180。錄音與兩行規則外的上下文完全固定，無模型改寫或回填。
* 主比較 3 對 0，在原六類和新增六類分別看兩種指派皆對率，兩批各提升 ≥25 點才稱這個簡單句型改動有明顯效果。另報 4 對 0、5 對 0、四種組合的平均差及每一物種。避免只挑最好的一版。真聲主比較同為 3 對 0，另報 4 對 0，按物種分層每次在類內抽八個來源，重複 5,000 次。提升 ≥10 點且 95% 區間下界 >0 才稱真聲有初步實用提升。若文字未過門檻，仍報原始真聲結果，不稱成功遷移。兩種輸入的差距受文字天花板、原始偏好等影響，沒有識別因果機制。
* 每版每個目標有四格，每格在固定行序和選項序時把兩個世界都答對算 1。另看相容、衝突各自正確率、正解分差和配對轉移。BF16 SDPA，主評分沿用 v180 的 FP32 重算輸出頭，全詞表第一 token，非 A/B 算錯。附 BF16 結果。版本 0 若選擇與 v180、v183 不同，先查明原因。

## 資料與重現

Qwen2.5-Omni-3B，revision `f75b40e3da2003cdd6e1829b1f420ca70797c34e`。由 v180 的推論程式建立獨立副本，v084 Runner、v177 權重雜湊。文字由 v183 的原題轉寫，真聲是 v180 使用的 ESC-50 原錄音，皆為五秒、16 kHz。保留每個來源的 SHA-256。題本 SHA-256 為 `9249a25b16e56b209246fa229d79339fc1f56cc9b2ef6364379f90f273d03ed8`。開跑前 RLG00 兩卡皆 2 MiB、0%，沒有計算程序，使用 GPU 0，模型載入前再檢查。程式、模型雜湊與環境詳 [runtime.json](runtime.json)，事前計畫見 [PLAN.md](PLAN.md)。

從本目錄執行下列命令。prepare 和 GPU 指令僅適用全新無產物的目錄。已有輸出時可從 check 開始，只需要 CPU、Python、NumPy 和相關版本的紀錄。

```bash
python3 build.py prepare
ssh rlg00 'nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv && nvidia-smi --query-compute-apps=pid,name --format=csv && ps -u i_Angus -o pid,comm,etime | head -18'
ssh rlg00 'cd /home/i_Angus/angus_LALM/experiments/v184_20261213_rule_syntax && CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure184.py > run.log 2>&1'
python3 build.py check
python3 analyze.py check
python3 analyze.py full
```

以下展示對調時兩行指派中的第一行，另一行依相同模板寫貓。原題仍會告知遊戲的用法可能不同於普通英文，最後問句仍是「In this game, what is the word for a baby of the target animal?」。兩種輸入都用同一個問題。文字目標為 dog，真聲位置放錄音。

| 編號 | 指派用語 |
|---|---|
| 0 | Game word for a baby dog: kitten. |
| 1 | The game word for a baby dog: kitten. |
| 2 | Game word for a baby dog is kitten. |
| 3 | The game word for a baby dog is kitten. |
| 4 | In this game, a baby dog is called kitten. |
| 5 | In this game, kitten is the word for a baby dog. |

[題本](manifest.json) 中有 36 個文字區塊與 48 個真聲區塊。主模型採原始 BF16 最後狀態、FP32 重算輸出頭。另報原生 BF16 預測。每題的正解由題面重新擷取，與選項順序和規則方向核對。每個自變量都按同一目標、同一行序、同一選項序成對比較。信賴區間僅反映六個指定物種內的來源變異。

## 完成結果

RLG00 在 146.4 秒內完成 1,728 次推論，含載入。舊版 480 次的預測和分數全部重現。FP32 主評分沒有平手或非 A/B 回答。推論結束後兩卡均為 2 MiB、0%。[原始輸出](omni/) 與 [配對](paired.json) 可由 [統計](summary.json) 回溯。另執行 `python3 checks.py` 從輸出字母逐來源驗算配對差，`python3 plot.py` 用 Matplotlib 3.10.9 產圖。

![改寫後的成對正確率](syntax.png)

每格列出固定目標、行序、選項順序，正常與對調皆答對的次數。每批文字有六個動物各四格，每段錄音也有四格。文字原指派全部答對。

| 編號 | 原六類文字 /24 | 新六類文字 /24 | 真聲 /192 | 真聲相對 0 的變化與 95% 區間 |
|---|---:|---:|---:|---|
| 0 原題 | 3 | 10 | 55 | 基準 |
| 1 加 The | 3 | 13 | 未測 | |
| 2 冒號換 is | 3 | 15 | 未測 | |
| 3 同時改兩處 | 8 | 17 | 73 | +9.4 點 [5.2, 13.5] |
| 4 動物在前，is called | 18 | 19 | 103 | +25.0 點 [20.3, 30.2] |
| 5 名稱在前，is the word for | 3 | 14 | 未測 | |

* 主比較 3 對 0 在兩批文字提升 20.8、29.2 點，首批未達 25 點。真聲 21 格改善、3 格退步，未達 10 點，兩項事前門檻皆未完全通過。前四版平均 The 的效果為兩批各 +10.4 點，is 的效果為 +10.4、+18.8 點，交互作用 +20.8、−4.2 點。樣本只有兩批各三對物種。
* 事前次要比較 4 對 0 的文字提升 62.5、37.5 點，兩批均過 25 點。真聲 63 格改善、15 格退步。逐段計有 32 段進步、12 段持平、4 段退步。相容題 190→191/192，衝突題 57→104/192，衝突正解平均分差 −0.769→+0.069。原生 BF16 的兩種指派皆對為 56→104/192，提升也為 25 點。原句與改寫的真聲來自同一批檔案。
* 真聲各類 0→4 皆對次數，貓 0→16、牛 15→28、狗 7→13、蛙 19→25、豬 1→11、羊 13→10，分母各 32。文字舊組六類都提高，新組四類提高。新組 duck 在 0、3、4 皆 0/4。

## 解讀與限制

保留 a baby dog 原字串與原問題，兩行改用 is called 已足以大幅改善這批題目。另一種完整句型 5 在原六類仍只有 3/24。兩版同時變動詞序、動詞及字詞距離，無法分開歸因。第 5 版未測真聲。不同條件用的是同一台模型與有限的動物組合。這是選擇遊戲規則的能力，沒有驗證持久知識修改，也無法單由這些結果判斷哪段錄音有較強的可塑性。下一步可固定同一指派，用多個句型檢驗同類錄音的相對高低能否在換問法後保持，並預先保留新的動物配對做驗證。

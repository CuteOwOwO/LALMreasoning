# v183　為什麼文字改幼獸只有 3/24，改叫聲卻有 24/24？

2026-12-13 台北。父版 v180，起點 d056d099。設計於推論前固定。舊題同時換了開頭、兩條指派、最後問句、內容和候選詞。本輪先檢查純文字，凍結 Qwen2.5-Omni-3B。任務為依照當下的遊戲字典選詞，沒有持久知識編輯。

1. 用 v180 六個動物、兩個關係逐字重跑兩種規則、行序、選項序共 96 題，對照第一個 token 與兩個 logits。若答案不同先查原因。加入馬鴨、山羊雞、獅鼠三對新動物作獨立於 v180 原題的對照，分組報告。新題沿用相同模板，不視為外部驗證。
2. 交叉開頭、規則行、問句各兩種風格，原版用 000 表示，111 是三段全換為共用寫法。在共用寫法中只讓關係名稱、答案詞跟著任務變。主要比較各組 000 到 111 及單一段替換的成對變化，其餘組合用來看交互作用。計算每段在其餘兩段四個設定下的平均效果。同一事實有 ≥25 個百分點的兩邊皆對率變化且兩批動物都符合才稱有明顯可重現的文字措辭效應。共用寫法下兩關係仍相差 ≥25 點且兩批同方向才稱仍有明顯差異。原題 24 格只含三對動物，不作獨立推論。
3. 共用寫法再交叉關係欄位和選項詞組。用幼獸詞、叫聲詞各自填入幼獸、叫聲、任意代號三種欄位。任意代號與跨欄測相同字串作標籤的查詢上限。跨欄填詞語意較奇怪，只用來診斷。兩個語意匹配欄位和 111 相同，直接重用。所有題目均交換詞的指派、兩行順序、兩選項順序。每個目標在同一個行序和選項序下兩種指派皆答對算一格，主指標為此比率。另列相容、對調、正解分差。跨欄的相容僅指詞與動物原本相關。
4. 若同一個共用模板在兩批、兩關係均達 80% 兩邊皆對，可保留作下輪真聲候選。優先用 111。若未達標就報告未過門檻。這輪無法分開詞頻、常識強度與模型理解差異。

全詞表首 token，非 A/B 算錯。BF16 SDPA，沿用 v180 的 FP32 輸出頭為主，另報原生 BF16。seed 1831213。模型、程式與 manifest 雜湊寫入 runtime.json。所有判準與題本先固定。

## 實作與核對

模型為 Qwen2.5-Omni-3B，revision `f75b40e3da2003cdd6e1829b1f420ca70797c34e`，沿用 v180 逐題 SDPA BF16 推論與 v084 Runner，未載入錄音。原題由 v180 manifest 比對，新增動物與題目見 [build.py](build.py)。[凍結設計](PLAN.md) 和 [環境與權重紀錄](runtime.json) 可供核對。題本 SHA-256 為 `2c10aed4b13645e03a8ddc2f52b3e8721a9edc520f1ad28a216a650bf143a60d`。開跑前 RLG00 兩張 RTX 3090 皆 2 MiB、0% 且無計算程序，使用 GPU 0，程式載入權重前再查一次。

每個形式有 12 個目標動物 × 2 個規則方向 × 2 種規則行序 × 2 種 A/B 選項順序，共 96 次。八種寫法各有兩個關係，另加四組共用寫法的跨欄對照，共 20 × 96 次。每次只比較第一個輸出 token，保存原生 BF16 與同一個 BF16 最後狀態用 FP32 重算輸出頭的結果，後者為主。分析程式從題面找出目標、指派詞、正解選項，交叉核對索引。舊與新動物分開計分，未依成績挑選。

在本目錄執行下列命令。prepare 和 GPU 指令僅限無產物的全新目錄。已有紀錄可直接執行 check 和 analyze。

```bash
python3 build.py prepare
ssh rlg00 'nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv && nvidia-smi --query-compute-apps=pid,name --format=csv && ps -u i_Angus -o pid,comm,etime | head -18'
ssh rlg00 'cd /home/i_Angus/angus_LALM/experiments/v183_20261213_wording_cross && CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure183.py > run.log 2>&1'
python3 build.py check
python3 analyze.py
```

三個數字依序表示有沒有替換開頭、兩行指派和最後問句。以 dog 為例，在對調的遊戲中，000 原題如下。

```text
Use the vocabulary of this fictional game. The names for baby animals may differ from normal English.
Game word for a baby dog: kitten.
Game word for a baby cat: puppy.
Target animal: dog
In this game, what is the word for a baby of the target animal?
A: puppy. B: kitten. Reply with just A or B.
```

111 的兩種題只需換掉 baby name 及 puppy / kitten，便可問 call name 及 bark / meow。

```text
Use the game dictionary below. Each animal has a "baby name" entry that may differ from normal English.
The baby name for the dog in this game is kitten.
The baby name for the cat in this game is puppy.
Target animal: dog
Which word is listed as the "baby name" for the target animal in the game dictionary?
A: puppy. B: kitten. Reply with just A or B.
```

## 完成結果

RLG00 完成 1,920 次推論，含載入共 128.2 秒，結束後兩卡皆空閒。96 個舊題的兩個輸出頭預測及分數全部逐筆相同。FP32 重算沒有無效輸出或平手。原生 BF16 在 010 舊組與新組各多對一格、110 舊組少一格，主要方向一致。詳 [原始輸出](omni/)、[逐格](paired.json) 與 [統計](summary.json)。

| 改動 | 幼獸原六類 | 幼獸新增六類 | 叫聲原六類 | 叫聲新增六類 |
|---|---:|---:|---:|---:|
| 000 原文 | 3 | 10 | 24 | 24 |
| 001 問句 | 7 | 13 | 24 | 24 |
| 010 指派 | 18 | 19 | 24 | 24 |
| 011 指派和問句 | 23 | 20 | 24 | 24 |
| 100 開頭 | 2 | 14 | 24 | 24 |
| 101 開頭和問句 | 6 | 14 | 24 | 24 |
| 110 開頭和指派 | 18 | 17 | 24 | 24 |
| 111 全改 | 24 | 19 | 24 | 24 |

各格滿分 24，為兩種指派皆對次數。所有版本原指派全對。平均其餘兩段的四種寫法，換指派句分別提高 67.7、25.0 點，換問句提高 19.8、6.3 點，換開頭為 −1.0、+2.1 點。只從 000 改兩行指派有 15、9 格從錯變對，均無反向。舊組衝突題平均正解分差從 −2.21 到 +1.22，新組從 −0.51 到 +1.82。兩批都達措辭效果門檻。

111 兩關係相差 0、5 格，未達事前 25 點差距。新組幼獸失分來自 duck 的四格與 horse 的一格。新組 19/24 只達 79.2%，111 未通過 80% 門檻。011 為可考慮的混合寫法，開頭依關係不同。共用格式下用幼獸詞、叫聲詞當任意代號或填到另一關係，四組對照在兩批都 24/24。這批詞彙可作標籤，單靠詞本身難以解釋原差距。

### 限制與下一步

「baby name」可能被理解為取名字，規則改寫也改變長度、句型與動物名周圍的詞。新增動物部分有多種可接受的叫法，評分只看當下明寫的指派。原題的開頭、問句和詞組固定時，應再保留「a baby dog」原詞組，只換指派形式，確認語意歧義能否解釋結果。尚未驗證真聲或其他模型。

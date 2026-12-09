# v020 所有音訊座標都指定符號

日期 2026-12-09，父版本 v017。事前設計。v017 只動 256 維。本輪回答「全部加符號」的兩種意義。使用原表示、4096 維全部乘 −1、每一維固定抽一個 ±1 符號（seed 20261209，全例與來源共用）。只改 Qwen2-Audio 進入語言骨幹時的音訊位置，音波、題目、文字向量、長度與權重相同。所有條件合批產生回答。每個表示翻回必須逐 bit 相等。這些人工點描述模型對座標的敏感性。

對 v006 test 真聲與 TTS 各 54 例全部測原 v007 辨識、v012 的四排列問答（每源每條件 216 個回答）。完整 greedy 至多 64 token 及 v007 parser。若辨識正確數比本次原表示少逾 2 題，QA 差異解讀為整個音訊使用流程受影響，無法定位在推理。問答中原表示與介入配對，逐題統合排列，按 9 類動物 bootstrap 10000 次；區間跨零則方向未定。另報未解析數、答案偏好及對舊版 baseline 漂移。無條件篩選、無訓練、未使用 QA 選符號。來源相依、單一隨機 mask 與這個權重限制外推。目標不是假定所有符號變換都把聲音推向文字。執行前核對 RLG99 空閒 GPU。環境、hash 與實際結果執行後補記。

## 執行完成

實際在同一版本資料夾執行下列命令。CPU 幾何補充及 GPU 行為完成。RLG99 實體 GPU3 啟動前為 4 MiB、0% 利用率且無運算程序，其他卡當時有工作。只用 GPU3，未使用 RLG00。GPU 程序正常退出，1187.24 秒，peak allocated 17,538,810,368 bytes。權重 Qwen/Qwen2-Audio-7B-Instruct revision 0a095220c30b7b31434169c3086508ef3ea5bf0a。固定隨機 mask 恰有 2092 維為負，另 2004 維為正。[環境與 hash](runtime.json) · [預先設計](protocol.md) · [完整符號](masks.json) · [原始文字與 token](behavior.jsonl) · [配對計數、區間與選項分布](summary.json)

```sh
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv
env CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 /home/i_Angus/angus_MAI/.venv-research/bin/python -u run.py > behavior.log 2>&1
OPENBLAS_NUM_THREADS=2 /home/i_Angus/angus_MAI/.venv-research/bin/python centers.py
/home/i_Angus/angus_MAI/.venv-research/bin/python analyze.py
```

| 任務與音源 | 原表示正確 | 全反號正確（未解析） | 固定隨機符號正確（未解析） |
|---|---:|---:|---:|
| 真聲辨識 /54 | 51 | 0（46） | 2（28） |
| TTS 辨識 /54 | 53 | 0（53） | 1（42） |
| 真聲 QA /216 | 113 | 12（164） | 29（113） |
| TTS QA /216 | 102 | 1（212） | 11（175） |

原表示各格未解析數都是 0。1,620 筆條件數、配對與 hash 均通過核對。全反號辨識兩來源皆大幅退步，達不到保留辨識門檻；QA 反映整體介面與輸出格式受損。真聲全反號 QA 在可解析回答中選 a 32 次、b 8 次、c 1 次、d 11 次，其餘未解析；TTS 全反號 QA 僅四次可解析。cat_30_sound 的辨識原始記錄中全反號版本重複列出動物及字母，隨機版本回覆是一種鳥。由於模型原本已在特定音訊座標下訓練，這些結果不能識別獨立推理能力或「語意消失」。合批基線與早期 v007 的辨識逐題正誤相同，與 v012 的 QA 每來源各有 3/216 筆正誤不同。主比較一律同次合批。

補充幾何計算沿用 v017 的層 0 文字中心規則。只翻音訊時，真聲九選一最近中心命中 6/54 → 全反 4/54、隨機符號 16/54；TTS 4/54 → 全反 3/54、隨機 8/54。若同步翻轉兩邊，所有相似性內積保持原值，最近中心預測全數保持。這個「同步翻轉」只用於距離計算，沒有改造文字模型。[幾何結果](centers.json)

限制為單一模型、單一隨機 mask、九個概念和既有選項評分。下一步優先比較模型自然產生的同概念位置；單次極端座標介入不足以定位自然表示中的可用區域。

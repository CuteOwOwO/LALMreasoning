# v017 可逆地移動完整音訊表示，測文字對齊與答題

2026-12-09 Asia/Taipei。父版本 v006、v009、v012、v015、v016。以下設計在計算方向、開啟此次結果前寫下。既有測試題的歷史表現已公開，這是重用題庫的探索。執行結果另行追加。

## 問題與介入

在 Qwen2-Audio 語言骨幹的輸入（v006 layer 0），每個音訊 token 的相同 256/4096 個維度乘以 −1，其他 token、mask、位置、長度、問題與解碼均固定。每種來源有固定的座標集合，任何測試例均不用其動物身分或問題挑集合。T(T(Z)) = Z；符號翻轉保留每一維的絕對值、整體 norm、同條件內所有歐氏距離與內積。這可精確排除介入多給／刪掉資訊，不能保證原聲音本來就足以解題，也不能保證固定模型懂得使用新的座標。源別已知，結論在源別內成立。v009 曾在 block 8 加常數；本版以輸入層無損介入操弄概念對應，不從 QA 分數調方向。

## 事前分析與判準

* 校準只用 v006 train 的九種動物各 24 組。每個輸入取 layer 0 全部內容 token 的平均，再求九個類別中心，各來源減去其九類總中心，各類向量單位化。對每個座標，算音訊與對應動物文字中心乘積的九類平均；挑最負的 256 維（若不足 256 個負值，視為校準失敗）。這是使用已知訓練動物名稱的校準；沒有使用知識題標籤。文字距離只是本次可反駁的一種定義。
* 對照包含 identity、上述 target 與 sham。sham 從非目標維度按訓練音訊 pooled feature 二次矩的 16 個等數量分箱匹配翻轉個數，seed 20261209（TTS 加 1）。若單箱不足則停止。這匹配粗略能量、非精確單 token 位移，不假設三者皆在自然分布內。
* 每例用其中心化單位音訊向量和九個單位文字訓練中心，算「正確類 cosine 減其餘八類平均」。轉換後的音訊總中心同步轉換。記錄 top-1 和原始 margin，按類別等權。分來源先在 validation 測量 target 的平均 margin 是否同時大於 identity、sham；任何不過者不做該源別模型效果主張。另將每類輪流排除於方向校準，報留類結果為診斷（不更換主方向）。train/val/test 為相同九類的新 clip／模板／測試 TTS 聲線。
* 通過幾何門檻的來源，在 validation 各 54 例對三種條件跑 v007 同一九選一辨識。target 正確數須至少為 identity − 2 才進 test。這是行為門檻，與數學可逆性獨立。測試集再查相同幾何與辨識門檻；任一失敗，既存 QA 結果只能描述。
* Test 用 v012 模態中性題，每例四個選項位置循環，三種條件配對。沿用完整 greedy generation 最多 64 tokens 及 v007 parser，格式錯誤算錯；同時跑九選一辨識。每源 54 pairs 才是配對單位；四 rotations 先平均，以九個動物為 cluster，seed 20261209 重抽 10000 次報 percentile 95% 區間、兩種方向變化。只有 target 對 identity 與 sham 的方向一致且兩區間均排除零、且 test 門檻皆過，才稱這個模型及題庫支持對應方向；跨來源／多對比探索，無多重比較校正。差距不明算未定，不能當成等效。逐題 identity 與舊版核對；有基線漂移務必揭露。
* GPU 開跑前核對資源，只用空閒 RLG99 GPU。介入套在語言骨幹 prefill 的 inputs_embeds，只改 audio_token_index 的所有位置；每次檢查實際 bf16 數值兩次翻轉逐位還原，後續 cache decode 不再套用。rank 及 layer 固定、無訓練 adapter。v006 特徵與 manifest、v007 parser、v012 manifest/predictions 為來源；Qwen/Qwen2-Audio-7B-Instruct revision 0a095220c30b7b31434169c3086508ef3ea5bf0a。原始結果不可覆寫。

## 判讀與範圍

若幾何更近、辨識保留，QA 卻下降，即為「這個對齊指標上升一定使這個凍結模型更好用」的局部反例；若 QA 上升，支持局部條件優勢。若只有 sham 也同幅改變，或新樣本更近未驗證，無法把結果歸於語言對齊。單一 sham 不能排除所有幾何干擾。這是在量已訓練模型對座標系的相容性。若允許讀取器在前端乘回相同對角矩陣，兩條路必得相同輸入及輸出；因此無讀取及計算限制時，單憑這種可逆變換無法建立一種表示絕對較好。若要檢驗自然學成的表示或新模型的效率，需要獨立實驗。

## 執行完成與可重現性

原始事前判準在 [protocol.md](protocol.md)。2026-12-09 在 RLG99 執行以下命令，工作目錄為本版本資料夾。GPU 0 啟動前 4 MiB 已用、0% 利用率，無該卡運算程序；沒有使用 RLG00。行為階段正常結束，167.6 秒，PyTorch peak allocated 17,755,510,784 bytes。程式拒絕覆寫已完成的幾何／行為原始輸出。重現時在同層新版本複製程式與 protocol，不複製結果。

```sh
OPENBLAS_NUM_THREADS=1 /home/i_Angus/angus_MAI/.venv-research/bin/python geometry.py
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
env CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 /home/i_Angus/angus_MAI/.venv-research/bin/python -u run.py > behavior.log 2>&1
/home/i_Angus/angus_MAI/.venv-research/bin/python analyze.py
```

首輪 CPU 在 JSON 寫入時遇到 numpy 布林序列化錯誤，轉成 Python bool 後重跑；方向選法、判準與評分均相同。全數 972 個來源特徵 hash、實際讀取波形 hash、輸入 manifest 與程式 hash 已核對。三個條件合批解碼，所有實際介入在 prefill 觸發一次，原樣本每個音訊位置翻回後通過逐位比對。模型 revision、環境與資料來源在 [runtime.json](runtime.json)。稽核核對 1,134 筆預期條件、唯一鍵與正確性。[方向、分數與環境](geometry.json) · [逐例文字 margin](margins.jsonl) · [原始回答](behavior.jsonl) · [配對分析](summary.json)。

## 幾何與行為結果

每格依序為原表示、朝文字翻轉、隨機對照翻轉。幾何分類指以文字類別中心直接猜音訊動物，分數不是模型生成答案。

| 來源與切分 | 文字 margin，三條件 | 文字中心分類正確數 /54 | 模型動物辨識正確數 /54 |
|---|---|---|---|
| sound validation | −.0004 / .0592 / −.0058 | 3 / 37 / 0 | 52 / 49 / 42 |
| sound test | .0017 / .0646 / −.0031 | 6 / 42 / 2 | 未執行 |
| TTS validation | .0053 / .0151 / .0039 | 10 / 19 / 9 | 49 / 49 / 49 |
| TTS test | .0044 / .0113 / .0039 | 4 / 5 / 4 | 53 / 54 / 54 |

sound 的幾何效果在相同九類的新錄音上清楚，模型辨識卻退三題，超過容許兩題；依規則未跑 test 辨識或 QA。TTS 通過兩門檻，但 test 的幾何 top-1 只多一題。留一類於方向選擇之外時，平均 margin 原表示→朝文字為 sound .00157→.00418，TTS .00464→.00478，遠小於已知類別的結果。這個量高度依賴已校準過的動物。

TTS 的 54 題各換四個答案位置。在 216 筆中，知識問答原表示 102（47.2%）、朝文字 94（43.5%）、隨機對照 94（43.5%）。朝文字比原表示多答對 5、少答對 13，淨 −3.70 個百分點，九動物 cluster bootstrap 95% 區間 [−8.80, 0.00]；與隨機對照互有 8 題改善和 8 題退步，淨 0.00 點 [−2.78, +2.78]。沒有格式錯誤。朝文字方向未達事前的 QA 差異判準，兩個 94 不構成效果等價證明。

事後各取一個方向的例子。兩例三條件都能辨識動物。「貓的典型行為」cat_31_tts_rot1 原答 purring，翻轉後答 flapping its wings，隨機對照答 purring；「烏鴉的照護物品」crow_34_tts_rot3 原答 aquarium filter，翻轉後改對 perch，隨機對照仍答 aquarium filter。這些是同一問題上的因果輸入對照，單例無法說明差異由哪個特徵造成。

## 限制、解釋與下一步

1. 語言距離在此只量前綴的中心化 pooled 向量與九個文字中心的對應，一個固定模型、單一層與單一 sham。全 token 的 norm 和資訊可保證，模型讀取這些 token 的方式仍會改變。真聲的驗證門檻僅差一題，不能解讀成廣泛辨識破壞。此方向可能產生訓練中少見的表示。
2. 等數量與能量分箱沒有完全匹配實際 token 位移。TTS test 朝文字與隨機翻轉相對原 token 矩陣的平均位移比例分別約 .551 與 .489。不能把輸出變化量單獨歸因於幾何對齊。
3. 本版合批的 identity 與舊版單例推論有漂移。sound validation 辨識 1/54 筆正誤不同，TTS validation/test 辨識均 0；TTS QA 有 3/216 筆正誤不同（原始回覆 8/216 不同），本版 102 對舊版 103。每個主對比都使用本次同批 identity。只有九個動物、來源群組資訊有限、舊題庫的答案偏好與動物知識限制仍在。
4. 最小結論是同資訊輸入可以改變固定模型的個別答案；提升此文字指標沒有帶來可辨認的 QA 優勢。這未建立全域最優空間，也未釘住推理機制。下一步要測學成的表示及未見操作，而不是看這批 QA 後挑另一個翻轉強度。

### 2026-12-09 補充，核對上述兩個例子的全部選項順序

保留原始單次回答，依相同 gold 與 parser 彙整每個 `sample_id` 的四個 QA 排列。貓的 cat_31_tts 原表示 4/4、朝文字 1/4、隨機 2/4。烏鴉 crow_34_tts 三條件都是 1/4；朝文字時答對的排列從 rot2 換到 rot3。烏鴉的單例確有改答，跨全部排列後未有淨改善。這些仍是事後選出的案例。

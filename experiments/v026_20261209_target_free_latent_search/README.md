# v026 不放音波、不指定概念，搜尋單一連續輸入點

2026-12-09，父版本 v020/v024/v025。事前設計。v024/v025 在已知動物或聲學欄位中解碼；本輪只問沒有真實音訊時，能否找到能被凍結 LALM 穩定描述的人工位置。未知指搜尋前無指定物件或答案詞，範圍仍由「聲源」問法及已有模型詞彙限制。

## 介面與實驗條件

使用既有 Qwen2-Audio-7B-Instruct revision 0a095220c30b7b31434169c3086508ef3ea5bf0a 的凍結語言骨幹；在相同 user prompt 的 audio_bos 與 audio_eos 之間放一個 4096 維向量，直接傳入 inputs_embeds，不送 waveform、不經音訊 encoder。這是輸入層一個 token 的人工壓力測試，和 v024 L31 的觀察點不同。保留原始 prompt、訓練向量、生成輸出與 hash。

* 八個均勻球面隨機點（Gaussian 後定 norm，seed 20261209），半徑固定為模型普通詞表抽樣的 token embedding norm 中位數。此半徑不宣稱等於自然聲源的分布。
* 只對這八點求梯度。兩個訓練問法各要求用一個英文名詞說聲源，不提供詞表或選項。使用模型**完整詞表**的第一 token 分布；先對同一點的兩問平均。最大化「八點平均分布的熵，減去各點平均分布的平均熵」：鼓勵同一點換問法仍集中、不同點有不同輸出。此目標只關乎首 token；成功也不能直接當作語意。Adam 每維單位 RMS 座標 lr .06，32 步，每步投回原半徑。凍結最終步，不按測試結果或 checkpoint 挑點。
* 對照包括原八點、八條同起點的隨機切向步（每步與對應梯度步具有相同球面角移）、零向量，以及明示 dog、bell 的文字正對照（只用來測開放式命名問法）。另對最終點加固定方向 5% norm 擾動後投回球面，測局部穩定性。所有人工點與零向量使用相同的一個音訊槽。文字正對照直接以文字取代整個音訊欄位。權重不訓練。
* 對每個條件 greedy 生成至多 24 個 token，保存兩訓練問法、三個未用於梯度的同義命名問法以及一個不准直接說物件名的用途／特徵問題。以兩訓練問的完整回覆正規化後同名，鎖定候選字串；去掉外圍標點與冠詞、轉小寫，必須是單一英文字詞；模糊詞（如 sound、audio、source、unknown、noise）另報，不算具體發現。嚴格不合格式可能低估實際近義回答，因此保留原文。三個新問法至少二個同名、近鄰擾動的三問至少二個仍同名、零向量在新問法不足二次同名，才通過最低命名門檻。另報同個問法把點換成其他七點後是否仍輸出原名，以免把共同先驗當成點的作用；至少兩個不同具體名通過才稱找到可區分的人工候選。逐點觀察特徵問答，無外部真值，不當獨立物理驗證。所有條件完整報。
* 此處沒有從人類或現實取得正解。即使輸出一個詞也可能是 soft prompt、回答習慣或 token 拼寫，不自動等於有真實聲音對應、自然概念區、或比文字更好推理。若答題口吻或首詞被操控而跨表述不成立，即以負結果報告。計算只用查核後空閒 RLG99 卡。

## 方法脈絡

凍結模型、優化連續輸入的做法與 soft prompt 有關；本輪的目標沒有事前指定標籤。[Lester 等人，EMNLP 2021](https://aclanthology.org/2021.emnlp-main.243/)。

## 執行結果

RLG99 GPU3 啟動前 4 MiB、0% 利用率、沒有該卡運算程序，未用 RLG00。只載入 Qwen2-Audio 原權重的語言骨幹至 GPU。實際命令如下，工作目錄為本版本。torch、transformers、tokenizer、模型 revision、GPU 快照、seed、半徑、耗時、輸出及程式 hash 在 [runtime.json](runtime.json)。完整逐步 objective 在 [trace.jsonl](trace.jsonl)，[原始 210 個回答](responses.jsonl) 與 [分析結果](summary.json) 保留所有失敗。

```sh
env CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 /home/i_Angus/angus_MAI/.venv-research/bin/python -u run.py > run.log 2>&1
/home/i_Angus/angus_MAI/.venv-research/bin/python analyze.py
```

八個隨機點在第一個搜尋問法都答 cough；零向量也答 cough，第二問都偏 keyboard。梯度把首 token 的目標值從 0.00383 提高到 1.63428 nats（八點上限 ln 8 ≈2.079）。但 8/8 在兩個搜尋問法未能給出同一個完整名稱，0/8 通過事前命名門檻。第 7 號點先答 Kettle，另一搜尋問法答 keyboard，三個新問法依序答 Umbrella、Bread、Book；第 3 號先答 mallet，再答 User。5% 擾動仍常保持同一問題下的回覆，但換問題即改答。等角步長隨機走對照沒有通過命名門檻。文字正對照 bell 五問均可解析為 bell；dog 混答 Bark 或整句，揭示題幹有把「事件」「製造聲音的物件」混問與嚴格解析的限制。已核對原文，不能只歸咎於解析器。增加訓練目標並不等於發現新概念。

下一輪可診斷第一問自行出現的具體物件名，在只優化名稱的情況下能否轉移到未見的用途／物理特徵。必須將這種後續名稱監督明確標記。

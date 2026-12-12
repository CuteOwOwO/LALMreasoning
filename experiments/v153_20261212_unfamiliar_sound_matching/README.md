# v153 陌生聲音是否配得回原檔

父版 v084/v102/v123/v152。依使用者 2026-12-12 指示，先測兩段缺乏現成來源名稱的聲音，再測一句正確的共同描述會不會影響模型使用原音。此為探索試驗。設計在看到輸出前固定。

40 對合成電子聲，半數讓配對差別可描述為音高輪廓，半數固定輪廓而改變音色。另從 v081 的既有音檔中依固定種子選 24 對跨類別真聲、16 對同類別真聲，不共用原始來源。合成聲全部為五秒，同對音量標準化且聲音起訖相同。真聲沿用五秒音檔。每組交換兩個參考的順序，逐一將兩段都當成目標，問第三段是 A 還是 B。比較原檔複本、按相同規則降音量、原檔加中性句。合成組加真實共同描述、分別列出兩段的波形生成特徵。另問模型每段合成音的自由描述，保存原文。「陌生」是生成設計，不代表不存在可描述的聲學差異。沒有正式人類辨認測試。

主要判讀用每對四題，報兩種目標均跟對的比例與選項勝出率。以來源對重抽，每組別報點估計與配對區間；另報原生輸出首 token 正確率。正確的共同句若比原音及中性句都低，才支持有方向明確的干擾。詳細敘述列參考差異，供檢查增加正確資訊能不能改善。合成對與自然對的可聽難度沒有校正，差距不能單獨歸因於可命名程度。音量條件仍是同一錄音，不能推廣到跨實例辨認。

資料由 `python3 prepare.py` 生成到版本的 stimuli 資料夾，manifest 逐素材保存 SHA-256。模型是凍結的 Qwen2.5-Omni-3B 與 Qwen2-Audio-7B。RLG00 前檢後，以 `CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u score.py . omni` 與 `CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u score.py . audio` 執行。分析用 `python3 analyze.py .`。執行狀態待開始。

## 執行與輸入核對

在 RLG00 使用 physical GPU0（7B）與 GPU1（Omni），啟動前均為 2 MiB／0%、無 compute process。從 repo root 各跑一個共用推論程序，參數分別為 `0/audio` 及 `1/omni`，完整實際命令如下，其中 `GPU` 和 `MODEL` 代入前述值。

```sh
CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /mnt/local/i_Angus/mai-latent-venv/bin/python -u \
  experiments/v153_20261212_unfamiliar_sound_matching/score.py \
  experiments/v153_20261212_unfamiliar_sound_matching \
  experiments/v154_20261212_truthful_caption_tradeoff "$MODEL"
```

題本在 v153 及 v154 共 2,224 題／模型。v153 的 1,360 筆包含 80 則自由描述，其他皆為單 token A/B 作答。逐題對齊題本與輸出長度、答案平衡、音訊佔位數，240 個合成 WAV hash 與長度通過檢查，真聲 hash 由 scorer 讀取時檢查。最初的 Python 3.10 不支援 `hashlib.file_digest`，因此在產出凍結題本與執行前改為分塊讀取，沒有失敗的模型輸出。合成對使用相同的峰值正規化，RMS 未配平。用 CPU 執行 `verify_inputs.py` 抽查每組第一對，兩個 processor 的原檔／複本特徵逐值相同，另一段特徵不同。來源、軟體與權重 hash 見 runtime JSON，分析保存群聚 bootstrap 區間。

## 完成結果

RLG00 7B 468.5 秒、Omni 920.5 秒（包含各自首版的驗證／推論，模型載入另外計）。下表為嚴格首 token 正確率。

| 模型 | 合成原檔 | 合成等比例減音量 | 合成共同描述 | 合成詳細描述 | 跨類真聲原檔 | 同類真聲原檔 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-Audio-7B | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% | 50.0% |
| Qwen2.5-Omni-3B | 50.0% | 50.0% | 50.0% | 50.0% | 52.1% | 50.0% |

合成聲兩個模型都在全部 80 個固定參考順序裡沒有一個同時跟對兩個目標。Omni 的 40 對有 20 對自由描述逐字相同（忽略大小寫與首尾空白），7B 為 0 對，且部分描述給了兩段不同的聲源名。這些素材只能稱為沒有真實聲源的合成音，不能把整批都當成沒有可用名稱。跨類真聲可推動 Omni 連續選擇分數（目標切換 +0.938 log odds vs 合成 +0.105），但只在 48 個固定順序中有 2 個能同時選對兩個目標。7B 四組同樣度量在 −0.027 到 +0.031 log odds。所有合成加描述條件都在機會水準，沒有可觀察的共同敘述傷害。選項／自然參考的題意控制先看 v155 與 v157。

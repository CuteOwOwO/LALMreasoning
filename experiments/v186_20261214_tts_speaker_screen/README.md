# v186 真人新詞研究 A 的前測：合成聲線能否跨句辨認

2026-12-14 台北。父版 v161、v159；接續 A「換人教」的可行性。v161 短詞三段辨人中，同詞條件直接題的 80 個回答全選 A，40 個換序組合無一組兩答皆對。這一輪把問題簡化為兩段聲音是否來自同一聲線。凍結 Qwen2.5-Omni-3B 與 Qwen2-Audio-7B-Instruct，無訓練。

## 事前設計

同一台 FFmpeg/libflite 的 slt、rms、awb、kal 四種聲線。四聲線的六種配對各搭兩組不同英文短句，每個區塊的兩位聲線都念同樣文字。以 16 kHz、單聲道 PCM、等總長、等整段 RMS 呈現。自然發聲長度、局部節奏及聲線模型的音訊特性可有差異。不使用測試分數挑素材。這項測試量的是合成聲線辨識，沒有辨認真實人物身分或定位音色線索。

跨句主條件固定一段聲音，以另一句的相同／相異聲線版本組成正反題。對每組內容交叉兩個目標聲線、兩種同異、兩種音訊順序及兩種 A/B 定義。目標與比較文本是相同的兩句，不出現在文字提示。另用同句逐位複本 vs 同句異聲線做正控制，後者無法驗證跨句同講者。每個區塊每個條件 16 題，總計每模型 384 題。

主要指標是跨句成對跟對率。固定聲線目標、音訊順序與回答映射，只把比較聲換成另一位念相同句子，兩個答案都對才得分。每模型 96 對。門檻先固定為跨句至少 48/96 對兩題皆對，且同聲線與異聲線單題各至少 70%。另報每對聲線、同句複本控制、原始 A/B 選擇及 8 格全對作診斷。六對重複使用四個聲線，不把 192 題當獨立樣本，也不推論全部講者。正控制若也不過，保留題面或模型不能完成同異比較的可能。分數大小僅用於診斷，主判定限全詞表首 token 正確。

## 執行與結果

事前凍結見 [PLAN.md](PLAN.md)。沿用 [v153 scorer](../v153_20261212_unfamiliar_sound_matching/score.py)。兩個模型以 BF16 SDPA 計算 A/B 候選與全詞表首 token。執行前 RLG00 兩卡各 2 MiB、0%、無計算程序，runner 各自再核對。模型實際 revision、權重與 scorer 雜湊及環境見 [Omni runtime](runtime_omni.json) 和 [Audio runtime](runtime_audio.json)。題本 SHA-256 `45dc1e26d52a061c75c6f2c59c29a76e5404c3c60e14ceb840c5e76000a2916b`。FFmpeg 4.4.2、libflite 2.2-3。所有 48 個 WAV 按 manifest 驗證 SHA、16 kHz、單聲道 16-bit、3 秒、整段 RMS 接近 .040。聲音可由同一套工具重新生成。

```sh
# RLG99，repo root
python3 experiments/v186_20261214_tts_speaker_screen/prepare.py

# RLG00，repo root，兩張卡分別執行
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v153_20261212_unfamiliar_sound_matching/score.py experiments/v186_20261214_tts_speaker_screen audio > experiments/v186_20261214_tts_speaker_screen/audio.log 2>&1
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v153_20261212_unfamiliar_sound_matching/score.py experiments/v186_20261214_tts_speaker_screen omni > experiments/v186_20261214_tts_speaker_screen/omni.log 2>&1

# CPU 核對分析，已有 summary 時請勿覆寫
python3 experiments/v186_20261214_tts_speaker_screen/analyze.py omni audio
python3 experiments/v186_20261214_tts_speaker_screen/acoustic.py
```

並行的探索性材料診斷以沒有訓練的粗略長時頻譜距離做跨句比較。24 個跨句目標中，頻譜距離全數較接近同聲線。只用有效發聲長度則 16 對較接近同聲線、7 對較接近不同聲線、1 對打平。這證明素材中存在可測的聲學線索。無法由此判定線索是人聲音色、發音節奏，或合成聲線個別的頻譜特性。腳本和數字見 [acoustic.py](acoustic.py) 與 [acoustic.json](acoustic.json)。

兩個程序均正常退出，兩卡回到 2 MiB、0%，沒有計算程序。Omni revision `f75b40e3da2003cdd6e1829b1f420ca70797c34e`，Audio revision `0a095220c30b7b31434169c3086508ef3ea5bf0a`。評分耗時 Omni 103.4 秒、Audio 76.6 秒，另有模型載入與雜湊時間。共同 768 筆輸出均核對題本雜湊及完整行數。

| 模型 | 跨句同聲線 | 跨句異聲線 | 跨句兩題都對 | 同句複本／異聲線兩題都對 | 事前通過 |
|---|---:|---:|---:|---:|---|
| Omni-3B | 85/96 | 29/96 | 18/96 | 2/96 | 否 |
| Qwen2-Audio-7B | 46/96 | 52/96 | 2/96 | 2/96 | 否 |

Omni 在跨句 192 題答對 114 題。固定問句，只換第二段聲線時，96 組中有 69 組分差往正確方向移、15 組平手、12 組反向。Qwen2-Audio 分別 45、8、43，且跨句 186/192 選 A。Omni 的同句複本診斷 96/96 正確，但同句的異聲線只答對 2/96。四種回答排列全對，兩個模型跨句皆 0/24。分聲線組、各層級數字見 [summary.json](summary.json)。兩者均未達 A 研究的辨人行為門檻。Omni 分差有訊號，另做直接 Yes/No 和輸入端向量讀取。這輪未測跨聲線辨怪詞。

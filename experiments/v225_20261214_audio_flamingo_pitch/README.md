# v225 Audio Flamingo 3 音高基線與音訊對照

2026-12-14 台北。v224 的 Qwen2-Audio 與 Voxtral 都未達既定聲學門檻。在同一 32 人、兩個 ±500 cents 世界、兩種播放順序和兩種代號映射上，增加具音樂和環境聲訓練定位的 NVIDIA Audio Flamingo 3。固定 nvidia/audio-flamingo-3-hf 7d4bae64ee29878af6504ae6f6bb3e40492838ad，非商業研究授權。只用四個 safetensors 分片，使用模型原生 chat template。兩方向各需 22/32 來源的合成分差方向正確。

另外給三個外部模型同一組簡易音訊正控制。以 v209 manifest 的固定順序兩兩配對不同說話者和不同短句（共 16 對），每段取 0 級的第一個渲染版本。問其中哪段含第一個來源的逐字稿片語，對調播放與 A/B。先以相同評分驗證模型能讀取兩段音訊並遵守選項。正控制量度涵蓋語音辨識與比對，與音高比較分開報告。凍結權重、原始音檔 SHA、固定模型環境與 FP32 候選分數。

## 完成結果

| 模型／輸入 | 逐字稿比對首選 | 平衡後來源對方向 |
|---|---:|---:|
| Qwen2-Audio，兩段音訊 | 43/64 | 16/16 |
| Voxtral，兩段音訊 | 64/64 | 16/16 |
| AF3，單段串接 | 32/64 | 0/16（全部合成分差平手） |

在 AF3 單段串接格式下，兩個音高方向正確為 17/32 及 10/32（合併有／無前導空白的 A/B token 為 19/32 及 17/32），單次首選為 131/256。AF3 的音高結果未達門檻，較弱的正控制使此格式不足以作機制對照。Qwen2-Audio 及 Voxtral 的正控制顯示兩段錄音可以進入任務。在 Voxtral 驗證文字路徑的後續實驗見 v226。

AF3 使用 Transformers 5.3.0，分片由官方 revision 下載，其他兩模型使用 Transformers 4.57.1。AF3 官方 processor 每筆輸入接受一個 audio，因此將波形以 0.4 秒靜音串接，預處理出的真實 740 幀遮罩保留。首次模型執行在輸入浮點型別不符時停止，第二次在編碼器所需的 3000 幀卷積輸入未補齊時停止。兩次都未寫預測；保留日誌和環境。成功版使用 BF16 輸入和預設的最大長度補齊。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v225_20261214_audio_flamingo_pitch/measure.py qwen2_audio
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v225_20261214_audio_flamingo_pitch/measure.py voxtral
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/af3_7d4bae6/deps CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v225_20261214_audio_flamingo_pitch/measure.py audio_flamingo3
OPENBLAS_NUM_THREADS=1 python3 experiments/v225_20261214_audio_flamingo_pitch/analyze.py
```

[逐條件結果](summary.json) · [AF3 官方模型卡](https://huggingface.co/nvidia/audio-flamingo-3-hf)

2026-12-14 更正。後續發現此版本 AF3 Transformers 短錄音的多筆 native forward 有音訊向量錯位風險，v225 的 AF3 行不適用於能力比較。Qwen2-Audio 與 Voxtral 使用各自的原生配對流程，其結果保留。AF3 同資料的逐筆 native 重算見 v231。

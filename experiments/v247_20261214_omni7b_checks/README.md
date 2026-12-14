# v247 Omni-7B 原生音高與規則基線

2026-12-14 台北。使用 Qwen 官方 Qwen2.5-Omni-7B，revision ae9e1690543ffd5c0221dc27f79834d0294cba00。按 safetensors index 下載含 Thinker 的前四個 shards，重建 Thinker 權重清單並檢查所有 Thinker keys 都在，GPU 只載 Thinker。固定 BF16、凍結、原生 decoder、禁 KV cache。先沿用 v224 音高刺激、文字和 ±500 cents 排列。每 32 來源從音序加映射四排列得到方向合成分差，兩側都至少 22/32 才進入音高層干預和加法。另跑 v238 逐字稿基線的兩種提示順序。各條件保存原生 A/B logits 與全詞表首選，記 GPU、revision、雜湊和環境。

## 完成結果

| Omni-7B 評估 | 結果 |
| --- | --- |
| 音高 −500／+500 cents | 原生四排列合成 19/32 ／ 18/32，實際首選 149/256 |
| 候選與規則交換 | 問句先 119/128、規則先 64/128；兩種候選順序均正確反轉為 16/16 ／ 0/16 |
| 原逐字稿二選一的聲學基線 | X 與 Y 的合成方向各 16/16，乾淨 decoder 重播兩邊皆答對 64/64 |
| 詞句兩階段窗口 | 音訊到前文 L14–18，前文到最後位置 L18–21 |
| 詞句後段窗口因果驗證 | 正常傳遞 39/64 改答，關掉四層降到 4/64，只開四層恢復 12/64 |
| 四層恢復的詞句分差 | 63.2% 的完整傳遞改變，只讀原位置的直接反向音訊 0/64 改答 |

音高兩向都未達 22/32 的固定門檻，因此只報凍結基線，音高窗口與加法介入沒有執行。音高 A/B 首選近均衡（125／131），合成分差零值分別 7、4 題。詞句的供體反轉與兩階段窗口以另列的 v233 直接映射格式測試。詞句自換全關端點逐批精確。階段依 v208 六對開發錄音選定，在 v209 的 16 對保留錄音驗證。參見 [彙總](summary.json)、[詞句窗口選擇](lexical_circuit/selection.json) 與 [音高權重雜湊](pitch/runtime.json)。

四個官方 shard 的原始 SHA-256 在 runtime 保存，Thinker 子集載入報告無缺失鍵、意外鍵或形狀不符。第一次音高彙總因 NumPy 整數的 JSON 型別停止，改成 Python 整數再分析同一份 256 筆原始資料。模型無需重跑。

```sh
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 /mnt/local/i_Angus/mai-latent-venv/bin/hf download Qwen/Qwen2.5-Omni-7B --revision ae9e1690543ffd5c0221dc27f79834d0294cba00 --local-dir /mnt/local/i_Angus/lalm_reasoning/omni7b_ae9e1690 --include "*.json" "*.txt" "model-0000[1-4]-of-00005.safetensors"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v247_20261214_omni7b_checks/measure.py subset
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v247_20261214_omni7b_checks/measure.py pitch
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v247_20261214_omni7b_checks/measure.py lexical
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v247_20261214_omni7b_checks/lexical_circuit.py
python3 experiments/v238_20261214_candidate_mapping_factorial/analyze.py experiments/v247_20261214_omni7b_checks/lexical
python3 experiments/v247_20261214_omni7b_checks/analyze.py
```

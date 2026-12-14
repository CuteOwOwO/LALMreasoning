# v267 自然供體的文字交換能否跨模型重現

父版 v233/v261。直接沿用 v233 的四個模型、16 對真人語音測試、候選順序和預選窗口。每個供體正常聽到相反錄音，受體保持原本錄音。只改最後位置所讀到的音訊後前文 K/V。供體與受體文字和 token 位置逐項相同。對比自換前文、預選窗、全層和等寬相鄰窗，並列 v233 已有的人工注入數字。自換須精確重現。主結果是以來源配對的有向 A/B logit 變化差，比較固定窗與相鄰窗，並回報乾淨雙對者的全詞表首選。既有留出素材重用，結論描述干預對本題的跨模型範圍。

## 完成結果

四模型的乾淨 X/Y logits 分差與全詞表首選逐筆等於 v233。自換端點全通過。只開既定四層的正常供體文字 K/V 即可帶來以下影響。

| 模型 | 固定讀取窗 | 只換四層改答 | 全層換入改答 | 四層效應 | 四層佔全層分差 |
| --- | --- | ---: | ---: | ---: | ---: |
| Omni-3B | L24–27 | 64/64 | 64/64 | 7.351 | 86.2% |
| Voxtral | L14–17 | 63/64 | 64/64 | 9.293 | 91.3% |
| Qwen2-Audio | L16–19 | 31/62 | 62/62 | 6.276 | 50.1% |
| Audio Flamingo 3 | L19–22 | 61/64 | 64/64 | 5.262 | 62.9% |

每個模型的固定窗均高於各自的前後相鄰等寬窗，配對區間皆排除零。相鄰窗中只有 Qwen2-Audio 的較晚窗有 4 個改答，其餘均無。只換固定窗的效果有 5.3–9.3 logits，跨模型的共同結果是存在強而集中的前文讀取窗口，同時保留程度不同的窗外作用。這四模型使用的是單段真人語音候選匹配，與 Omni-3B 的音高條件不同。

模型依序用 RLG00 GPU 0。Voxtral 使用 `PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages`，AF3 使用 `PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/af3_7d4bae6/deps`。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v267_20261215_native_lexical_handoff/measure.py MODEL
python3 experiments/v267_20261215_native_lexical_handoff/analyze.py MODEL
```

MODEL 選 `omni`、`voxtral`、`qwen2_audio` 或 `audio_flamingo3`。每個模型資料夾含原始逐題輸出、執行環境及分析區間。

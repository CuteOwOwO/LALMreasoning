# v247 Omni-7B 原生音高與規則基線

2026-12-14 台北。使用 Qwen 官方 Qwen2.5-Omni-7B，revision ae9e1690543ffd5c0221dc27f79834d0294cba00。按 safetensors index 下載含 Thinker 的前四個 shards，重建 Thinker 權重清單並檢查所有 Thinker keys 都在，GPU 只載 Thinker。固定 BF16、凍結、原生 decoder、禁 KV cache。先沿用 v224 音高刺激、文字和 ±500 cents 排列。每 32 來源從音序加映射四排列得到方向合成分差，兩側都至少 22/32 才進入音高層干預和加法。另跑 v238 逐字稿基線的兩種提示順序。各條件保存原生 A/B logits 與全詞表首選，記 GPU、revision、雜湊和環境。

狀態為預先設計，執行結果見 README。

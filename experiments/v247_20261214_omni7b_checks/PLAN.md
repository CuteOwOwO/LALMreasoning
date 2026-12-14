# v247 Omni-7B 原生音高與規則基線

2026-12-14 台北。使用 Qwen 官方 Qwen2.5-Omni-7B，revision ae9e1690543ffd5c0221dc27f79834d0294cba00。按 safetensors index 下載含 Thinker 的前四個 shards，重建 Thinker 權重清單並檢查所有 Thinker keys 都在，GPU 只載 Thinker。固定 BF16、凍結、原生 decoder、禁 KV cache。先沿用 v224 音高刺激、文字和 ±500 cents 排列。每 32 來源從音序加映射四排列得到方向合成分差，兩側都至少 22/32 才進入音高層干預和加法。另跑 v238 逐字稿基線的兩種提示順序。各條件保存原生 A/B logits 與全詞表首選，記 GPU、revision、雜湊和環境。

若原生音高門檻通過，使用 v208 dev-clean 的前 6 位選五層聲音讀取窗口，接著選四層的前文到答案窗口。窗口從開發組固定後，重跑 v209 留出說話者的 +500、−500 與 0 cents。沿用 v233 的端點、窗口切除與恢復，並封存 Q/M 個別效果再跑聯合。7B decoder 深度 28，窗口由資料重新選。本輪混合預測只用兩個外側極值。字詞與規則順序比較先保留原生行為基線。

狀態為預先設計，執行結果見 README。

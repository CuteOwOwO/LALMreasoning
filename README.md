# Audio representation 與答題可用性研究

同樣表示一個東西，為什麼不同表示讓下游推理表現不同？這裡用真實動物聲、文字和 TTS，在凍結的 Qwen2-Audio 中分別測量概念是否可讀、文字分布、以及模型能否利用概念回答問題。

## 兩個核心研究目標

1. **找出表示相同東西、推理能力卻不同的表徵。** 先界定題目需要哪些資訊，獨立核對候選能否提供這些資訊、辨識信心是否相近，再用同一模型和同一批新題檢查差距能否重現。
2. **找出表徵空間裡哪些位置適合推理。** 用已知樣本提出候選區域或可測量的特徵，再用留出的表示和題目測它能否預測推理表現，並辨認優勢適用於哪些運算及算力條件。

真聲、文字與 TTS 是目前的實證入口。文字區的邊界和概念的辨識信心是拿來檢驗這兩個問題的量。候選位置也可以來自其他模態或連續向量搜尋。

- [用五個種子掃描新概念位置，逐點以自由描述和物種替換驗證（v071–v077）](MD/omni_seed_search_20261210.md)
- [Omni 的五種「狗」、同聲音可逆入口與選點結果（v064–v070）](MD/omni_entry_campaign_20261210.md)
- [v060–v062 同樣知道物種，調換規則列序與等長靜音後差多少？逐物種圖與報告](experiments/v062_20261210_duration_matched_silence/README.md)
- [有限步決策研究報告與圖表](MD/finite_horizon_research_20261210.md)
- [v041 新規則跨模態比較與 v044 嚴格信心配對](experiments/v041_20261210_balanced_rule_transfer/README.md)
- [v042 缺席類拒判](experiments/v042_20261210_open_set_absolute_support/README.md)
- [v043 單一位置概念方向介入](experiments/v043_20261210_concept_direction_intervention/README.md)
- [v036 語意配對、文字分布與數學推導](experiments/v036_20261210_semantic_transfer_text_region/README.md)
- [v037 九類新句型檢索、缺席類對照與下一輪設計](experiments/v037_20261210_cross_template_retrieval/README.md)
- [辨識信心配對與知識題結果 v031–v033](experiments/v033_20261210_cross_example_dog_matching/README.md)
- [v006–v013 結果與限制](MD/overnight_findings_20261209.md)
- [完整實驗版本索引](experiments/INDEX.md)
- [本研究串對話 JSON](conversations/lalm-research-20261209-10.json)

v036 和 v037 均使用先前保存的向量做 CPU 分析。既有結果顯示全向量的跨模態距離很大，同時可用來在已知文字庫中找對概念。v041 加入外生規則，v043 的單位置概念介入未翻轉辨識。權重、原始 SAKURA 音檔與主要 activation 集合留在 RLG99，本庫以 manifest、SHA-256、程式、分析及現有問答記錄保存可追溯性。多數舊腳本需要本機資產路徑，換主機時先核對檔案與修正路徑。實驗用 WAV 不隨 Git 提交。

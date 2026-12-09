# Audio representation 與答題可用性研究

同樣表示一個東西，為什麼不同表示讓下游推理表現不同？這裡用真實動物聲、文字和 TTS，在凍結的 Qwen2-Audio 中分別測量概念是否可讀、文字分布、以及模型能否利用概念回答問題。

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

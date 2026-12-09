# v014 方法合理性：兩個相關研究視角

2026-12-09，於v014執行期間查核官方paper頁／摘要；未據此修改正在執行的條件、題目或事前判準。不是系統性新穎性檢索，也不把摘要當成全文機制驗證。

[Concept Bottleneck Models，ICML 2020](https://proceedings.mlr.press/v119/koh20a.html)研究先預測人可理解的概念，再以概念預測最終標籤，並能修改預測概念後觀察輸出。它支持把「中間概念」當成可測、可干預的研究對象。本版是凍結既有audio模型、用自己預測的動物名稱作外部文字介面，沒有訓練原文的concept bottleneck架構，也不使用人工修正概念作本方法成績。

[Socratic Models: Composing Zero-Shot Multimodal Reasoning with Language](https://arxiv.org/abs/2204.00598)提出用多模態資訊prompting組合多個預訓練模型、交換資訊而不微調。本版同一個audio-language模型分兩次呼叫、以動物名稱文字連接；「以文字交換已抽取內容」的思路相關，但模型數、任務與資訊介面都不同。

因此先辨識再作答是合理的兩階段基線，並非單靠設計就有新穎性或原因解釋。v014要問的是：在固定同題、預測而非oracle名稱、保留／移除audio、generic與循環替換名稱控制下，哪些條件真的影響答案。觀察方法增益，與證明自然embedding差距的因果機制，是不同證據。

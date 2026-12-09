# v008 結果：固定audio路徑的總長度

與v006完全相同的配對與split；真實聲音及TTS僅末尾補零到相同總長度。文字activation原樣重用。這版沒有改模型權重或增加adapter。

資料稽核：兩種audio各324筆的(input tokens, content tokens, audio seconds)全部相同：`(439, 425, 17.0)`。文字activation逐值一致。仍未控制活動聲音長度與頻譜，因此不能稱消除所有模態線索。

以下位置由v006的validation選定，未在這版test挑最佳層。

| 位置 | 固定長度資料內sound/TTS分類 | 固定長度九概念分類 | 原資料訓練→padding test概念分類 |
|---|---:|---:|---:|
| anchor L31 | 100.00% | 100.00% | 100.00% |
| content_mean L8 | 100.00% | 83.33% | 67.90% |

## 解讀邊界

若sound/TTS仍可分，表示結果不只依賴不同總token數／anchor位置；不表示它們沒有共同語意，也不表示可分性造成推理差距。原訓練probe的跨條件概念表現可檢查內容讀出是否對padding穩定，但不能保證每個任務資訊都保留。

完整數據及圖在analysis/，兩種normalization與所有層都保留。原v006的test已被觀察過，因此這是同資料上的控制實驗，沒有冒稱全新獨立驗證。後續行為影響需另跑新版本。

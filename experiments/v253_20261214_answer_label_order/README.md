# v253 改變作答字母與末尾的列舉順序

父版本 v249。v249 的 Omni-3B 在改寫的規則先提示中，大多按候選位置選預設字母。這輪沿用同樣模型、19 位說話者、錄音、候選文字及規則句型，交叉更換字母集合與末尾「請用這四個字母回答」的列舉順序。規則條款維持依字母正序列舉。每條件 1,520 筆，其中 1,368 筆是四個位置全部重新映射。讀原生最後位置 logits 及全詞表首選。

| 字母與末尾順序 | 全部重映射答對／1,368 | 選依字母正序的預設／1,368 | 選依末尾列舉的預設／1,368 | 正常映射答對／152 |
| --- | ---: | ---: | ---: | ---: |
| ABCD，正序 | 15 | 1,345 | 1,345 | 152 |
| ABCD，反序 | 24 | 1,334 | 19 | 152 |
| WXYZ，正序 | 422 | 548 | 548 | 149 |
| WXYZ，反序 | 549 | 430 | 550 | 123 |

ABCD 只倒轉末尾列舉，預設答案仍多依原字母順序。WXYZ 正序較 ABCD 正序，重映射提高 29.75 個百分點，配對說話者 95% 區間 [+28.51, +30.92]，正常映射少 3/152。對 WXYZ 再反轉末尾列舉可多救 127 題，但正常映射下降到 123/152。四個條件的全詞表首選均符合指定字母格式。WXYZ 的輸出分布偏向 Y、Z。這些是單模型、兩組字母與一種任務的結果。替換作答符號顯著改變行為，仍未確定是字母使用習慣、token 特性，還是這些因素和提示的交互作用。

ABCD 正序條件與 v249 改寫條件逐行相等。首次 WXYZ 零筆輸出即停，原因是共用腳本把普通映射硬編成 ABCD。ABCD 的完整結果保留無修改。修正只在本版的 native_runner.py，普通映射改用當次字母。原啟動器以 initial_measure.py 保留。WXYZ 兩組由 GPU 1 完成。完整數字見 [summary.json](summary.json)，每個條件的 scores.jsonl 保存資料、映射和逐題輸出。

```sh
cd experiments/v253_20261214_answer_label_order
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON=/mnt/local/i_Angus/mai-latent-venv/bin/python
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u initial_measure.py
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u measure.py --replacement-only
python3 analyze.py
```

在全新輸出路徑重跑時，直接執行 measure.py 即可一次得到四個條件。上方 initial_measure.py 記錄原來執行 ABCD 的方式，跑到第一個 WXYZ 條件會出現預期已修正的錯誤。

# v269 L26 的查詢更新是否改變 L27 的前文傳遞

父版 v263。固定 v214 的說話者、乾淨供體、兩個已知窗口層。分別選 L26 及 L27 要換入哪一組元件（無、K、V、KV），交叉 L27 Q 自然更新或固定成乾淨 X。L26 的 Q 一律自然運算。同層其他頭、位置、後續 residual 與 MLP 照計算。主要比較 V/V 的自然及固定 L27 Q 條件，並將總差拆成 L26 已有 V、L27 讀原 V 的效應，與 L27 再引入 V 的額外效應。K/K、KV/KV 及全 X 為對照。逐說話者配對區間，另報方向性首選。沿用 v263 素材與層數，屬原結果的因果診斷。

## 完成結果

32 位說話者、128 個排列，乾淨雙對子集 48。全 X 端點逐位通過。效應以相對 X 的反向位移計算。

| L26 前文介入 | L27 前文介入 | L27 Q | 位移 | 改答 |
| --- | --- | --- | ---: | ---: |
| V | 無 | 自然 | .1172 | 12/48 |
| V | 無 | 固定 X | .0140 | 1/48 |
| 無 | K | 自然 | .1971 | 23/48 |
| V | K | 自然 | .3104 | 42/48 |
| V | K | 固定 X | .2116 | 26/48 |
| K/V | K/V | 自然 | .3205 | 46/48 |

當 L27 完全未得到供體 V，固定 L27 Q 依然使 L26 V 的位移減少 .1032 [.0574,.1537]。如果在 L27 額外換入 V，固定 Q 的效應變化只有 −.0025 [−.0069,.0018]，因此 v263 的 V 效應主要走 L26 介入→L27 查詢更新，而非 V 必須再傳一次。只換入 L27 K 的效應 95% CI [.1144,.2911]，固定或放開此層 Q 結果相同，因該條件前一層未動。這是同一音高任務兩層各自的干預依賴，尚未定位受影響的 L27 attention 來源或必要的個別頭。

```sh
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v269_20261215_query_update_between_layers/measure.py
python3 experiments/v269_20261215_query_update_between_layers/analyze.py experiments/v269_20261215_query_update_between_layers query_update
```

[逐題輸出](results/) · [配對分差及區間](summary.json) · [執行環境](runtime.json) · [入口程式雜湊](entry.json)

# v263 文字傳遞的 Q、K、V 分解

父版 v261/v214。使用正常供體，因子 Q 是最後位置的查詢，K/V 是音訊之後的非末尾文字位置。在 L26–27 和 L28–29 各測八種組合。基準 Q 及前文 KV 一律由同層的正常 X 計算，也會先跑全 X 的精確端點。受體後續自然重算。Q 替換會影響末尾位置在該層對所有來源的讀取，需將同 Q 下 Y KV 相對 X KV 的有向對比和單獨改 Q 並列。主要比較固定正常 X Q 的 V-only、K-only 和 KV，及 Q 是否在晚窗增加對換入 Y KV 的敏感性。另在固定 L26–27 測試乾淨 X/Y 音訊 KV 的逐態保持。此版本分析比較重用的素材，混合 Q/K/V 結果描述干預。

## 完成結果

32 位說話者、128 個排列，乾淨雙對子集 48。全 X 端點精確重現，使用未固定 Q 的完整 KV 亦重現 v261。表內分差位移以向 Y 為正。

| L26–27 換入項目 | 自然更新作答 Q | 固定作答 Q 為乾淨 X |
| --- | ---: | ---: |
| 只換 K | .2002（23/48 改答） | .1987（23/48） |
| 只換 V | .1214（12/48） | .0207（1/48） |
| 同換 K/V | .3205（46/48） | .2149（27/48） |

固定 X Q 後 K-only 的 95% CI [.1151,.2935]，V-only [.0070,.0373]。改以 Y Q 時，完整 KV 的邊際效應為 .2154，與固定 X Q 的差 +.0005 [−.0103,+.0097]。L28–29 固定 X 或 Y Q 均未恢復 L26–27 的正向前文傳遞。單獨換 Y Q 即有 .1157 位移，因 Q 會改末尾位置對所有位置的讀取，勿將這個值單獨當作前文資訊傳遞。固定原 Q 與自然演進對 V/KV 的差異提示跨層計算，下一版再定位到個別層。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v261_20261215_native_text_handoff/measure.py experiments/v263_20261215_handoff_qkv qkv
python3 experiments/v261_20261215_native_text_handoff/analyze.py experiments/v263_20261215_handoff_qkv qkv
```

[逐題輸出](results/) · [分差及區間](summary.json) · [執行環境](runtime.json)。實際執行的共享程式比目前命令多存一個 entry_sha 欄位，計算一致。

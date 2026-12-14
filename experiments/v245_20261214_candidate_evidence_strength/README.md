# v245 候選聲學干預的 5×5 強度

2026-12-14 台北。沿用 v244，但兩候選各讀對應自己語句的錄音。每層各候選獨立以 α=0、.25、.5、.75、1 將原有注意力輸出插值到供體注意力輸出。α 是 attention output 插值，沒有逐步改變實際音訊。正常問句先、規則先、規則最後重複各跑 5×5。先封存九個單軸的結果預測其他 16 格，再執行這些格。比較兩種映射的加法殘差及規則交換時的單路方向，量位置依賴和可加性。另記候選在窗末的表示位移 L2，按預測前已知的單臂位移與強度比描述覆蓋。加法比較基準為強路單獨，另報精確望值交互項和全詞表首選一致率。若強位移且均衡的覆蓋有限，據實縮小結論。

狀態為預先設計，執行結果見 README。

## 完成結果

16 個來源對在三種提示、兩種候選順序、兩種映射下各做 25 格。先封存 1,728 筆單路與零點，再分區塊完成 3,072 筆聯合。逐格預測與封存結果吻合。兩種未重複提示的 100% 雙路格及全詞表首選 128/128 精確重現 v244，見 [audit.json](voxtral/audit.json)。

| 提示 | 16 個聯合強度格整體加法／單路 RMSE | 25% ／ 25% | 100% ／ 100% |
| --- | ---: | ---: | ---: |
| 問句先 | 0.149／0.294 | 0.113／0.124 | 0.264／0.574 |
| 規則先 | 0.193／0.307 | 0.104／0.090 | 0.393／0.693 |
| 規則先且末尾重複規則 | 0.129／0.176 | 0.112／0.091 | 0.189／0.326 |

高強度時交互作用的絕對 RMS 上升，單臂漏掉另一條路的代價也上升更多。三種提示在 100%／100% 的 MSE 改善都得到來源對配對區間支持。規則先且提示由第一句對到 B 時，兩個候選的單路效應在全部強度平均方向依真規則校正後是 −0.317、−0.265 logits；末尾重複規則後為 −0.113、+0.003。把證據混合後對錯誤映射的可預測性，和規則修復的程度，是兩個可分開量的現象。

量到的強度為 attention output 插值與指定候選位置窗末的 L2 變化。沒有將 α 換算為音高、音量或語速。BF16 原始 logits 的離散精度和 v244 來源重用限制低強度比較。樣本不足以估計普遍的「強度與平衡度」決策邊界，報完整 16 格與來源層級重抽。見 [summary.json](voxtral/summary.json)。

```sh
PYTHONPATH=/mnt/local/i_Angus/lalm_reasoning/voxtral_3060fe3/.venv/lib/python3.10/site-packages CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v244_20261214_candidate_audio_conflict/measure.py --grid --output experiments/v245_20261214_candidate_evidence_strength/voxtral
python3 experiments/v244_20261214_candidate_audio_conflict/analyze.py experiments/v245_20261214_candidate_evidence_strength/voxtral
```

# v162 電子音原檔配對與人測門檻

父版 v153/v158/v159/v160。先測模型，若不穩定才建人類盲測網站。設計在查看結果前固定。18 組新合成音，兩段有相同音色、同組音級、相同長度，同組內改變音高事件的順序。三種發聲家族各 6 對。WAV 經同一峰值正規化，同組各段尺度另有微小的 RMS 差。另取 v158 三組已完成的跨類自然聲作題意對照。模型為凍結 Omni-3B。測試沿用 v158 原檔複本問句，每聲音對交換參考位置、兩段各當一次目標。另以同一問法做單段描述，一段一次，最多 24 token。描述僅質性線索。

模型門檻為新合成聲嚴格首 token 正確率至少 85%，且至少 75% 的固定 A/B 參考順序在交換目標後兩次都答對。達雙門檻就免做網站。自然聲控制若無法超過 75%，先查模型與問句。另報配對排序，平手半分，以獨立聲音對 bootstrap。實驗只比較是否能認回原檔，人耳可辨程度與描述難度由後續盲測估計。

以 `python3 prepare.py` 凍結資料。RLG00 確認 GPU 空閒後走 v153 runner。結果與實際命令於完成後追加。狀態待執行。

## 完成結果

RLG00 GPU0 初始 2 MiB、0% 使用，無運算程序，Omni-3B 完成 21 區塊、126 筆、130.4 秒。權重 revision、hash、seed、分析題本 hash 與軟體見 runtime。從 repo root 執行。

```sh
python3 experiments/v162_20261213_electronic_copy_human_gate/prepare.py
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v153_20261212_unfamiliar_sound_matching/score.py experiments/v162_20261213_electronic_copy_human_gate omni
python3 experiments/v162_20261213_electronic_copy_human_gate/analyze.py
```

新電子聲嚴格首選 36/72（50%），72 次均選 A。固定參考順序換兩個目標，0/36 次兩邊都答對。配對排序 63.9% [51.4,76.4]，分數仍有弱方向訊號。自然聲題意對照 11/12（91.7%）、雙目標 5/6。兩段各自的自由描述有 4/18 對完全相同。此版只收集一種描述，不足以正式判定聲音難以描述。已達到開人測頁的判準，見 v163。新合成 PCM 由程式確定性生成，v163 的 HTML 也攜帶逐值原始 WAV。兩種用途都核對同一 SHA。

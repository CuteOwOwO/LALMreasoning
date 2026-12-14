# v221 換成 1/2 作答，入選的頭還能傳遞音高嗎？

2026-12-14 台北。沿用 v220 真人短句音高與 32 位說話者，答案代號由 A/B 改為 1/2，其他等式使用相同意思的提示。題目、錄音世界、播放排序及兩種代號映射不變。先固定 v216 選出的四頭與 v217 匹配組。測全頭、26–27 全頭、只開入選頭、只開同層等量匹配頭與兩種互補移除。先要求兩邊乾淨的合成方向各超過 22/32 個來源，報新代號下的遷移。若未過基線則作診斷，保留逐筆結果。所有新代號均需由最後輸入位置的單一 next-token 讀出。

RLG00 執行 `CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v221_20261214_numeric_answer_tokens/measure.py`。

## 完成結果

32 位真人短句說話者，1/2 原生首選的四排列方向兩邊分別 24/32、23/32，通過門檻。38 個乾淨雙對排列中，正常改答 33，恢復第 26–27 層全頭 31，只恢復同四頭 23，同層低分四頭 0，移除同四頭後剩 8。兩組頭恢復的配對分差差異 .15871，95% CI [.09029,.23015]。完整關閉仍精確還原原始分數。這 32 人亦用於 v220 的 A/B 版本，兩種代號的乾淨答對子集不同。

實際於 RLG00 GPU 1 運行，分析 `OPENBLAS_NUM_THREADS=1 python3 experiments/v221_20261214_numeric_answer_tokens/analyze.py`，原始 logits、實際代號 token IDs 及每組干預記於 [sentence](sentence/)。

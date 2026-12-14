# v221 換成 1/2 作答，入選的頭還能傳遞音高嗎？

2026-12-14 台北。沿用 v220 真人短句音高與 32 位說話者，答案代號由 A/B 改為 1/2，其他等式使用相同意思的提示。題目、錄音世界、播放排序及兩種代號映射不變。先固定 v216 選出的四頭與 v217 匹配組。測全頭、26–27 全頭、只開入選頭、只開同層等量匹配頭與兩種互補移除。先要求兩邊乾淨的合成方向各超過 22/32 個來源，報新代號下的遷移。若未過基線則作診斷，保留逐筆結果。所有新代號均需由最後輸入位置的單一 next-token 讀出。

RLG00 執行 `CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v221_20261214_numeric_answer_tokens/measure.py`。

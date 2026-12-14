# v223 將選項映射和問句交換順序

2026-12-14 台北。重做 v219 的音高／語速交叉證據聯合介入，交換提示中的選項映射和問句，兩段仍置於音訊之後。比較 v219 原順序與本版，同題同音訊同答案映射，逐路徑量主效應，再各自在聯合運算前封存加法預測。原本 Q 可經因果注意力影響後方 M；交換順序重新安排這個文字順序。兩者仍可能透過後續位置間接交互。主要比較 P／R 交叉兩格的分差預測誤差，並報乾淨 X 基準與端點驗收。聲學證據與模型權重沿用 v219。

RLG00 執行 CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v223_20261214_mapping_before_question/measure.py。

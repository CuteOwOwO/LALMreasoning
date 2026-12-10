# v067 Omni 的等資訊入口能否提前選點？

父版 v063/v065/v066。[事前設計](protocol.md)。原始推論、雜湊與分析已完成。

## 2026-12-10 完成

同一凍結 Omni、160 段真聲、7 種入口、每個 34 問，共 38,080 條件。方向、資料雜湊與程式分別沿用 [v065](../v065_20261210_omni_isometric_audio/README.md) 與 [v066](../v066_20261210_omni_direct_word_rules/README.md)。64 段留出中 62 段各有至少兩個非恆等入口與原版嚴配；兩種原生辨識問法的信心條件和幾何誤差見 [報表](summary.json)。跟 v066 同批真聲原版的候選 logits 最大差為零。

直接終點詞的原生單步題只通過一個留出程式，選點 82.03%、原版 79.69%，屬描述。正反指派兩次查詢合併後有兩個合格的留出單步程式，入口選點 87.89%、固定 A−0.35 為 84.77%、原版 85.55%，相對固定 +3.13 點，98.75% 區間 [0.00, 7.23] 點。59 段的嚴配交集上，選點 87.71%、原版 86.02%、固定臂 84.32%。預定 5 點與區間門檻未過，兩步字詞鏈控制也未過。驗證折 32 段／26 來源，通過的開發程式原版原生 89.84%、兩查詢 77.60%；未拿這一折調參。[各臂驗證折](validation.json)

三個分片分別在 RLG00 卡 0、RLG99 卡 3、RLG00 卡 1。模型、環境、資料與 seed 641210 詳見 v064；每個分片的 runtime.json 記當次環境。從本版本目錄執行，PY 指該主機 v064 的解譯器。

```sh
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -u run.py 0
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -u run.py 1
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -u run.py 2
OPENBLAS_NUM_THREADS=1 "$PY" analyze.py
OPENBLAS_NUM_THREADS=1 "$PY" ../v069_20261210_omni_isometric_binding/validation.py 67
```

v069 使用已通過陽性控制的物主題測同一批可逆入口，補足單次條件式推理測量。

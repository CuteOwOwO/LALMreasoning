# v009 — 模態均值方向的受控介入（不訓練adapter）

日期2026-12-09 Asia/Taipei。父版本v006/v007，接在v008長度控制之後。狀態：已完成432validation與1080test條件，見[REPORT.md](REPORT.md)。

## 問題

v006顯示模態可分與概念可讀並存；training均值置中改善部分跨模態probe transfer。v007的辨識成功子集仍有知識題文字／audio差距。這版只檢查一個可反駁的狹義假說：**朝文字模態的整體均值移動，是否在不傷害辨識下改善原生作答？** 不宣稱均值方向是全部modality gap，也不將分類器被騙當成成功。

## 介入與來源

固定v006的content_mean第8層（它是依概念分類validation選定，未用本版知識答案挑層）。方向δ_m=μ_text−μ_m；μ僅由v006 training、每概念平衡資料估計。原模型權重不變，沒有訓練新權重，沒有讀取當前問題或答案以計算δ。

這個方向不是已知的「純模態」變數，也可能含文字模板、位置或其他共同內容分量；即使有效也不能把全部作用都命名為modality routing。

在第8個decoder block輸出、audio content token位置加αδ；不改文字、audio邊界標記、問題token或生成token。問題先前8層仍看到原音訊，後續層看到更新的audio狀態；不能稱完全替換整個感知過程。使用原v006長度，不混入v008padding，避免同時改兩件事。

## 事前選擇規則

validation只跑九選一辨識：baseline及α=0.25/0.5/1。每個audio來源各54筆。每來源選**最大**且辨識正確率不低於baseline−2pp的非零α；不以知識題正確率選強度。若無非零α符合，標記該方向不滿足資訊保留代理條件，不以更大test搜索補救。

test各來源54筆，條件baseline、所選均值shift、三個不同seed的等向量norm隨機方向（同α）；每條件都問九選一辨識與原知識題，完整生成並保留格式／截斷失敗。方向是對每個audio token的同一偏移，隨機控制也同樣操作。

隨機方向沒有用validation獨立挑強度，僅控制擾動大小；若其辨識被傷害，不能拿它比均值方向差就宣稱均值方向特別改善「推理」。需把辨識的改善／傷害一起報，必要時另做相同搜尋預算的後續控制。

baseline以零shift hook執行並對照v007同題同條件：報逐字與correct一致性；若correct差異超過2%，先停下稽核，不當成介入主效果。所有知識結果包括傷害與救回均報，原本辨識成功的子集用**pre-intervention baseline**固定，不事後挑只保留介入成功辨識的例子。

## 解釋與否定結果

- 若平均方向保留辨識、改善知識題且優於等norm隨機方向，支持這個全域分量可因果影響本任務；仍不唯一解釋自然落差。
- 若probe transfer改善而原生推理不改善，則這種幾何／讀取對齊不足以改善凍結模型作答。
- 若辨識先崩潰，則本介入不足以在「資訊保留」前提下測假說，不能據此否定有好表示。
- α只在validation選；test僅九概念54筆／來源，聲音來源獨立性未證實，結果需要外部資料與其他模型重驗。

## 執行紀錄

尚未執行。方向、seed、模型revision、prompt與原始輸出將保存；使用RLG99 GPU2，執行前確認空間，RLG00仍不新增工作。版本完成後補精確命令與結果。

## 2026-12-09 完成記錄

baseline與v007的108個test輸入逐字生成一致。均值位移未提高真實聲音知識題，TTS辨識與知識題均受損，未建立修復機制。

執行紀錄在本資料夾的`run.log`／`metadata.json`（v008使用`extraction.log`／`extraction_metadata.json`），詳細分析與限制見REPORT.md。

使用以下命令，由controller依序呼叫，沒有重疊載入模型：
```sh
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /home/i_Angus/angus_MAI/.venv-research/bin/python -u experiments/v009_20261209_modality_shift_intervention/run.py
```
分析命令：`/home/i_Angus/angus_MAI/.venv-research/bin/python experiments/v009_20261209_modality_shift_intervention/analyze.py`；CPU thread限制同上。

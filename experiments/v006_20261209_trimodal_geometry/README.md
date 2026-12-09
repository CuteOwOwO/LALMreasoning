# v006 — 真實聲音／文字／TTS：模態可分性與概念可讀出性

日期：2026-12-09 Asia/Taipei。父版本：v005，按使用者新澄清調整。狀態：**972筆表示萃取、2104組probe與612組training-mean控制已完成**。結論與圖見 [REPORT.md](REPORT.md)。

## 問題與預先判讀

使用者優先想看同概念的 1. 真實 data 2. 文字 3. TTS，分類器可否區分。這版不把順序任務當主線；舊的關係／組合推理方案保留作後續獨立版本。沒有訓練改善模型的 adapter。

兩個主要問題：(A) 相同概念與平衡類別下，凍結模型的表示能否辨識來源模態？(B) 這些表示是否同時保留動物概念，並能跨模態讀出？兩者可以同時為真。分類器可分只表示某族讀取器可辨識來源，不能推論語意完全不同或推理機制失效。分類失敗也不證明等價。

## 設計

Qwen2-Audio-7B-Instruct 固定 revision `0a095220c30b7b31434169c3086508ef3ea5bf0a`、bf16、主模型凍結。本機 SAKURA Animal 九概念，每概念36個不同音訊 hash，合計324段真實錄音。每段配一個對應概念描述與該描述的 flite TTS，共972個輸入。文字／TTS描述共同概念，不主張完整聲學資訊等價。現有音檔已用於研究開發，這不是全新外部測試。

每概念24 train、6 validation、6 test。文字模板36種，split間不重複；train TTS voices=slt/rms，validation=awb，test=kal16，分離聲音。音檔以hash去重，無原始source mapping，不能確保原始錄音來源完全獨立。每個配對group始終同split。

問題前的相同中性 suffix `Input complete.` 作 anchor；輸入在這裡截斷，沒有題目、選項、答案或 assistant generation prompt。抽 decoder merge後的 layer0、每個block輸出、final norm，各保存anchor與內容token平均向量。這裡沒有用不同模態各自的 audio_eos／特殊token當作共同anchor。內容平均是單概念讀取的補充，不代表token層級對齊。

## 分析計畫

1. 每層、兩種view分別做三模態分類，所有概念平衡；train/val選正則化，test一次評估。另以leave-concept-out分類來源，檢查是否只記概念。
2. 概念分類：各模態內train→test，以及跨模態train→test transfer；概念標籤在train有出現，測新音檔／模板／聲音，不稱未見概念分類。
3. 模態機率僅以norm、輸入token長度／音訊長度為特徵的baseline；原始向量、逐樣本L2正規化，必要時訓練均值置中控制。任何置中／投影只在training估計，絕不用test均值校準。
4. 類別平均幾何：同概念跨模態與不同概念距離、CKA或鄰域指標須以正確配對與置換null對照；只報相似度不足以建立語意等價。PCA圖只作視覺化，不當主要證據。
5. 記錄分類器混淆矩陣、balanced accuracy、逐例預測；用概念群集bootstrap表達來源可分性的分布限制，九概念不足以泛化全部聲音。探針容量／label permutation控制防止只反映高維記憶。

## 文獻與適用範圍

- [Mind the Gap](https://arxiv.org/html/2203.02053)，NeurIPS 2022：共享語意訓練仍可能有分離的模態幾何；主要是contrastive模型，不可直接將其起因套到LALM。
- [Geometric Alignment without Functional Equivalence](https://arxiv.org/html/2603.01502v2)：語音／文字幾何與答案形成不同測量；我們加真實非語音聲音，不能冒稱已重現其全部結論。
- [Platonic Representation Hypothesis](https://proceedings.mlr.press/v235/huh24a.html)：共同鄰域／距離結構的視角，屬假說而非已證明模態融合。
- [Revisiting the Platonic Representation Hypothesis](https://proceedings.mlr.press/v306/groger26a.html)：指出相似度受尺度影響，提醒加入置換校準。這版不假設單一CKA能代表全部語意。

## 算力查核

執行前只讀RLG00：兩卡約17GB、80%以上利用率；程序以i_Angus帳號運行，其中看到`clsd_grpo_bridge/probe.py`。不新增RLG00工作。改用RLG99 GPU2（已有另一位使用者的約2.8GB程序），設定主程序顯存上限，執行前再查空間，不中止他人程序。

## 命令／狀態

資料與大型陣列放 `/mnt/local/i_Angus/lalm_reasoning/v006`；專案保存manifest、程式、設定、log與報告。精確執行命令、程式hash與實際結果在執行後補。

實際命令：

```bash
cd /home/i_Angus/angus_LALM
/usr/bin/python3 experiments/v006_20261209_trimodal_geometry/run.py prepare
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
 /home/i_Angus/angus_MAI/.venv-research/bin/python -u \
 experiments/v006_20261209_trimodal_geometry/run.py extract --limit 3
nohup bash experiments/v006_20261209_trimodal_geometry/pipeline.sh \
 > experiments/v006_20261209_trimodal_geometry/pipeline.log 2>&1 < /dev/null &
```

初次nohup啟動器PID3219944隨後消失，未留下錯誤或產生新features；不能將該啟動視為仍在背景執行。已改以工具持續session28207執行`bash experiments/v006_20261209_trimodal_geometry/pipeline.sh`並追蹤。子程序先完成972筆萃取（相同設定跳過已完成三筆），釋放GPU後再CPU分析，CPU threads限制4。第一個三筆測試的輸出在`smoke.log`，陣列形狀34層×2views×4096；沒有新增／修改原生權重。程序使用顯存上限18.5GiB，正式啟動前GPU2已無其他計算程序。

主萃取約112秒、主CPU分析約202秒；精確metadata及script SHA已保存。另執行：

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
 /home/i_Angus/angus_MAI/.venv-research/bin/python -u \
 experiments/v006_20261209_trimodal_geometry/centered_transfer.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
 /home/i_Angus/angus_MAI/.venv-research/bin/python \
 experiments/v006_20261209_trimodal_geometry/report.py
```

按validation概念分類選位置，anchor第31層、content_mean第8層的test三模態分類均100%、九概念分類均99.38%。這表示兩種資訊能同時被probe讀取；不等於已解釋推理。標籤置換、單位向量、nuisance、跨概念modality與跨模態concept transfer均保留完整數據。資料稽核324段全域不同hash，仍不等於324個獨立原始錄音來源。

## 2026-12-09 用詞補充

本專案modality標籤實際是三種來源條件sound/text/tts。嚴格感測模態是文字與音訊；sound和tts共享audio encoder，並非三個獨立感測模態。因此來源分類成功也包含自然動物聲與語音的聲學差異，不可把它稱成已找到抽象模態神經變數。最終解讀見MD/overnight_findings_20261209.md。

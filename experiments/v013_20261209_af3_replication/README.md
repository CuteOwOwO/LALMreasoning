# v013 — 另一個本機checkpoint：Audio Flamingo 3 複核

日期2026-12-09 Asia/Taipei。父版本v006/v012。狀態：972輸入表示、162個test辨識與1872組probe分析完成，見[REPORT.md](REPORT.md)。文字smoke未過門檻，未執行知識比較。

## 為什麼追加這一輪

目前結果只來自Qwen2-Audio，且其文字關係控制有大量拒答。使用者授權過夜持續推進及尋找本機模型；因此限定追加**一個**可用checkpoint，檢查三模態現象是否高度依賴舊模型。不是下載更大模型打SOTA，不重新訓練模型，也不無限制擴大搜索。

本機`nvidia/audio-flamingo-3-hf`，舊manifest記錄revision `7d4bae64ee29878af6504ae6f6bb3e40492838ad`。使用root基礎checkpoint，不載入think/下的額外adapter。modern-omni環境transformers5.12.1、torch2.7.1+cu126，與前面環境不同，兩者也都屬Qwen語言骨幹系譜，不能當成嚴格架構消融或跨所有模型證據。

## 設計與門檻

沿用v006完全相同的972輸入與split，萃取問題前的共同`Input complete.`位置及內容平均，做相同模態／概念probe。保留AF3原生共同system prompt（不沿用Qwen2-Audio刪system方式），每種模態仍完全相同；記錄差異，不聲稱兩模型prompt bitwise一致。檢查audio features有合併進decoder，不可誤跑text-only。

先在training的前三個配對跑三模態九選一辨識，若文字條件不能可靠辨識，不將此checkpoint的文字／audio知識差距當作乾淨推理比較；仍可完成幾何測量並明確報限制。

如果文字管線通過，跑v012固定test54配對的中性題幹、四循環排列648條件，及216個question-only先驗控制；另跑test162個九選一辨識。共1026個行為條件，完整生成／相同parser，沒有用這個模型test重選資料或題幹。

checkpoint loading info須沒有未解釋的缺失／意外權重；資料和原始輸出保持獨立。若相容性失敗則留下失敗與停止原因，不假造跨模型結果。原始Qwen2-Audio結果已完成，不被覆寫。

## 算力

只用RLG99 GPU2，啟動前核對空間，allocator上限18.5GiB。RLG00不新增工作，不停止他人程序。完成這一輪後整理本次campaign報告，不再新增模型搜索。

## 資產

大型activation放`/mnt/local/i_Angus/lalm_reasoning/v013/features`；來源manifest、checkpoint配置／載入資訊、程式hash及精確命令由執行紀錄保存。

## 執行前補充

smoke改為每個概念第一個training配對，共27輸入，避免原本前三配對全為cat而無法覆蓋類別。文字9/9才開啟知識比較；此門檻寫於尚未執行模型的run.py。所有test辨識仍會保存。

精確命令：
```sh
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /mnt/local/i_Angus/audio_model_setup/venvs/modern-omni/bin/python -u experiments/v013_20261209_af3_replication/run.py > experiments/v013_20261209_af3_replication/run.log 2>&1
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /home/i_Angus/angus_MAI/.venv-research/bin/python -u experiments/v013_20261209_af3_replication/analyze.py > experiments/v013_20261209_af3_replication/analyze.log 2>&1
```

啟動記錄：初始shell整理命令使用未安裝的`python`別名而失敗，已用明確interpreter補完文件與analysis程式；GPU執行命令使用正確完整路徑，不受影響。

首次完整模型載入成功，但transformers5的loading_info含set，寫JSON時停止，尚未做任何推論。保留run_attempt0.py/log與metadata_attempt0.json；修正JSON集合序列化後重啟，未放寬missing/unexpected keys檢查。

第二次啟動在第一個audio smoke停止，尚無生成結果：共用`padding=True`覆蓋AF3原生audio padding=max_length，造成音訊位置embedding長度585對1500不符。保留attempt1程式／log／metadata，刪除這個共用override，改用processor原生text padding=True、audio padding=max_length預設；不改prompt／資料／判準。

第三次啟動仍在首個audio smoke停止：transformers AF3保留embed_positions為FP32，使audio hidden state提升FP32，而LayerNorm權重BF16，無autocast時dtype衝突。獨立微型LayerNorm檢查證實CUDA BF16 autocast可處理，推論／萃取forward均加標準autocast；保留attempt2，不改權重或題目。

## 2026-12-09 完成記錄

最終執行164.6秒、峰值配置約15.59GiB；BF16模型加CUDA BF16 autocast，AF3原生FP32位置embedding保持。972features均有限、648audio合併檢查皆非零。CPU分析161.6秒，1872組指標。validation選anchor28：概念88.89%、模態88.27%；content_mean14：概念97.53%、模態100%。

training smoke文字嚴格5/9（部分格式、部分內容錯誤），所以依門檻未執行中性知識與question-only；保存test辨識162條件，不把缺失的問答結果當0分。第二checkpoint支持可分性與可讀性並存，但未提供知識差距跨模型驗證。

完成後命令：`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 /home/i_Angus/angus_MAI/.venv-research/bin/python -u experiments/v013_20261209_af3_replication/postprocess.py`，等待features後順序跑analyze.py和report.py。postprocess_status.json已完成。runtime.json／checkpoint_manifest.json記環境與既有權重來源。三次首次執行相容性失敗的程式、log、metadata均保留，最終raw輸出未被覆寫。

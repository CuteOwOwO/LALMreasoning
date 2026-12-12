# v096 直接指令聽辨

## 事前設計

要求直接答指定姓名。逐字相同的文字與兩聲線 TTS，兩個姓名都當正解。各聲線嚴格首選至少 90% 才能視為基本聽令通過。

父版 v085、v093、v095。候選人分數由原生 BF16 Qwen2.5-Omni-3B 下一 token 決定。相同權重 revision f75b40e3da2003cdd6e1829b1f420ca70797c34e。事件取 ESC-50 e3e2a63ffff66b9a9735524551e3818e96af03ee 與 v081 的逐字 TTS。新目標依 v081 既定辨識配對選出，排除 v084、v085、v089 的來源。重用子集固定取 v085 每類前兩個，分開報告。規則範例為 v085 固定來源。不同規則形式的短語／錄音代表同類；文字目標直接提供類別。問句聲音由 FFmpeg/libflite 與文字同稿合成。TTS 是語言內容的聲學載體。固定 seed 961212。66 次預定作答，共 11 個事件組。

主要比較文字問相對兩種 TTS 問下的待測形式差異，九格各自報原始分數與完整詞表首選。由來源／類別對配對，判讀效應以區間和覆蓋率為準。診斷或壓力測試的判讀見本版第一段。含語義的備註、音段長度、語音理解與問題位置均可影響作答。

凍結 jobs.json SHA-256 `5ba7a223d796b1e6856676d9b15ad40fba682274b93cc963360ce68671daa721`。準備於 v096 執行 `python3 -u prepare_campaign.py`。RLG00 兩卡由 v096 `python3 -u controller.py` 啟動，詳見 v096 自動執行說明。原始作答分段落地，各版都有 summary.json 與 runtime 檔。

狀態：題目凍結，等待推論。

## 自動執行

RLG00 兩卡啟動前各 2 MiB、0% 使用率，無運算程序。控制器用分離 session 啟動，逐卡啟動獨立 SSH worker，每 15 秒寫 status.json；資源或 SSH 中斷最多嘗試三次。完整 block 以凍結題目 hash 驗證續跑。可診斷的模型或輸入錯誤會保存 log 並標記 failed。兩 worker 都成功後自動執行 CPU 分析與完整性核對。實際啟動透過 Python subprocess.Popen，對應下列命令。

```sh
cd /home/i_Angus/angus_LALM/experiments/v096_20261212_spoken_instruction_controls
python3 -u controller.py
```

控制器透過 SSH 在共享路徑執行每卡 `CUDA_VISIBLE_DEVICES=<i> OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u measure_campaign.py <i> <attempt>`。在 RLG99 用 `python3 -u analyze_campaign.py` 自動核對、寫每版結果與跨版總表。

主要共同樣本是 62 個真聲與文字嚴配的目標，22 個來源相對 v084/v085/v089 新、涵蓋三對類別，40 個重用來源、涵蓋 11 對。主實驗九個格子全部用相同 62。附加控制的 22 個新目標為同一子集，外推需留意概念覆蓋。為使問句不透露正解，唯一例外是直接聽令檢查、辨識控制與刻意測試答案順序。規則表用語音逐列朗讀的版本，仍保留文字的任務簡介與路標，所以全聲音是指兩個事件來源及提問均為錄音。

### 事中修訂

啟動後另查實際助理回覆前綴的 tokenizer，發現 v115 的 Iris 與 Helen 各兩 token，無法用事前單 token 計分。原設計與失敗紀錄保留，v117 以 Joe、James 取代且逐一確認 token。v116 的恢復佇列 `python3 -u recover_after_primary.py` 會在 v096–v114 完整且原 worker 已結束後啟動 v116–v117，最後自動執行 `python3 finalize_campaign.py` 核對版本雜湊並產出 recovered_campaign_summary.json。原主控制器的 v115 會有明確失敗狀態，並由恢復佇列承接。合成器版本 FFmpeg 4.4.2-0ubuntu0.22.04.1，命令和聲線、同稿 hash 參見 prepare_campaign.py 及 speech_manifest.json。

## 自動執行結果

2026-12-12T03:32:59+08:00 完成 66 次作答。完整逐條件數字見 summary.json，原始資料及設定已用 v116 finalize_campaign.py 驗證。

| 條件 | 作答數 | 候選正確率 | 全詞表首選正確率 |
|---|---:|---:|---:|
| new/none/none/awb/0/0 | 6 | 100.00% | 100.00% |
| new/none/none/slt/0/0 | 6 | 100.00% | 100.00% |
| new/none/none/text/0/0 | 6 | 100.00% | 100.00% |
| reused/none/none/awb/0/0 | 16 | 100.00% | 100.00% |
| reused/none/none/slt/0/0 | 16 | 100.00% | 100.00% |
| reused/none/none/text/0/0 | 16 | 100.00% | 100.00% |

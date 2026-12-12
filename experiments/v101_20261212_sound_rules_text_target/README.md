# v101 規則 sound，待測 text，問句打字或用兩種聲線朗讀

## 事前設計

相同錄音、類別描述及詞句，交叉問句通道、正解首末列與人名映射，問題不念答案。與其餘八格配對，原生完整詞表與兩候選皆保存。

父版 v085、v093、v095。候選人分數由原生 BF16 Qwen2.5-Omni-3B 下一 token 決定。相同權重 revision f75b40e3da2003cdd6e1829b1f420ca70797c34e。事件取 ESC-50 e3e2a63ffff66b9a9735524551e3818e96af03ee 與 v081 的逐字 TTS。新目標依 v081 既定辨識配對選出，排除 v084、v085、v089 的來源。重用子集固定取 v085 每類前兩個，分開報告。規則範例為 v085 固定來源。不同規則形式的短語／錄音代表同類；文字目標直接提供類別。問句聲音由 FFmpeg/libflite 與文字同稿合成。TTS 是語言內容的聲學載體。固定 seed 961212。744 次預定作答，共 31 個事件組。

主要比較文字問相對兩種 TTS 問下的待測形式差異，九格各自報原始分數與完整詞表首選。由來源／類別對配對，判讀效應以區間和覆蓋率為準。診斷或壓力測試的判讀見本版第一段。含語義的備註、音段長度、語音理解與問題位置均可影響作答。

凍結 jobs.json SHA-256 `db507983cc8150c6ace7037443b4ea70fbb48487d93d12eab6c0c7cf86ef7308`。準備於 v096 執行 `python3 -u prepare_campaign.py`。RLG00 兩卡由 v096 `python3 -u controller.py` 啟動，詳見 v096 自動執行說明。原始作答分段落地，各版都有 summary.json 與 runtime 檔。

狀態：題目凍結，等待推論。

## 自動執行結果

2026-12-12T03:32:59+08:00 完成 744 次作答。完整逐條件數字見 summary.json，原始資料及設定已用 v116 finalize_campaign.py 驗證。

| 條件 | 作答數 | 候選正確率 | 全詞表首選正確率 |
|---|---:|---:|---:|
| new/sound/text/awb/0/0 | 44 | 100.00% | 100.00% |
| new/sound/text/awb/1/0 | 44 | 100.00% | 100.00% |
| new/sound/text/slt/0/0 | 44 | 100.00% | 100.00% |
| new/sound/text/slt/1/0 | 44 | 100.00% | 100.00% |
| new/sound/text/text/0/0 | 44 | 100.00% | 100.00% |
| new/sound/text/text/1/0 | 44 | 100.00% | 100.00% |
| reused/sound/text/awb/0/0 | 80 | 100.00% | 100.00% |
| reused/sound/text/awb/1/0 | 80 | 96.88% | 96.25% |
| reused/sound/text/slt/0/0 | 80 | 100.00% | 100.00% |
| reused/sound/text/slt/1/0 | 80 | 100.00% | 100.00% |
| reused/sound/text/text/0/0 | 80 | 100.00% | 100.00% |
| reused/sound/text/text/1/0 | 80 | 99.38% | 98.75% |

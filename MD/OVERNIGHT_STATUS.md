# Overnight campaign：2026-12-09 完成狀態

本檔取代執行中的舊handoff。最新解讀請讀[總報告](overnight_findings_20261209.md)及[版本索引](../experiments/INDEX.md)。v006–v013的預定／門檻允許的模型與分析工作均已完成，沒有排隊中的GPU實驗。

- v006：972三來源輸入的問題前表示；2104組probe、612組training均值控制，已完成。
- v007：972輸入的完整生成辨識、知識問答、自辨識後文字重編碼，已完成。
- v008：同配對audio/TTS尾端padding至17秒，972 features與2104組probe，已完成。
- v009：432validation辨識與1080test介入／等norm隨機控制，已完成；沒有修復知識差距。
- v010：972選項循環排列／padding條件，已完成；702條件實際新生成。
- v011：729文字關係控制，已完成；未過audio擴展門檻，停止支線擴大。
- v012：648中性題＋216question-only，已完成；固定原辨識成功50配對補充分析已保存。
- v013：第二checkpoint AF3的972 features、1872組probe、162test辨識，已完成。文字smoke5/9，依gate未執行知識差距比較。三次相容性失敗及最終成功執行均留檔。

完整性稽核已通過：來源/TTS hash、2916 feature entries的SHA與finite檢查、行為條件數與parser重算、凍結程式SHA、選項gold內容映射。見[campaign_audit_20261209.json](campaign_audit_20261209.json)。

實際GPU只用RLG99物理GPU2，單模型依序執行、allocator上限18.5GiB。RLG00唯讀檢查時兩卡已有i_Angus帳號工作，沒有新增工作或停止其他程序。最終檢查GPU2已釋放。

主要interpreter `/home/i_Angus/angus_MAI/.venv-research/bin/python`；AF3 `/mnt/local/i_Angus/audio_model_setup/venvs/modern-omni/bin/python`。各版metadata記版本／程式SHA，AF3另有checkpoint_manifest與runtime。無下載模型或主模型訓練。

大型activation與衍生音檔在`/mnt/local/i_Angus/lalm_reasoning/v006`、`v008`、`v013`。它們是本機資產，不是可攜備份；不要清理。NFS工作區有manifest／指標／原始完整生成／probe exports／圖／報告。

下一個未用版本v014。本輪完成不表示核心因果機制已被證明；後續真正需驗的是特定任務中間變數與內容保留介入，而非把分類成功或adapter分數當解釋。

## 2026-12-09 使用者後續授權：v014已完成

使用者確認「自己辨識再交回去作答」後授權試做。v014在相同中性題四排列做2160條件，audio_self相對direct與generic有較清楚的增益，TTS較穩，尚非embedding機制證明。分析／原始prompt／名稱來源稽核已通過，詳見[最新判讀](../experiments/v014_20261209_self_identify_recode_controls/INTERPRETATION.md)。本輪GPU模型已結束，下一個未用版本改為v015；上文v014是前campaign的歷史下一版本記錄。

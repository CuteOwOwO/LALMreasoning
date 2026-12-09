# v011 補充稽核（2026-12-09）

已以相同processor重新render並decode一個composition輸入，完整四動物狀態與問題確實出現在tokenized input；見prompt_audit.json。檢查了原始回答，多數reasoned／composition輸出聲稱缺少資訊或要求提供名稱，而非按要求解題。這些在主評分中計為格式失敗／錯誤，不能將0分解釋成純邏輯演算能力為0。未排除任務用語與模型指令／上下文讀取習慣不匹配。

因此audio擴展門檻未過，這條支線暫停於本版；不是對使用者核心假說的反證。

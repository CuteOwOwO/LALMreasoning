# v013 結果：Audio Flamingo3 checkpoint複核

使用同一972輸入、同split；保留AF3原生共同system prompt。沒有訓練／下載模型，沒有載入think adapter。兩模型語言骨幹都屬Qwen系譜，runtime和native system格式不同，這不是嚴格架構消融。

## 問題前的表示

每個audio輸入都驗證合併後embedding不同於靜態sound token，648項差異皆非零。checkpoint載入missing/unexpected/mismatched keys皆空。

| view | validation選層 | 9概念test | 3模態test | 單位向量3模態 | 長度/norm baseline |
|---|---:|---:|---:|---:|---:|
| anchor | 28 | 88.89% | 88.27% | 86.42% | 70.37% |
| content_mean | 14 | 97.53% | 100.00% | 100.00% | 93.21% |

## 原生辨識與中性問答

Training每概念一配對的smoke：{"sound": {"n": 9, "correct": 5}, "text": {"n": 9, "correct": 5}, "tts": {"n": 9, "correct": 6}}。文字九題全對才開啟預定知識比較；沒有使用test選模型／題目。

| 模態 | test九選一辨識／54 | 中性知識（過gate才跑） | 知識格式失敗 |
|---|---:|---:|---:|
| sound | 29/54 | 未執行 | — |
| text | 30/54 | 未執行 | — |
| tts | 30/54 | 未執行 | — |

文字smoke未過門檻，因此按事前規則未做知識比較，不以此模型否定模態現象。部分文字答案只有未閉合的(e或(f，也有明確把rooster回答成crow；不能把全部錯誤都稱為內容辨識失敗，更不能據此測純推理差距。原始回應與token見smoke.json。

Question-only：依gate未執行。缺少動物資訊時的參考命中不是任務能力；同批題目在前模型已有先驗／標註限制。

## 範圍與限制

這一版只檢查第二個checkpoint是否重現觀察，不能藉分類成功宣稱表示等價或因果推理機制成立。類別只有九種、自然聲音只保證wave hash不同，原始錄音來源可能重疊；test模板與TTS voice雖保留，仍是同一資料家族。SAKURA知識題不等同純多步推理，未逐題重建知識標註。

共同anchor第0層是固定token預期機率基線；全層曲線、cross-modal transfer、unseen-concept與permuted-label controls均在analysis/。probe alpha只用validation，選層同分取較早；不報最佳test層。

![逐層probe](analysis/probe_curves.png)

大型activation在本機`/mnt/local/i_Angus/lalm_reasoning/v013/features`，非可攜備份。features_index保存SHA。原始完整生成與token在records/，所有metadata與首次相容性失敗亦保留。

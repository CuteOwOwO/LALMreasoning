# v014 結果：先辨識，再把辨識資訊交回模型

同54test配對、sound/TTS兩來源、四種選項排列。第二階段中性題幹與選項固定；自辨識名稱來自v007九選一預測，不用gold修正。新輸入的名稱句統一，不把舊v007分數當本版結果。v012原文字128/216使用不同描述模板，不能把本版追平或超過這個數字解釋成純表示效應。

18個辨識＋18個直接問答的重跑正確性不一致數：0；回應字串不一致數：0。direct432條件精確引用v012。

## 全部配對

| 音訊來源 | 第二階段 | 正確／216 | 正確率 | 格式失敗 | 截斷 |
|---|---|---:|---:|---:|---:|
| sound | direct | 112/216 | 51.9% | 0 | 0 |
| sound | self_text | 133/216 | 61.6% | 0 | 0 |
| sound | audio_self | 131/216 | 60.6% | 0 | 0 |
| sound | audio_generic | 110/216 | 50.9% | 0 | 0 |
| sound | audio_rotated | 86/216 | 39.8% | 0 | 0 |
| tts | direct | 103/216 | 47.7% | 0 | 0 |
| tts | self_text | 132/216 | 61.1% | 0 | 0 |
| tts | audio_self | 136/216 | 63.0% | 0 | 0 |
| tts | audio_generic | 104/216 | 48.1% | 2 | 0 |
| tts | audio_rotated | 69/216 | 31.9% | 0 | 0 |

self_text：只有預測名稱文字，丟掉audio；audio_self：保留audio加相同預測名稱；audio_generic：保留audio加不含種類的文字；audio_rotated：名稱按固定循環替換，不保證每筆都是錯誤種類。

## 配對比較

區間為九概念群集bootstrap的探索性描述性95%區間，沒有多重比較校正。四排列不是獨立錄音；差異區間跨0表示這批資料不確定，不等於等價。

| 來源 | 前者−後者 | 差距pp | 群集區間pp | 救回／傷害（排列條件） |
|---|---|---:|---|---:|
| sound | self_text_minus_direct | 9.72 | [-0.46, 19.44] | 31/10 |
| sound | audio_self_minus_audio_generic | 9.72 | [3.70, 16.20] | 26/5 |
| sound | audio_self_minus_direct | 8.80 | [1.39, 16.67] | 28/9 |
| sound | audio_self_minus_self_text | -0.93 | [-6.02, 3.70] | 10/12 |
| sound | audio_rotated_minus_audio_self | -20.83 | [-31.49, -10.19] | 9/54 |
| sound | audio_generic_minus_direct | -0.93 | [-3.24, 1.39] | 4/6 |
| tts | self_text_minus_direct | 13.43 | [2.78, 24.54] | 37/8 |
| tts | audio_self_minus_audio_generic | 14.81 | [5.56, 24.07] | 39/7 |
| tts | audio_self_minus_direct | 15.28 | [5.56, 25.46] | 39/6 |
| tts | audio_self_minus_self_text | 1.85 | [-0.93, 4.17] | 7/3 |
| tts | audio_rotated_minus_audio_self | -31.02 | [-43.06, -17.59] | 9/76 |
| tts | audio_generic_minus_direct | 0.46 | [-3.70, 4.63] | 8/7 |

## 固定三種原輸入皆辨識正確的50配對

| 來源 | direct／200 | self_text／200 | audio_self／200 | generic／200 | rotated／200 |
|---|---:|---:|---:|---:|---:|
| sound | 101 | 121 | 116 | 98 | 75 |
| tts | 92 | 121 | 124 | 89 | 56 |

這個子集只按原辨識選擇、未按知識答案挑選，但仍有條件化偏差，不是資訊等價證明。每來源辨識成功子集及全部錯誤辨識保留在summary；rotated偶然等於真實類別的例子亦保留。

## 成本與方法解讀

第一階段辨識重用既有輸出，沒有假稱為本次新生成。第二階段是全新context，不帶第一輪歷史／KV；音訊保留與否由條件決定。除direct外各條件的邏輯成本都計第一階段（generic計入但丟棄其內容），input/output tokens分別在summary記錄，不能將不同長度稱為相同FLOPs。精確等價文字cache有provenance，不算獨立樣本。在三來源都辨識正確的固定50配對，self_text兩來源的名稱與問題相同，輸入因而完全相同；兩來源分數一致是預期結果，不能當兩次獨立重現。

若self_text提升，只說明這個兩階段系統有效，不能唯一歸因於embedding幾何。audio_self是否勝過generic幫助區分具體名稱內容與額外文字；rotated造成改變只表示名稱提示影響答案，不代表已定位原生推理的內部變數。若保留audio會降低已給名稱後表現，仍同時改變token長度／位置／attention／格式，不能稱單一聲學干擾機制。

沿用v012的已觀察test與原SAKURA知識標註；只有九概念、54配對、TTS單一test voice，原始錄音來源獨立性未知。題目先驗已知很強，不能稱為純推理benchmark；未做新資料／其他模型驗證。沒有訓練任何主模型或adapter。

## 原始紀錄

manifest保存每個實際條件及預測名稱來源；records與predictions保存完整生成；summary保存所有來源／子集／比較；paired_changes包含改善及退步。程式／source SHA、GPU snapshot、環境、實際新生成數及耗時見metadata，命令見README。

方法相關文獻與差異見[RELATED_WORK.md](RELATED_WORK.md)；它們支持這種中間概念介面的研究合理性，不代表本流程已具新穎性。

## 2026-12-09 結果判讀與完成稽核

見[INTERPRETATION.md](INTERPRETATION.md)，包含主比較、固定50配對不確定性及事後token長度描述性補充。[audit.json](audit.json)已通過原始輸出、prompt重建與預測名稱來源檢查。原始生成與上述主表均保留。

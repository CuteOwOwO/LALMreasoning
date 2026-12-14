# v248 四選一能分辨降信心與指定字母嗎？

2026-12-14 台北。v240 和 v247 的二選一結果可由原始 logits 重算。Omni-7B 規則置前時，將預設映射改成反向，作答為 0/64，但分差 64/64 朝規則要求的字母移動。四選一比較規則指定字母和另兩個非預設字母的相對分數，因此降低預設答案分數不會直接影響主指標。

## 設計與結果

[事前設計](PLAN.md) 固定前 8 位說話者作先導，後 19 位保留。LibriSpeech dev-clean/test-clean 的每組四句來自同一人，逐句無損解碼，素材源和雜湊見 [manifest](manifest.json)。每位各播放四句，兩種候選文字順序，24 種規則，音訊及純文字條件。各模型收集 3,072 筆作答。下表只看四個位置全數重新映射的九種規則。非預設首選以三個非預設字母排名，機會值 33.3%，平手等分。

| 模型與輸入 | 指定字母相對分差與 95% 區間 | 非預設首選 | 全詞表答對 | 全詞表選預設 |
| --- | ---: | ---: | ---: | ---: |
| Omni-3B 音訊 | +0.087 [0.073, 0.102] | 40.2% | 23/576 | 549/576 |
| Omni-7B 音訊 | +0.641 [0.555, 0.722] | 47.6% | 71/576 | 505/576 |
| Omni-3B 文字 | +0.032 [−0.004, 0.077] | 38.7% | 40/576 | 508/576 |
| Omni-7B 文字 | +0.491 [0.422, 0.567] | 50.3% | 125/576 | 445/576 |

兩個模型的音訊都通過先導門檻，帶到 v249。在音訊的普通 ABCD 映射，兩個模型皆 64/64。選出九種替換都維持預設的題組時，Omni-3B 有 477 筆、Omni-7B 有 441 筆。指定字母相對分差分別為 −0.066、+0.066，非預設首選為 36.1%、32.5%。這是依輸出選出的描述性子集。整體規則效應比「始終答錯仍可穩定讀出正解」更有支持。逐筆 [Omni-3B](omni-final/scores.jsonl)、[Omni-7B](omni7b-final/scores.jsonl) 及 [完整彙總](summary.json)。

## 重跑

素材在 RLG99 建立，GPU 推論在 RLG00。兩個原生入口因反覆產生長度 30,000 的音訊特徵而停在部分輸出，保留各 864、504 筆供比對。快取沿用有效影格，逐批原生輸入檢查及重疊作答確認四字母 logits 最大誤差 0，全詞表首選完全一致。兩個版本使用的 model revision、權重 hash、環境、資料與程式 hash 各在輸出資料夾的 runtime.json。第一次快取試跑 3B 時原程序尚未退出，被既有 GPU 檢查攔下，GPU 釋放後重跑成功。

```sh
cd experiments/v248_20261214_four_way_rule
python3 material.py /mnt/local/i_Angus/lalm_reasoning/pitch_worlds/dev-clean.fast.tar.gz /mnt/local/i_Angus/lalm_reasoning/pitch_worlds/test-clean.tar.gz
python3 binary.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON=/mnt/local/i_Angus/mai-latent-venv/bin/python
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u measure.py omni --output omni
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u measure.py omni7b --output omni7b
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u launch.py omni --lo 0 --hi 8 --batch 8 --full --output omni-final
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u launch.py omni7b --lo 0 --hi 8 --batch 8 --full --output omni7b-final
python3 verify.py
python3 analyze.py omni-final/scores.jsonl omni7b-final/scores.jsonl
```

首次重跑請使用新的輸出資料夾或乾淨工作樹。原生入口在本次執行中有手動停止，快取啟動命令可獨立完成完整測試。

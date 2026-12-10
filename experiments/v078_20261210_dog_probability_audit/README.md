# v078 「模型說狗」的機率是多少？

父版 v071/v074/v076/v077。此版只補算既有候選的機率；下一個機制實驗留待討論。事前固定 v074 已公開的真聲＋照片配方 2。用原 BF16 Thinker、相同種子／輸入／問題／16 點批次重播全部 64 個配方的單字物種題，核對首選 token 與已保存文字。報全詞表中精確字元 Dog 的首 token 機率、最高其他 token、與 v076 三個 FP32 四選一讀數並列。另對配方 2 固定 seed 781210、溫度 1、無 top-k/p，抽 512 個最多 12 token 的獨立回答；以 v071 原字典計算回答提及狗的比例與 Wilson 95% 區間。這是特定提示和取樣制度下的行為機率。字典有同義詞缺漏；greedy 輸出、單 token 機率與整段回答的語意命中各自分報。

## 2026-12-10 結果

配方 natural_off/dog_02，45.71% 真聲、54.29% 照片。原本的兩個 greedy 回答為「The image shows a dog.」與「Dog.」。第二問不列選項，使用全詞表。重播得到首 token 精確為 Dog 的機率 **59.63%**。以同一提示、同一入口與溫度 1 抽 512 次，依既定詞典歸為狗的回答 **436/512（85.16%，Wilson 95% 區間 81.82%–87.97%）**。當中有 Canine、Puppy 等其他形式；Pug 和 Poodle 等犬種不在事前字典內。抽樣誤差區間只對這個固定點、提示與評分規則成立。舊的描述題只保存文字；本版的數字針對單字物種題。

| v076 對同點的四選一接句 | 只在四個候選內正規化 | 全詞表精確下一 token「 dog」 |
|---|---:|---:|
| The answer is … | 84.15% | 21.94% |
| The animal is a … | 99.12% | 98.14% |
| The species is … | 82.16% | 1.13% |

v076 的三題採 FP32 decoder，開放重播採 v074 原來的 BF16。全詞表分母含其他延續；沒有從低單 token 機率推論模型不懂狗。這個點在 v076 的八個新主人指派中答對 5/8。對所有 40 個原先雙問命中的自然兩路狗點，單字物種題的 **Dog 首 token 機率中位 53.31%，範圍 33.20%–64.24%**。40/64 是候選通過兩道題的比例。對全部 64 個狗候選，這個單 token 機率中位為 55.39%；雙問篩選還要求第一題自由描述也命中。

RLG99 卡 3 啟動前查無 compute process，Omni Thinker revision f75b40e3da2003cdd6e1829b1f420ca70797c34e。各次資料、環境與原始檔 hash 見 summary.json。命令從本版目錄執行。

```sh
PY=/home/i_Angus/angus_MAI/.venv-research/bin/python
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -u replay.py
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" check_argmax.py
```

[512 個抽樣原文](samples.json) · [逐點機率](scores.json) · [摘要](summary.json) · [下一輪文獻與實驗設計](../v079_20261210_reversible_detail_design/README.md)

首 token 稽核中，topk 在量化 logits 平手時可採用與原生 argmax 不同的次序。保留首次 topk 記錄（247/256 前綴相符）；另依原生 argmax 重播，256/256 與既存回答前綴相符。焦點狗案例沒有平手。[原生重播](greedy_audit.json)

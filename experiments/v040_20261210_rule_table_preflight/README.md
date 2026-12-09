# v040 規則表與示例

2026-12-10，接 v038/v039。v038 能看到正解支持方向，但自由使用的 argmax 未過門檻。保持同樣規則、查詢詞與答法門檻，新增結構化查表（table）及同樣查表加無關示例（example）。示例用 sheep/horse、circle/square、river/forest，與測試的 dog/cow、顏色、地點不同。每格式都用 v038 的開發詞和四種交換規則，完整詞比較。優先 table；如果原始兩物種兩步數各 >=80%，進入新詞集。若都沒過，另外報相對空白方向，但不以之取代正確率。使用原樣 BF16、Qwen2-Audio v006 revision、seed 20261210、RLG99 GPU3。執行後記錄命令和結果。

## 結果

```sh
env CUDA_VISIBLE_DEVICES=3 /home/i_Angus/angus_MAI/.venv-research/bin/python -u run.py > run.log 2>&1
```

本目錄執行，RLG99 GPU3 事前 4 MiB、0%，runtime.json 記錄 revision、環境、seed、hash。table 對照狗一步 100%、兩步 68.75%，牛皆 100%。example 四格均 100%，依預設選 example 進 v041。空白按狗與牛鏡像鍵評分必為 50%（半分計入同分），其單側偏誤可由 run.log 的 dog 鍵計分讀到。v041 換新詞測泛化。

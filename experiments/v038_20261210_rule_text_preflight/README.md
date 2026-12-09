# v038 外生規則的文字對照

2026-12-10，v029/v032/v037。先測 model 是否能用輸入的 dog/cow 進行兩次任意查表。在已知 dog、cow、空白各兩種文字前綴測兩種提示格式。每種格式各兩組中介／目的詞，每組窮舉來源角色與出口規則各兩種對調。一步題測角色，兩步題測出口。評分固定為兩個候選答案詞的下一 token 機率，tie 半分，另保存完整詞表機率。主要先取每個明示物種在一步／兩步都至少 80%、且 blank 按 dog 和 cow 相反鍵平均為機率基線的格式。若兩者通過選較短的 compact，否則先用通過者。空白另報成對置換是否讓同一預測翻轉。通過後才能在 v039 用未見的詞／前綴測音訊。base Qwen2-Audio v006 snapshot，RLG99 GPU3，seed 20261210。

## 結果與命令

```sh
env CUDA_VISIBLE_DEVICES=3 /home/i_Angus/angus_MAI/.venv-research/bin/python -u run.py > run.log 2>&1
```

RLG99 GPU 3，開始時 4 MiB、0%。runtime.json 記錄模型版本、seed、hash 與環境；queries.json 與 records.json 為逐題資料。

| 格式 | 狗一步 | 狗兩步 | 牛一步 | 牛兩步 |
|---|---:|---:|---:|---:|
| compact | 62.5% | 56.25% | 100% | 62.5% |
| explicit | 56.25% | 56.25% | 100% | 71.88% |

兩個格式皆未通過。事後核對 explicit 加入輸入後，相對空白的 logits 方向在兩物種兩深度合計 64/64 次朝正解移動；原始答對門檻仍未過，不把方向改善當成選對。後版改規則表與異物種示範。

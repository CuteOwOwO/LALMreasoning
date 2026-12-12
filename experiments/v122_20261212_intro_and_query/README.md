# v122 前言與反問的交互作用

2026-12-12 事前設計。父版 v112、v119–121。用 v121 的 220 段來源及 11 對事件，交叉同類指派前言／中性前言、問同類／不同類、規則列順序、文字／逐字 TTS／真聲。兩問對同一表和目標的正解恰相反。人名從上一版題本固定映射抽取每事件的一個人名。沿用 v112 原文問法。全詞表首 token 主計分，候選 logits 次計分，報每路正反問與同一目標的差中之差。對真聲相對文字的額外反問損失，若移除同類前言後仍存在，原前言不足以獨自解釋。反問措辭與操作仍綁在一起。報 v112 用過的三類別組及其餘八組，所有錄音均取 v116。兩模型分開，並報各自以及共同在三路六題辨識達 .90 的子集。辨識題沿用 v121 設計。

ESC-50 revision e3e2a63ffff66b9a9735524551e3818e96af03ee。v121 三路音源和雜湊。Qwen2-Audio-7B-Instruct 0a095220c30b7b31434169c3086508ef3ea5bf0a 與 Qwen2.5-Omni-3B f75b40e3da2003cdd6e1829b1f420ca70797c34e，BF16/SDPA。seed 1221212。每個模型各 5,280 班表題和 1,320 辨識題，屬同來源配對。

## 命令

在本資料夾執行 `python3 freeze.py`。RLG00 啟動前兩張卡均為 2 MiB、0% 使用，無 compute processes。量測腳本也會逐次檢查。

```sh
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u run_batches.py . audio 0 1 > audio.log 2>&1
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u run_batches.py . omni 0 1 > omni.log 2>&1
python3 analyze.py
```

後續依序由 RLG00 上的 `CUDA_VISIBLE_DEVICES=0 bash followups.sh 0`、`CUDA_VISIBLE_DEVICES=1 bash followups.sh 1` 接續。執行環境、權重與題本 hash 由 runtime JSON 保存。

## 完成結果

每模型 6,600 次，共 13,200 次。兩支程序正常退出，7B 630.1 秒，Omni-3B 516.3 秒。逐一核對每模型 2,640 組正問／反問的音源和問句前綴一致、正解相反。7B 有 194 段、Omni 有 188 段過三路六題的辨識信心門檻，共同子集 172 段。下表在共同子集上按 11 類別對等權，打字提問。

| 模型與前言 | 文字 正問／反問 | TTS 正問／反問 | 真聲 正問／反問 |
|---|---:|---:|---:|
| Omni-3B 同類指派 | 99.7／89.4% | 97.9／74.7% | 98.7／48.8% |
| Omni-3B 中性 | 100.0／93.5% | 99.7／88.1% | 95.6／50.2% |
| Qwen2-Audio-7B 同類指派 | 99.5／52.7% | 99.2／58.2% | 63.0／49.5% |
| Qwen2-Audio-7B 中性 | 100.0／68.1% | 99.2／56.9% | 61.5／51.4% |

Omni-3B 中性前言下，真聲比文字多掉 38.9 點 [32.0, 46.2]。移除前言後，這個額外損失只縮小 0.7 點 [−8.2, 8.5]。原前言無法獨自解釋差距。只取 v112 未使用的八組類別、117 段共同過關錄音，中性前言下額外損失 40.1 點 [31.5, 49.3]。7B 真聲兩種前言的反問都在約五成，但正問基準只有六成出頭，文字的額外反問損失較大，與 Omni-3B 的差中之差方向相反。這是模型和任務格式的交互作用，反問與措辭仍一起操弄。結果支持分模型看錯法，下一步可用肯定句指定不同操作複測。

[完整分組與重抽區間](summary.json)

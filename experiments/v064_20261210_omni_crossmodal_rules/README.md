# v064 Omni 的五種動物表示與前瞻選點

設計與事前判準見 [protocol.md](protocol.md)。模型與分析完成。

## 結果

Qwen2.5-Omni-3B Thinker 的 160 組、800 個自然或人工描述輸入，另 4 個具名文字及 3 個空白控制；每個做 2 個獨立辨識問法與 32 個單次 A/B 條件，共 27,438 個條件（不含核對原生前向）。ESC-50 四類共有 117 個原始來源，沒有來源跨 fold；每類抽 40 張 CIFAR-10 test 原圖（32×32，雙三次放大至 224×224）。一列五種輸入僅共享物種；不代表同一隻動物或同一個事件。印字圖和 TTS 均是對應文字的衍生物。這是三種感知介面、五種呈現方式。沒有用影片或混合輸入。對每分片各核對五種呈現的辨識 logits 與原生 Thinker 全路徑，argmax 皆一致，最大 logit 差 .1875；BF16 和不同 batch 有微小漂移。所有輸入的單次原始 logits 與題目前特徵保留於分片，分析前核對逐檔 hash。

兩個辨識問題都給正類四選一機率 ≥.75 的留出點如下（每種 64 個）。以開發折的模態均值中心化後，到四個物種的來源參照均值比 cosine，入口真聲向照片正確 49/64，照片向真聲 52/64，真聲向文字 37/64；機會水準 16/64。此為已知概念檢索；只用四類。末位置的真聲向文字 64/64，不能據此判定有較強規則能力。

| 呈現 | 真聲 | 自然照片 | 文字 | 朗讀 | 印字圖 |
|---|---:|---:|---:|---:|---:|
| 兩問信心均過，全部動物 | 62/64 | 56/64 | 59/64 | 58/64 | 50/64 |
| 同樣條件，僅狗 | 16/16 | 15/16 | 15/16 | 16/16 | 12/16 |

16 組狗裡有 11 組五路皆過，4 組有四路，1 組有三路。入口平均的每個已辨識狗叫都比同組狗文字更靠近至少一個異類真聲。對圖像亦然，已辨識的 15 張狗照片皆比狗文字更靠近某張異類照片。這不測點到完整文字分布的距離。全動物的真聲／照片雙辨識過門檻有 55/64，原生嚴配只剩 2；真聲／文字分別為 57/64 和 1/64。認出同一動物與嚴配信心之間仍有很大落差。

字母規則的具名控制兩族均為 0/8 程式通過。全題原始分數與空白結果已保存，依設計不以這些分數解釋推理或定位，不以表現最好來源作結論。後續 [v066](../v066_20261210_omni_direct_word_rules/README.md) 與 [v068](../v068_20261210_omni_owner_binding/README.md) 獨立改用直接詞與自然物主關係。資料設計沿用，沒有把這些修訂當獨立資料複現。

## 環境、來源與命令

RLG99 卡 3 與 RLG00 空卡。RLG00 原有同帳號的另一個 math probe 用卡時，等待它釋出再使用；各分片開工記錄見 runtime.json。模型 revision f75b40e3da2003cdd6e1829b1f420ca70797c34e，transformers 4.57.1、torch 2.8.0+cu128、BF16，seed 641210。取模型及資料時用 HF 公開 API 釘住 commit，照其中提供的 SHA-256 驗證大檔。原始資料版號見 fetch.py。每組的動物來源、索引、聲音與圖像檔案雜湊、TTS voice 和印字字型在 manifest.json。完整模型及原媒體存 /mnt/local/i_Angus/lalm_reasoning/omni64/，跟 Git 分開。[模型卡](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) · [ESC-50](https://github.com/karolpiczak/ESC-50) · [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

以下於版本目錄執行，PY 是 RLG99 的 /home/i_Angus/angus_MAI/.venv-research/bin/python，RLG00 對應 /mnt/local/i_Angus/mai-latent-venv/bin/python。分片各自以當時空閒的 GPU 執行；run.py 的參數是資料分片，CUDA_VISIBLE_DEVICES 是物理卡號。跨主機先同步 model/ 和 stimuli/。原始模型前向核對、雜湊與分析均已完成。

```sh
python3 fetch.py
"$PY" prepare.py
CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -u run.py 0
CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -u run.py 1
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -u run.py 2
OPENBLAS_NUM_THREADS=1 "$PY" analyze.py
OPENBLAS_NUM_THREADS=1 "$PY" dog_audit.py
```

[逐來源檢索與選點控制](summary.json) · [16 組狗的位置與辨識](dog_audit.json)

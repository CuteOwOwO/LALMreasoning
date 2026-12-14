# v268 留出新說話者驗證正常供體的窄窗

父版 v261。以 LibriSpeech test-other 的 32 位說話者各一句，重做音高兩種強反方向和同方向較小位移。採 v208 的既有渲染與選材規則，在模型執行前固定素材及每個 WAV 的 SHA。排除 v208/v209 的說話者；test-other 來源曾用於其他題型，本分析的音高干預及選窗未見此資料。模型窗口固定 L26–27，相鄰等寬 L24–25、L28–29，四排列及評分同 v261。主指標為全量來源的分差變化，說話者配對 95% 區間，另報合格樣本的反向改答。乾淨 X/Y 兩方向各需有 22/32 來源方向正確；未達時結果屬診斷。

## 重跑

素材打包檔名為 test-other-mapping.tar.gz，其來源為 LibriSpeech test-other。和 v208、v209 的說話者 ID 比對交集為空。首次在 RLG00 生成時，該主機的本機磁碟沒有原始壓縮檔，程序在開檔時退出。改用 RLG99 的本機來源生成素材，WAV 及 manifest 寫在共享目錄，GPU 運算在 RLG00。原始壓縮檔、渲染程式及每片 WAV 的 SHA 見 manifest。WAV 由既有命令重建，未提交到 Git。

```sh
# RLG99。若要重建已存在的素材，請以新輸出目錄執行。
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u experiments/v208_20261214_pitch_worlds_pilot/make_audio.py /mnt/local/i_Angus/lalm_reasoning/pitch_worlds/test-other-mapping.tar.gz --root experiments/v268_20261215_native_pitch_new_speakers --n 32 --levels -500 -250 0 250 500
# RLG00
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /mnt/local/i_Angus/mai-latent-venv/bin/python -u experiments/v268_20261215_native_pitch_new_speakers/measure.py
python3 experiments/v261_20261215_native_text_handoff/analyze.py experiments/v268_20261215_native_pitch_new_speakers native_new
```

## 完成結果

32 位新說話者、128 個排列。X/Y 乾淨合成方向分別為 28/32 與 26/32，通過 22/32 門檻。乾淨世界都答對且答案相反的排列共 53。

| 正常反向供體前文的讀取層 | 改答 | 有向分差 |
| --- | ---: | ---: |
| 無 | 0/53 | +.2024 |
| L24–25 | 2/53 | +.1979 |
| L26–27 | 50/53 | −.1433 |
| L28–29 | 2/53 | +.2074 |
| 全部層 | 52/53 | −.1498 |

L26–27 比 L24–25 和 L28–29 的反向位移分別多 .3412 [.2280,.4632] 與 .3507 [.2362,.4745]。同向較弱供體在 L26–27 的平均分差仍為正（+.0967），比反向供體高 .2400 [.1553,.3322]。所有 X 自換端點精確重現。結果在未參與選窗的新說話者上複驗 v261，適用同樣的音高任務、模型與格式。

[逐題輸出](results/) · [配對分差及區間](summary.json) · [素材清單](manifest.json) · [執行環境](runtime.json)

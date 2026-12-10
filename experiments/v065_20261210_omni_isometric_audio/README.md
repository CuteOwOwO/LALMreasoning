# v065 同聲音、等入口資訊、等幅旋轉

[事前判準](protocol.md)。基底已封存，字母規則依陽性控制停止。

## 狀態更新

v064 四種明示名稱 × 兩種相反選項順序，兩個題族八個程式都未達門檻。故沒有啟動本版使用 A/B 規則的 GPU campaign。相同、事前固定的可逆介入與保護子空間實作由 [v067](../v067_20261210_omni_equivalent_word_decisions/README.md) 及 [v069](../v069_20261210_omni_isometric_binding/README.md) 直接匯入。v065 本身無模型成績或 GPU 執行命令。讀數是否真正在 BF16 與原生模型下保留，由這兩版稽核。

方向依 v064 開發折 64 段錄音固定，以 v064 的 Python 環境在本版目錄執行 `OPENBLAS_NUM_THREADS=1 "$PY" freeze_basis.py`。基底、參照 token IDs、開發錄音特徵來源 hash 與 seed 在 [basis_manifest.json](basis_manifest.json)，基底 SHA-256 為 `0775f04841dba5359de1f588ac5ded7201b2c2501f62331891986fc6b819b1a0`。各主機讀取同一份基底。
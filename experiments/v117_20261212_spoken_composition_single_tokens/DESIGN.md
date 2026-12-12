# v117 合成兩步規則，改用單 token 姓名

## 事前設計

沿用 v115 的資產、樣本、兩步指派與主要對照，將最終答案 Iris、Helen 改為 Joe、James。原因是固定模型的 tokenizer 在助理回覆前綴之後會把前兩個名字拆為兩個 token，把後兩個各分成單 token。其他 prompt、兩個首步人名、語音、目標、條件與 scoring 依原 v115。176 次預定作答，先確認純文字對照能執行兩步。原版 v115 檔案保留。

準備命令 `python3 prepare_composition.py`。共用 v116 的量測與控制程式，見該版。固定 seed 961212，模型與資料 revision 同 v096。

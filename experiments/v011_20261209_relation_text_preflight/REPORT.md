# v011 結果：原關係推理支線的文字控制

完整486個dev條件，按dev選方式`direct`，再跑243個held-concept條件。全量生成及題目保留；未執行本版的audio推理。

| split／方式 | task | 正確 | balanced accuracy | YES／NO正確率 | 格式失敗 | 忽略位置的bag oracle命中上限 |
|---|---|---:|---:|---|---:|---:|
| dev/direct | pair1 | 54/81 | 50.0% | {'yes': 0.0, 'no': 1.0} | 0 | 70.4% |
| dev/direct | pair2 | 54/81 | 50.0% | {'yes': 0.0, 'no': 1.0} | 0 | 70.4% |
| dev/direct | composition | 0/81 | 0.0% | {'yes': 0.0, 'no': 0.0} | 81 | 85.2% |
| dev/reasoned | pair1 | 0/81 | 0.0% | {'yes': 0.0, 'no': 0.0} | 81 | 70.4% |
| dev/reasoned | pair2 | 0/81 | 0.0% | {'yes': 0.0, 'no': 0.0} | 81 | 70.4% |
| dev/reasoned | composition | 4/81 | 5.6% | {'yes': 0.0, 'no': 0.1111111111111111} | 73 | 85.2% |
| held/direct | pair1 | 54/81 | 50.0% | {'yes': 0.0, 'no': 1.0} | 0 | 70.4% |
| held/direct | pair2 | 54/81 | 50.0% | {'yes': 0.0, 'no': 1.0} | 0 | 70.4% |
| held/direct | composition | 0/81 | 0.0% | {'yes': 0.0, 'no': 0.0} | 81 | 85.2% |

事前audio擴展門檻是否全部通過：**False**。

門檻為每task balanced accuracy≥95%且每真值≥90%，dev與held-concept都要通過。未通過時，不能以少量文字成功題擴大audio並宣稱發現模態推理缺陷。通過也只是此文字控制可用，尚未證明任何audio機制。

完整truth table及同bag不同順序例子保留，bag oracle僅是對本均勻有限題組、忽略位置時的最佳參考上限，不是模型已用該策略的證據。這支線保留使用者要求嘗試的原想法，三模態主線並未被取代。

# 從「同意思」到可否證的命題

令 x 為自然輸入，m 為輸入路徑，H_m(x) 是完整原生 token 序列，c 是任務所需事件類別，q 是當次隨機指定規則。模型固定，答案分布為 pθ(y|H,q)。我們只觀察一小部分空間，不假設音訊、文字和 TTS 原生序列長度相同。

真正的任務等價定義為：對事前指定的一族問題 Q，兩個表示能讓理想觀察者得到相同的答案後驗。記作

    H ~Q H'  iff  P(Y | H,q) = P(Y | H',q), for every q in Q.

這涉及未知的真實分布，不可能由兩個辨識問句證明。本輪把 Q 限為只需事件類別與明示規則就可解的任務，資料類別給出候選等價，原生辨識問句、free description 與信心匹配提供有限核驗。caption 會丟掉無關聲學細節；若問題需細節，它們不再等價。

定義辨識 signature s(H) 為兩個排列校正後的四類機率向量；行為纖維的有限近似為

    Fε(c,s) = {H : named(H)=c, s(H) has correct class >= .75,
                 max_j TV(s_j(H),s_j) <= ε}, ε=.05.

這不是新的真語意度量，也不保證所有辨識問題相同。它只是規則之外、事前固定的可驗證匹配條件。

對固定模型與問題分布 D，定義可用性

    Uθ(H;D) = E_(q,y*)~D [1(argmax_y pθ(y|H,q)=y*)].

兩個問題要分開回答：(i) Fε 中是否存在穩健的 U 差異；(ii) 能否用不含測試規則答案的特徵 g(H) 預測這差異。前者可以有、後者未必成立。令 η(H)=E[U|s(H),length,mode]，幾何增量的可否證檢驗是 g(H) 能否在來源與規則留出後，降低 U 的預測損失／改善三路選點，超越 η。這是條件預測增量，不是因果效應。

辨識相似不應被假定必然導致推理相似。若模型嚴格經一個類別 bottleneck 計算，

    pθ(y|H,q) = Σ_c K_q(y|c) pθ(c|H),

且同一 stochastic kernel K_q 用於所有表示，則由 TV 在 stochastic kernel 下收縮：

    TV(pθ(Y|H,q),pθ(Y|H',q)) <= TV(pθ(C|H),pθ(C|H')).

證明：把左側寫成 1/2 Σ_y |Σ_c K_q(y|c)(p_c-p'_c)|，三角不等式後，以 Σ_y K_q(y|c)=1 得右側。故 **若辨識真的給出完整且共享的 bottleneck 後驗**，答案的機率差不能任意放大。注意 argmax 可以在接近決策邊界時翻轉，即便 TV 很小；所以只數翻轉不夠。

本實驗的四選 signature 並非完整 c 後驗，而且規則可能改變模型對輸入的解讀。觀察到超過 signature 差異的答案變化只能否決「此有限 signature 是共享 bottleneck」的操作性近似；不能否定所有可能的語意 bottleneck。此界線是本輪的主要數學約束。原始單 token full probability 也不是完整自然語言答案分布，只對受測離散答案成立。

還需要防止候選重正規化放大差異：分析額外將辨識的四個字母機率加上 OTHER（其他整個詞表），答案的兩個姓名機率也加上 OTHER，直接計算未條件化的 TV。這是完整詞表的 coarse-graining；只有候選內重正規化的數字，不拿來聲稱違反資料處理界。

若允許近似 bottleneck，令 δ(H,q)=TV(pθ(Y|H,q),K_q s(H))，三角不等式進一步給出

    TV(answer(H,q),answer(H',q)) <= TV(s(H),s(H')) + δ(H,q) + δ(H',q).

因此正的 `answer TV - recognition TV` 是至少一方偏離該操作性共享 bottleneck 的總誤差下界。這不是「語意差異的下界」：辨識 query 可能量不全，而且 H 和 H' 都可能仍保有相同 c。分析同時保留條件化與 OTHER 版本，未將 lower bound 當作新定理。

尤其，這只檢查「先抽出 C，再用共享 stochastic K 轉答案」的概率分解，**不是排除任意非線性函數 F(s(H),q)**。非線性函數能放大接近的 posterior；有限 signature 也可能在小數差異中保留額外線索。因此本輪 TV excess 不能證明模型必然繞過 signature、存在獨立推理通路，或找到新的語意維度。這是對一個明確但較強的計算假說的診斷。

對高維空間，假設辨識 signature 的局部 Jacobian J_s 在某點秩 r、常秩且可微，則等 signature 的局部水平集維度 d-r（常秩定理）。這只說明可能存在大量辨識不變方向，不保證這些方向在自然輸入的像 H(X) 上存在，更不保證 U 沿方向改變。本輪自然資料就是要查它和自然分布的交集，避免把高維維數計數當成發現。

幾何測量只是代理：入口 mean、std 和中層／末層 pooled states 非一對一，不可由相同 pooled vector 推得完整表示相同。PCA 僅用於有限樣本診斷與有正則的預測；主張依留出行為及基線比較，而非散點圖。

## 參考而非照搬

- Xu et al., [A Theory of Usable Information Under Computational Constraints](https://arxiv.org/abs/2002.10689), ICLR 2020：限制讀取者後，資訊可用性不同於無限計算下的資訊量。本輪固定 θ，沒有估計整個模型族的 V-information，不能把 logit 差稱成它的估計。
- Elazar et al., [Amnesic Probing](https://arxiv.org/abs/2006.00995), TACL 2021：可讀出與實際使用要分辨。本輪不做其刪除介入；只借鑑證據邊界。

以上是標準機率不等式與本研究的操作性設計，沒有宣稱新的定理或已證明一個未知推理子空間存在。

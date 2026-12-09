# 用決策價值定義表徵可用性

## 1. 語意是一個可驗證的等價關係

令 $C$ 是本任務真的用得到的隱變數（這裡先用動物），$Z$ 是問題尚未呈現時的表徵，$q$ 是獨立於 $C$ 抽出的外生任務。若只測辨識 top-1，兩個向量都答狗仍可能有很不一樣的類別後驗。令 $p_z(c)=P(C=c\mid Z=z)$，以 $d_{\rm sem}(z,z')=\tfrac12\|p_z-p_{z'}\|_1$ 定義任務變數上的差；有限樣本只能靠獨立讀取器估計 $p_z$。若固定動作 $a$ 的報酬落在 $[0,1]$，

$$
\sup_{r:\mathcal C\times\mathcal A\to[0,1]}\left|\mathbb E_{p_z}r(C,a)-\mathbb E_{p_{z'}}r(C,a)\right|=d_{\rm sem}(z,z').
$$

證明是把正質量差加起來，$r=\mathbf 1[p_z(c)>p_{z'}(c)]$ 達上界。同理，兩個表徵的最優決策價值差不超過它，因為逐動作的期望差皆被界住。這是固定一對後驗的寫法，與 Blackwell 比較整個訊號實驗的可決策價值有關。若從同一 representation 加獨立噪音或後處理，資料處理不等式保證理想最優效用不會提升；但有限解碼器可以因重新編碼反而變強。 [Blackwell, Equivalent Comparisons of Experiments](https://doi.org/10.1214/aoms/1177729032)

## 2. Bellman 遞迴把辨識與後續運算分開

我們控制每回合的初始編碼 $g_q:C\to S$、外生 transition $P_{q,t}$、終止報酬 $r_a(s)=\mathbf 1[s=a]$。不學 policy 也可自 oracle 遞迴得出真值：

$$
Q_H(s,a)=r_a(s),\qquad Q_t(s,a)=\sum_{s'}P_{q,t}(s'\mid s)Q_{t+1}(s',a),\qquad V^*(p_z,q)=\max_a p_z^\top G_q P_{q,0}\cdots P_{q,H-1}r_a .
$$

$G_q$ 是 $g_q$ 的 one-hot 矩陣。對固定任務的只看輸入向量，始終可能需要運算才能找到正解。此處中間轉移是外生的，決策只在最後一步。若日後允許查資料、讀回中間狀態，將 $s$ 擴成 belief 與剩餘 budget，Bellman 的 max 可以放進每一步。

在本題庫 $P_t$ 是二元 permutation。令 $b_{q,z}=p_z^\top G_q$，理想初始狀態概率最大值**與深度無關**，因 $\|b_{q,z}P_0\cdots P_{H-1}\|_\infty=\|b_{q,z}\|_\infty$。同理保留 total variation。把辨識機率用程式傳過轉移即可算分，這是可實作的外部 solver。拿它與凍結模型一步直接答比較：

$$
\widehat\Delta_H(z,q) = ((\hat p_z^\top G_q)P_{0:H})_{y_q} - \pi_\theta(y_q\mid z,q,H).
$$

$\widehat\Delta$ 是明定外部參考減模型答案分數，不是估出的 Bayes regret 上界，可能負（例如原辨識讀取器低估、模型得到其他線索）。兩個條件若 $\hat p_z$ 差距很小，且外部 solver 留住相同輸入事實，但實際差隨深度擴大，是可反駁的**計算可用性**證據。中繼上一步 oracle label 另作比較，可定位丟失的步數，仍不能單獨確定內部路徑。

## 3. 一個能失敗的因子化定律

令 $B_t=+1$ 表示第 $t$ 步狀態正確或 $-1$ 表示錯。假設二元轉移時每步增加獨立對稱誤差 $E_t\in\{-1,+1\}$，$P(E_t=-1)=\epsilon_t$，則 $B_H=B_0\prod_{t=1}^H E_t$，所以

$$
A_H-\tfrac12=\left(A_0-\tfrac12\right)\prod_{t=1}^H(1-2\epsilon_t).
$$

如果所有 $\epsilon_t$ 一樣，就得到 depth 對超過隨機的效用做指數折損；首個狀態讀錯或後續計算錯都能壓低分數。可在短程深度 0/1 擬合 $\rho=1-2\epsilon$，盲測 2/4 而不調參，也可用直接給正確中間態的對照估各步誤差。若隨深度分數上升、非指數或反覆推翻，對稱獨立模型就被否定。這裡是檢驗同一 frozen LALM 的誤差傳播，類比值遞迴。 [Dayan, Improving Generalization for Temporal Difference Learning](https://www.gatsby.ucl.ac.uk/~dayan/papers/d93b.pdf)

## 4. 文字區是可獨立檢驗的幾何假說

用凍結訓練資料量 $a(z)$（v036 距離／接收區）。若 $V_\theta$ 與距離的關係，給定 $\hat p_z$、$C$、$M$ 後消失，就把文字距離解釋為可分來源的量。若在各來源內、留出動物與任務時仍可預測 $\widehat\Delta$，再做隨機方向與等幅度介入檢查因果。由於 v036 在接收區內只有文字，既有資料不能識別「跨進區域本身」的因果效果；連續分數及支持重疊需另驗。讀取器、失敗例、分層閾值、版號均應保留。

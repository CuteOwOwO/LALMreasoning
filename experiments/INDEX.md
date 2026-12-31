# 研究與實驗版本

| 版本 | 資料夾 | 父版本 | 狀態 | 做了什麼／主要發現 |
|---|---|---|---|---|
| v001 | [audio_access_smoke](audio_access_smoke/REPORT.md) | 原始 brief | 已完成探索 | 三概念 × 三題型、跨模態及末 token patch；事後加入換音／靜音。兩步題有選項偏好風險。首輪與加入對照後結果分檔，但當時程式曾直接修訂；不可視為完全不可變的程式快照。 |
| v002 | [audio_access_balanced](audio_access_balanced/REPORT.md) | v001 | 已完成探索 | 三概念各三段不同 hash 音檔，81 筆配對；規則題全未通過嚴格文字控制。另重算既有 T1 動物題，固定辨識成功455筆有100筆文字對／音訊錯、26筆反向。 |
| v003 | [representation_computation_review](v003_20261209_representation_computation_review/README.md) | v001/v002、使用者澄清 | 文獻與設計研究完成；未跑新實驗 | 從 CV、world model、usable information 重新界定核心問題，建立可區分資訊、介面與計算結構的研究框架。 |
| v004 | [method_design](v004_20261209_method_design/README.md) | v003 | 方法設計完成；未執行模型 | 提出讀出／推理成本曲線、問題無關表示編譯器、語意變數交換、運算一致性四種方法，列出控制及事前判準。 |
| v005 | [semantic_equivalence_design](v005_20261209_semantic_equivalence_design/README.md) | v004、使用者修正 | 方法設計完成；未執行模型 | 優先定位語意可比的層／表示，再分析關係形成與因果使用；不以訓練 adapter 為主線。 |
| v006 | [trimodal_geometry](v006_20261209_trimodal_geometry/README.md) | v005、使用者澄清 | 已完成；見REPORT | 九概念×36配對×真實聲音／文字／TTS，先量模態可分性與概念可讀出性；保留推理支線。 |
| v007 | [trimodal_reasoning](v007_20261209_trimodal_reasoning/README.md) | v006 | 已完成；見REPORT | 同972輸入的九選一辨識、SAKURA知識題與模型自辨識後文字重編碼；完整生成評分，前綴一致性已通過。 |
| v008 | [matched_audio_length](v008_20261209_matched_audio_length/README.md) | v006/v007 | 已完成；見REPORT | 原配對兩種audio僅補零到共同17秒，控制token長度／位置，重測modality與concept分類。 |
| v009 | [modality_shift_intervention](v009_20261209_modality_shift_intervention/README.md) | v006/v007 | 已完成；見REPORT | 不訓練adapter，對audio中間狀態施加training均值方向；以辨識保留選α，再test知識題及等norm隨機對照。 |
| v010 | [answer_position_padding_controls](v010_20261209_answer_position_padding_controls/README.md) | v007/v008 | 已完成；見REPORT | 固定test54配對，完整四選項循環平衡及原聲末尾padding的行為控制；972條件紀錄。 |
| v011 | [relation_text_preflight](v011_20261209_relation_text_preflight/README.md) | v004/v005支線 | 已完成；見REPORT | 保留關係推理想法，先跑486開發與243新概念文字truth-table控制，未過關不擴大audio。 |
| v012 | [modality_neutral_questions](v012_20261209_modality_neutral_questions/README.md) | v007/v010 | 已完成；見REPORT | 模態中性target-animal題幹，648三模態排列及216 question-only對照，檢查指涉歧義與先驗。 |
| v013 | [af3_replication](v013_20261209_af3_replication/README.md) | v006/v012 | 已完成；見REPORT | AF3同972輸入；content_mean概念97.53%／模態100%，文字smoke未過，未做知識差距複核。 |
| v014 | [self_identify_recode_controls](v014_20261209_self_identify_recode_controls/README.md) | v007/v012 | 已完成；分析／稽核通過 | audio＋自辨識名稱：sound60.6%、TTS63.0%，原直接51.9%／47.7%；generic無同幅增益。純文字重編碼sound增益仍不確定。 |
| v015 | [semantic_candidate_search](v015_20261209_semantic_candidate_search/README.md) | v005/v006/v014、使用者澄清 | 文獻／方法設計完成；未跑模型 | 先建立內容可核對的自然落點，再考慮保留事實讀取的latent搜尋；先封存候選再測推理，區分自然落點與人工怪點。 |
| v016 | [language_alignment_hypothesis](v016_20261209_language_alignment_hypothesis/README.md) | v003/v005/v015、使用者新動機 | 研究問題／文獻核對；未跑模型 | 語言對齊是否等於更適合推理？區分文字tokens、語言訓練latent與其他表示；分開既有LLM相容性和等預算可用性。 |
| v017 | [reversible_alignment](v017_20261209_reversible_alignment/README.md) | v006/v009/v012/v015/v016 | 完成並稽核 | 無損翻轉可提高類別文字對齊。真聲未過辨識門檻；TTS QA 原表示 102/216、朝文字與隨機翻轉均 94/216。 |
| v018 | [pitch_read_budget](v018_20261209_pitch_read_budget/README.md) | v016/v017 | 有限世界窮舉完成 | 同一對音級的兩種可逆表示；一次欄位讀取時依問題出現雙向優勢，兩次讀取均滿分。 |
| v019 | [alignment_operation_design](v019_20261209_alignment_operation_design/README.md) | v016/v017/v018 | 設計完成，未訓練 | 用同波形、兩種對齊載體 × 兩種音級座標，測留出操作能否事先預測勝負。 |
| v020 | [full_sign](v020_20261209_full_sign/README.md) | v017 | 完成並稽核 | 全反號後真聲與 TTS 辨識均 0/54，大量輸出未解析；數值逐位可逆。 |
| v021 | [natural_concept_map](v021_20261209_natural_concept_map/README.md) | v006/v007/v012/v015/v020 | CPU 完成 | 以自然輸入畫概念地圖，測跨來源近鄰與 QA 選點。 |
| v022 | [cross_source_shape](v022_20261209_cross_source_shape/README.md) | v021 | CPU 完成 | 九個類中心的 36 個距離在三來源間排名部分一致，ρ 約 .48–.68。 |
| v023 | [human_similarity_reference](v023_20261209_human_similarity_reference/README.md) | v021/v022 | 文獻及外部比較完成 | 對人類行為學出的 42 維 VICE，以八動物做雙重置換對照；真聲整體相關 .557，主要類內檢驗未過。 |
| v024 | [audio_point_description](v024_20261209_audio_point_description/README.md) | v006/v021/v022 | 完成 | 216 組 audio/text 四點檢查，173 個新增音訊點盲讀動物與來源。 |
| v025 | [acoustic_point_readout](v025_20261209_acoustic_point_readout/README.md) | v024 | 完成 | 從單一 anchor 讀時長及頻譜中點；時長可估，頻譜較粗，新資料區間覆蓋不足。 |
| v026 | [target_free_latent_search](v026_20261209_target_free_latent_search/README.md) | v020/v024/v025 | 完成 | 無音波、無指定答案，以隨機點及梯度搜尋；首 token 目標明顯提升，0/8 得到跨問法穩定命名。 |
| v027 | [latent_name_transfer](v027_20261209_latent_name_transfer/README.md) | v026 | 完成 | 兩個自發詞再給名稱監督；水壺在兩起點均命名 2/3、屬性 6/8，木槌跨起點未過。 |
| v028 | [latent_search_96](v028_20261209_latent_search_96/README.md) | v026 | 完成並核對 | 96 個起點均跑 32 步；新增 0/88、累計 0/96 通過嚴格命名，human/person 近義例僅 1/3 留出問法一致。 |
| v029 | [event_source_transfer](v029_20261210_event_source_transfer/README.md) | v026/v028 | 完成 | 事件／典型來源重評為 1/96 個人類候選；新規則及知識題的文字對照均未過。 |
| v030 | [text_region_utility](v030_20261210_text_region_utility/README.md) | v006/v012/v021/v029 | CPU 完成 | 50 組皆辨識正確時原聲全在文字區外，11 組四次全對；用相對距離挑表示僅比隨機多 0.75 個百分點。 |
| v031 | [dog_confidence_knowledge](v031_20261210_dog_confidence_knowledge/README.md) | v006/v029/v030 | 完成 | 96 個狗輸入，95 個通過雙辨識；同組嚴格匹配僅 5 對，狗文字知識正對照未過。 |
| v032 | [dog_knowledge_cloze](v032_20261210_dog_knowledge_cloze/README.md) | v031 | 完成 | 直接比較答案詞，四個文字方向對照全過；同來源配對無穩定留題優勢。 |
| v033 | [cross_example_dog_matching](v033_20261210_cross_example_dog_matching/README.md) | v031/v032 | CPU 完成 | 真聲配文字 14 對，開發偏好真聲，留題原始正確率都是 5/8。 |
| v034 | [dog_vector_distances](v034_20261210_dog_vector_distances/README.md) | v006/v031/v033 | CPU 完成 | 32/32 段狗叫都比起同組狗文字更靠近同編號牛叫，兩種全維距離一致。 |
| v035 | [free_answer_audit](v035_20261210_free_answer_audit/README.md) | v032/v033/v034 | 停止，無結果 | 依使用者指示暫停自由答題。 |
| v036 | [semantic_transfer_text_region](v036_20261210_semantic_transfer_text_region/README.md) | v006/v021/v030/v034 | CPU 完成 | 54 個文字、0 個原聲、0 個朗讀進入校正區。二選一真聲跨模態仍達 409/432。 |
| v037 | [cross_template_retrieval](v037_20261210_cross_template_retrieval/README.md) | v036 | CPU 完成 | 九類新句型庫，中心化真聲 47/54、朗讀 46/54；缺席類拒判失敗。 |
| v038 | [rule_text_preflight](v038_20261210_rule_text_preflight/README.md) | v029/v032/v037 | 完成，未過控制 | 文字狗兩步最高 56.25%。 |
| v039 | [rule_transfer_modalities](v039_20261210_rule_transfer_modalities/README.md) | v038 | 未執行 | 前版格式控制未過。 |
| v040 | [rule_table_preflight](v040_20261210_rule_table_preflight/README.md) | v038 | 完成 | 規則表加異物種示例，在開發詞上兩種動物都 100%。 |
| v041 | [balanced_rule_transfer](v041_20261210_balanced_rule_transfer/README.md) | v040 | 完成 | 20 個辨識通過組的一步，真聲 90.94%、文字 100%、朗讀 96.25%；兩步控制未過。 |
| v042 | [open_set_absolute_support](v042_20261210_open_set_absolute_support/README.md) | v037 | CPU 完成 | 真聲缺席類拒 43/54，保留已知 399/432；朗讀未過。 |
| v043 | [concept_direction_intervention](v043_20261210_concept_direction_intervention/README.md) | v041 | 完成 | block 24 單 token 方向替換 0/36 翻辨識，規則未改。 |
| v044 | [rule_confidence_matching](v044_20261210_rule_confidence_matching/README.md) | v041/v033 | CPU 完成 | 真聲／文字嚴配只有 4 對，一步 96.9%／100%。 |
| v045 | [decision_chain_preflight](v045_20261210_decision_chain_preflight/README.md) | v041/v044 | 完成，控制未過 | 九類轉移表與 SWAP/KEEP 失敗，保存有限步價值推導。 |
| v046 | [finite_horizon_campaign](v046_20261210_finite_horizon_campaign/README.md) | v045/v040 | 完成 | 432 個自然輸入，外部精確傳遞不隨深度下降；單次直接作答後段控制失敗。 |
| v047 | [counterfactual_scoring](v047_20261210_counterfactual_scoring/README.md) | v046 | 完成 | 對調映射並扣空白後，0/1 步文字控制八種都 100%。 |
| v048 | [calibrated_value_reader](v048_20261210_calibrated_value_reader/README.md) | v045/v046/v036 | CPU 完成 | 獨立讀取器真聲 96/96、朗讀 93/96；精確價值不隨深度變。 |
| v049 | [semantic_fiber_projection](v049_20261210_semantic_fiber_projection/README.md) | v036/v048 | CPU 完成 | 封閉解使 96/96 個三讀出等分向量跨進文字區。 |
| v050 | [text_fiber_intervention](v050_20261210_text_fiber_intervention/README.md) | v049/v046 | 完成 | 晚層實際跨入 99.77–100%，一步查表無優勢。 |
| v051 | [heldout_counterfactual_campaign](v051_20261210_heldout_counterfactual_campaign/README.md) | v047/v046 | 完成 | 三個新程式，對比策略深度零真聲 95.66%，一步 63.54%，文字 99.65%。 |
| v052 | [out_of_domain_value_prediction](v052_20261210_out_of_domain_value_prediction/README.md) | v036/v046 | CPU 完成 | 跨物種及規則留出，文字距離未改善預測。 |
| v053 | [transition_kernel_budget](v053_20261210_transition_kernel_budget/README.md) | v045/v046/v051 | 完成 | 逐步對比 kernel 新規則 100%；推得真聲四步約 95.66%，含外部計算。 |
| v054 | [early_boundary_interventions](v054_20261210_early_boundary_interventions/README.md) | v049/v050 | 完成 | 離線套入 block12 未達跨界，block24 朗讀跨界無明顯效果。 |
| v055 | [multireader_matched_value](v055_20261210_multireader_matched_value/README.md) | v046/v048/v051 | CPU 完成 | 93 個二類讀取器配對，原生信心嚴配下無真聲／文字重疊。 |
| v056 | [live_fiber_intervention](v056_20261210_live_fiber_intervention/README.md) | v054/v049 | 完成 | block12/24 實際皆跨界，與等幅隨機相比無明顯改善。 |
| v057 | [reward_fingerprint](v057_20261210_reward_fingerprint/README.md) | v045/v048 | CPU 完成 | pooled 八類重建真聲 95/96、文字 96/96、朗讀 92/96。 |
| v058 | [payoff_equivalent_match](v058_20261210_payoff_equivalent_match/README.md) | v055/v057/v051 | CPU 完成 | 兩個八類讀取器有 81 對；零步差 2.06 點、一步 35.60 點，原模型嚴配重疊零。 |
| v059 | [within_sound_rule_ranking](v059_20261210_within_sound_rule_ranking/README.md) | v051/v052/v058 | CPU 完成 | 同物種真聲留出規則，加入第 31 層向量排名 41.98%，信心與音長基線 45.68%。 |
| v060 | [same_concept_rule_retest](v060_20261210_same_concept_rule_retest/README.md) | v051/v058/v059 | 完成 | 81 對輔助讀取匹配，同運算換詞與問法文字領先 24.48 點；錄音排名 72/115，置換 p=.1015。 |
| v061 | [rule_row_order](v061_20261210_rule_row_order/README.md) | v060 | 完成 | 列序均衡後差距 23.93 點；列在前使四對等權的模態差增加 44.05 點。 |
| v062 | [duration_matched_silence](v062_20261210_duration_matched_silence/README.md) | v060/v061 | 完成 | 改等長靜音基準，匹配樣本的平均模態差從 23.93 降至 17.25 點。 |
| v063 | [input_equivalence_design](v063_20261210_input_equivalence_design/README.md) | v006/v017/v049/v058/v062 | 文獻與設計完成，未執行 | 固定文字參照距離與線性概念讀數，以可逆入口介入測試能否在未見題事前選出更好用的表示。 |
| v064 | [omni_crossmodal_rules](v064_20261210_omni_crossmodal_rules/README.md) | v063/v060–062 | 完成 | 16 組留出狗有 11 組五路皆過辨識；原生 A/B 兩題族控制皆未通過。 |
| v065 | [omni_isometric_audio](v065_20261210_omni_isometric_audio/README.md) | v063/v064 | 方向已封存，未跑字母規則 | BF16 前可逆等幅旋轉，父版字母格式未過，轉 v067/v069。 |
| v066 | [omni_direct_word_rules](v066_20261210_omni_direct_word_rules/README.md) | v064 | 完成 | 原生只有一個合格保留程式；兩查詢選五路 97.27%，較固定文字多 7.42 點但區間含零。 |
| v067 | [omni_equivalent_word_decisions](v067_20261210_omni_equivalent_word_decisions/README.md) | v065/v066 | 完成 | 兩查詢直接詞七選一 87.89%；比固定臂多 3.13 點，未過 5 點門檻。 |
| v068 | [omni_owner_binding](v068_20261210_omni_owner_binding/README.md) | v064/v066 | 完成 | 原生物主四個保留程式通過；自然兩路選點 93.07%，信心長度基線 92.87%。 |
| v069 | [omni_isometric_binding](v069_20261210_omni_isometric_binding/README.md) | v065/v067/v068 | 完成 | 62/64 段有多個嚴配入口；單次物主 15/2,912 個嚴格翻轉，選點未勝雙基線。 |
| v070 | [omni_flip_precision](v070_20261210_omni_flip_precision/README.md) | v068/v069 | 完成 | 全數複核 15 次嚴配 BF16 翻轉，10 次在 FP32 仍翻轉且信心匹配，來自 4 個來源。 |
| v071 | [omni_open_names](v071_20261210_omni_open_names/README.md) | v064/v068 | 完成 | 14/16 組狗在五入口兩個開放問句皆命中；白圖與靜音首問亦會答狗。 |
| v072 | [omni_seed_search](v072_20261210_omni_seed_search/README.md) | v064/v068/v071 | 完成 | 全掃 3,072 個人工位置，抽驗 326 個中 90 個雙命名命中；含 23 個狗。 |
| v073 | [omni_search_rules](v073_20261210_omni_search_rules/README.md) | v071/v072 | 完成 | 幾何特徵對新種子組的命名或物主預測均未雙向改善。 |
| v074 | [omni_concept_swap](v074_20261210_omni_concept_swap/README.md) | v071/v072/v073 | 完成 | 第三折固定配方換物種，真聲＋照片 116/256、五路 38/256、亂序 0/256 雙問命中。 |
| v075 | [omni_named_point_utility](v075_20261210_omni_named_point_utility/README.md) | v068/v072/v073/v074 | 單 token 斷言停止 | Sara 被拆成兩詞元，保留設計，轉 v076。 |
| v076 | [omni_named_rules_single_token](v076_20261210_omni_named_rules_single_token/README.md) | v075 | 完成 | 154 個點的 FP32 新規則；9 對嚴配狗的 72 次比較翻轉 7 次，皆近邊界；幾何選點未勝基線。 |
| v077 | [omni_original_seed_utility](v077_20261210_omni_original_seed_utility/README.md) | v074/v076 | 完成 | 原生狗叫／照片各 7/8，共同池化入口各 4/8；人工狗點與原生嚴配為 0/50。 |
| v078 | [dog_probability_audit](v078_20261210_dog_probability_audit/README.md) | v074/v076/v077 | 完成 | 配方 2 自由題 Dog 首 token 59.63%；抽樣回答 436/512 命中狗詞典。 |
| v079 | [reversible_detail_design](v079_20261210_reversible_detail_design/README.md) | v069/v076–078 | 文獻與設計，未執行 | 保留原生位置，可逆縮放區間內的細節，交叉替換動物與臨時規則。 |
| v080 | [native_detail_binding](v080_20261210_native_detail_binding/README.md) | v077/v079 | 完成 | 可逆細節減半，40 段嚴配的正解分差下降 0.365，整體正確率差未確立；1/4 嚴配覆蓋不足。 |
| v081 | [natural_semantic_atlas](v081_20261211_natural_semantic_atlas/README.md) | v064/v068/v071/v080 | 完成 | 1,000組三路；真聲／文字嚴配38對文字高11.18點，預測未勝文字滿分基線；同模態50對零強翻轉。完整向量無損備份可重做分析。 |
| v082 | [natural_counterfactual_audit](v082_20261211_natural_counterfactual_audit/README.md) | v081 | 完成 | 同題換真實事件×正反指派共1,200輸入組合；FP32真聲／文字34對仍嚴配、7個強翻轉；四格文字全過，來源連通不作獨立顯著性推論。 |
| v083 | [confidence_sensitivity](v083_20261211_confidence_sensitivity/README.md) | v081/v082 | 事後CPU敏感度分析完成 | 九種門檻×三比較全報；最嚴FP32文字／TTS20對仍1個強翻轉（pig），真聲跨路覆蓋不足；不是獨立新資料驗證。 |
| v084 | [crossed_rule_examples](v084_20261211_crossed_rule_examples/README.md) | v081–083 | 完成 | 96 個來源；聲音規則讓文字測例優勢從 12.24 降至 5.99 點，排名未反轉；全位置辨識與姓名皆對仍有 2 個明確指派錯誤。 |
| v085 | [matched_rule_position](v085_20261211_matched_rule_position/README.md) | v081/v084 | 完成 | 88 個辨識嚴配事件；文字規則下真聲正解在首／末列為 78.31%／98.86%，主要交互作用 +20.27 點 [11.74, 28.60]。 |
| v086 | [context_diagnosis](v086_20261212_context_diagnosis/README.md) | v085 | 完成 | 混合輸入正解首列的 36 次明確錯配，獨立診斷皆認對事件、讀對人名；列號兩選可讀 36/36，原生格式 12/36。 |
| v087 | [neutral_position_bias](v087_20261212_neutral_position_bias/README.md) | v085 | 完成 | 靜音下末列機率 55.55%，選項對齊增加 13.64 點，換真聲增加 60.53 點。 |
| v088 | [four_reviewer_positions](v088_20261212_four_reviewer_positions/README.md) | v085 | 完成 | 四列真聲 318/320，唯二錯誤從首列跳末列；明顯天花板。 |
| v089 | [rule_target_distance](v089_20261212_rule_target_distance/README.md) | v085 | 完成 | 14 段新來源；位置填充尺度相同，但列間填充使文字目標末列 0/28。純距離未識別。 |
| v090 | [paraphrased_rule_keys](v090_20261212_paraphrased_rule_keys/README.md) | v085 | 完成 | 改寫兩路辨識控制全過；文字／真聲差異未因改寫消失。 |
| v091 | [split_event_reviewer](v091_20261212_split_event_reviewer/README.md) | v085/v086 | 完成 | 合成兩張表後，真聲事件表與姓名表末列優勢各 9.09、13.64 點。 |
| v092 | [explicit_event_bridge](v092_20261212_explicit_event_bridge/README.md) | v086/v087 | 完成 | 中性旁註已抬升首列，正確旁註額外優勢不確定；矛盾旁註首／末正確率 2.27%／55.68%。 |
| v093 | [name_option_factorial](v093_20261212_name_option_factorial/README.md) | v085/v086/v087 | 完成 | 只換答案選項順序，David/Ben 原首末差 20.55 點降至 0，Kate/Steve 的相反列法出現 38.16 點。 |
| v094 | [held_pair_bias_model](v094_20261212_held_pair_bias_model/README.md) | v093 | CPU 分析完成 | 留整對類別，加入事件及提示因子的交互作用後，三組名字的 logit 預測誤差均下降。 |
| v095 | [sound_rule_name_cross](v095_20261212_sound_rule_name_cross/README.md) | v085/v093 | 完成 | Steve or Kate 在文字／聲音規則皆約 38 點；六配置平均文字超出真聲的列差 5.18 點 [−0.44, 10.20]。 |
| v096 | [spoken_instruction_controls](v096_20261212_spoken_instruction_controls/README.md) | v085/v093/v095 | 完成 | 兩種 TTS 聲線均 22/22 正確執行指定人名。 |
| v097 | [spoken_target_recognition](v097_20261212_spoken_target_recognition/README.md) | v085/v093/v095 | 完成 | 口語辨識題 264/264，62 次首選大小寫與格式要求不同。 |
| v098 | [text_rules_text_target](v098_20261212_text_rules_text_target/README.md) | v085/v093/v095 | 完成 | 744 次作答已核對。 |
| v099 | [text_rules_sound_target](v099_20261212_text_rules_sound_target/README.md) | v085/v093/v095 | 完成 | 744 次作答已核對。 |
| v100 | [text_rules_tts_target](v100_20261212_text_rules_tts_target/README.md) | v085/v093/v095 | 完成 | 744 次作答已核對。 |
| v101 | [sound_rules_text_target](v101_20261212_sound_rules_text_target/README.md) | v085/v093/v095 | 完成 | 744 次作答已核對。 |
| v102 | [sound_rules_sound_target](v102_20261212_sound_rules_sound_target/README.md) | v085/v093/v095 | 完成 | 744 次作答已核對。 |
| v103 | [sound_rules_tts_target](v103_20261212_sound_rules_tts_target/README.md) | v085/v093/v095 | 完成 | 744 次作答已核對。 |
| v104 | [tts_rules_text_target](v104_20261212_tts_rules_text_target/README.md) | v085/v093/v095 | 完成 | 744 次作答已核對。 |
| v105 | [tts_rules_sound_target](v105_20261212_tts_rules_sound_target/README.md) | v085/v093/v095 | 完成 | 744 次作答已核對。 |
| v106 | [tts_rules_tts_target](v106_20261212_tts_rules_tts_target/README.md) | v085/v093/v095 | 完成 | 744 次作答已核對。 |
| v107 | [question_before_target](v107_20261212_question_before_target/README.md) | v085/v093/v095 | 完成 | 176 次作答已核對。 |
| v108 | [question_before_rules](v108_20261212_question_before_rules/README.md) | v085/v093/v095 | 完成 | 176 次作答已核對。 |
| v109 | [spoken_answer_options](v109_20261212_spoken_answer_options/README.md) | v085/v093/v095 | 完成 | 352 次作答已核對。 |
| v110 | [silent_question_span](v110_20261212_silent_question_span/README.md) | v085/v093/v095 | 完成 | 176 次作答已核對。 |
| v111 | [spoken_question_alias_rules](v111_20261212_spoken_question_alias_rules/README.md) | v085/v093/v095 | 完成 | 176 次作答已核對。 |
| v112 | [spoken_counterfactual_query](v112_20261212_spoken_counterfactual_query/README.md) | v085/v093/v095 | 完成 | 問另一類的指派，真聲打字／語音問 56.82%／39.77%，文字目標兩者 84.09%。 |
| v113 | [spoken_full_rule_table](v113_20261212_spoken_full_rule_table/README.md) | v085/v093/v095 | 完成 | 逐字朗讀規則表，六格各 44 次均正確。樣本及難度限制比較。 |
| v114 | [spoken_symbolic_outputs](v114_20261212_spoken_symbolic_outputs/README.md) | v085/v093/v095 | 完成 | 176 次作答已核對。 |
| v115 | [spoken_composed_rules](v115_20261212_spoken_composed_rules/README.md) | v085/v093/v095 | 分詞失敗 | Iris、Helen 為多 token，改 v117。 |
| v116 | [broad_spoken_question_replication](v116_20261212_broad_spoken_question_replication/README.md) | v098/v099 | 完成 | 220 段新來源；文字目標優勢打字 3.30 點，兩 TTS 聲線 4.15／2.78 點。 |
| v117 | [spoken_composition_single_tokens](v117_20261212_spoken_composition_single_tokens/README.md) | v115 | 完成 | 修正單 token 姓名後完成兩步題；純文字 65.91%。 |
| v118 | [spoken_question_on_position_failures](v118_20261212_spoken_question_on_position_failures/README.md) | v093/v099 | 完成 | 含人名選項的同稿語音問句，兩聲線對首列的影響隨姓名組而變。 |
| v119 | [qwen2_audio_rule_transfer](v119_20261212_qwen2_audio_rule_transfer/README.md) | v097–100/v109/v112 | 依使用者要求暫停 | 7B 三路直查、反問及前言交叉。 |
| v120 | [omni_instruction_control](v120_20261212_omni_instruction_control/README.md) | v112/v119 | 依使用者要求暫停 | 3B 補齊同題前言及 TTS 對照。 |
| v121 | [shift_table_error_analysis](v121_20261212_shift_table_error_analysis/README.md) | v112/v116/v119 | 完成 | 220 段、7,480 次。高辨識真聲多錯事件而保留班別，換列常留物理首列。 |

| v122 | [intro_and_query](v122_20261212_intro_and_query/README.md) | v112/v119–121 | 完成 | 13,200 次。Omni 真聲反問落差在中性前言重現，7B 連真聲正問也弱。 |
| v123 | [event_word_reinsertion](v123_20261212_event_word_reinsertion/README.md) | v121 | 完成 | 6,208 次回填。自產描述將事件列從 48.6% 提高到 81.7%。 |
| v124 | [recording_retest](v124_20261212_recording_retest/README.md) | v121 | 完成 | 6,208 次。同類錄音的跨表分差 r=0.43，首 token 正確率排序較弱。 |

| v125 | [in_table_recognition](v125_20261212_in_table_recognition/README.md) | v121/v123 | 完成 | 5,280 次。A/B 讀列連文字也掉到約 73%，續以自由命名診斷。 |
| v126 | [omni_shift_table](v126_20261212_omni_shift_table/README.md) | v121/v122 | 完成 | 7,480 次。Omni 主要錯事件對班別，偏末列。7B 偏首列。 |

| v127 | [in_table_free_naming](v127_20261212_in_table_free_naming/README.md) | v121/v125 | 完成 | 1,980 則。同一前綴下，真聲人名錯答中 89% 仍可正確命名事件。 |

| v128 | [predict_sound_answers](v128_20261212_predict_sound_answers/README.md) | v121/v126 | 完成（CPU 重分析） | 留一事件對，辨識與靜音混合改善 Omni 的整體分布預測；7B 近乎單用靜音。 |

| v129 | [sound_rule_transfer](v129_20261212_sound_rule_transfer/README.md) | v121/v124/v126/v128 | 完成 | 新表下的正問、反問、兩步。 |
| v130 | [same_caption_intervention](v130_20261212_same_caption_intervention/README.md) | v123/v124/v129 | 完成 | 17,072 次；描述改善直查，相同描述縮小同類錄音分歧。 |
| v131 | [prequestion_audio_selection](v131_20261212_prequestion_audio_selection/README.md) | v081/v126/v128/v129 | 完成 | 用題前向量挑同類錄音。 |
| v132 | [silence_evidence_transfer](v132_20261212_silence_evidence_transfer/README.md) | v128/v129 | 完成 | 靜音偏好與固定聲音增益的跨操作預測。 |
| v133 | [probe_transfer_selection](v133_20261212_probe_transfer_selection/README.md) | v081/v126/v129/v131 | 完成 | 舊查表診斷能否預測新題。 |
| v134 | [alias_grounding_and_carrier](v134_20261212_alias_grounding_and_carrier/README.md) | v126/v129/v130 | 完成 | 自選代號 66/66，直查姓名 90.2%，TTS 91.7%，真聲 82.2%。 |
| v135 | [concept_geometry_selection](v135_20261212_concept_geometry_selection/README.md) | v081/v129/v131/v133 | 完成 | 概念典型性與文字方向檢驗。 |
| v136 | [explicit_rule_transfer](v136_20261212_explicit_rule_transfer/README.md) | v129/v132 | 完成 | 明示換列仍失敗，不能將反問失敗歸於音訊。 |
| v137 | [operation_specific_ranking](v137_20261212_operation_specific_ranking/README.md) | v129/v131/v133/v136 | 完成 | 無達門檻的同事件強反轉；直查與兩步共享錄音排序。 |
| v138 | [recognition_under_conflict](v138_20261212_recognition_under_conflict/README.md) | v126/v129/v131/v132 | 完成 | 矛盾提示削弱辨識，抗干擾排序未增加預測力。 |
| v139 | [learn_use_from_other_recordings](v139_20261212_learn_use_from_other_recordings/README.md) | v081/v129/v131/v135 | 完成 | 用其他原始來源學排序器。 |

| v140 | [high_confidence_audio_examples](v140_20261212_high_confidence_audio_examples/README.md) | v126/v129/v133 | 完成 | 545 對嚴配錄音，事件分差排序 71.6%，選錄音姓名正答 +1.67 點。 |

| v141 | [cross_model_audio_margin](v141_20261212_cross_model_audio_margin/README.md) | v121/v124/v126/v129 | 完成 | 7B 推理增益不能預測 Omni 的錄音排序，辨識信心可部分轉移。 |

| v142 | [predeclared_negation_controls](v142_20261212_predeclared_negation_controls/README.md) | v129/v132/v136 | 完成 | 反問三路近 0%；把相同反向映射寫成條件句後三路近 100%。 |
| v143 | [prediction_increment_audit](v143_20261212_prediction_increment_audit/README.md) | v131/v133/v140 | 完成 | 八題額外診斷的姓名收益未明確勝過辨識基線。 |

| v144 | [same_name_same_model](v144_20261212_same_name_same_model/README.md) | v081/v129/v130/v140 | 完成 | 184 對逐字同名兼辨識嚴配，11 對在兩套表皆有一方勝出。 |

| v145 | [operator_aware_probability](v145_20261212_operator_aware_probability/README.md) | v128/v129/v132/v136/v142 | 完成 | 用文字量同題操作，固定增益可預測反問錯答。 |
| v146 | [reverse_error_attribution](v146_20261212_reverse_error_attribution/README.md) | v129/v136/v142/v145 | 完成 | 反問喪失反轉，但多數答成同題正問的答案。 |
| v147 | [unseen_recording_replication](v147_20261212_unseen_recording_replication/README.md) | v081/v129/v133/v140/v142–144 | 完成 | 176 個隔離來源，嚴配直查排序 75.3%，姓名正答可提高約 2 點。 |

| v148 | [choose_audio_or_caption](v148_20261212_choose_audio_or_caption/README.md) | v121/v123/v130/v140 | 完成 | 逐段選原音或自產描述未勝永遠用自產描述。 |

| v149 | [reverse_prompt_clarity](v149_20261212_reverse_prompt_clarity/README.md) | v142/v146 | 完成 | 固定原表改三種反問，文字最高 9.7%，真聲最高 28.4%。 |

| v150 | [seven_b_rule_format](v150_20261212_seven_b_rule_format/README.md) | v121/v126/v147 | 完成 | 真聲 46.0% → 67.2%，文字 74.9% → 100%，音訊落差仍在。 |
| v151 | [rule_format_controls](v151_20261212_rule_format_controls/README.md) | v147/v150 | 完成 | 規則前置對兩模型方向相反；單欄與條件句效果可分開。 |

| v152 | [full_shift_fair_comparison](v152_20261212_full_shift_fair_comparison/README.md) | v147/v150/v151 | 完成 | 保留日夜班全部姓名，規則置前時真聲 Omni 84.7% → 96.0%，7B 33.5% → 48.9%。 |

| v153 | [unfamiliar_sound_matching](v153_20261212_unfamiliar_sound_matching/README.md) | v084/v102/v123/v152 | 完成 | 兩模型三段匹配合成原檔均 50%，Omni 跨類真聲初版 52.1%；後續拆題幹。 |
| v154 | [truthful_caption_tradeoff](v154_20261212_truthful_caption_tradeoff/README.md) | v123/v134/v153 | 完成 | 三段音比較數次數的原音基準接近機會水準；轉單段題。 |
| v155 | [copy_matching_controls](v155_20261212_copy_matching_controls/README.md) | v153 | 完成 | Omni 改用精確複本問法，跨類自然聲 12/12、合成 12/24；兩段對照方向相同。 |
| v156 | [single_clip_caption_tradeoff](v156_20261212_single_clip_caption_tradeoff/README.md) | v154/v155 | 完成 | 涵蓋兩項真實標註時單段類別與次數均滿分，但未見可複驗的雙向干擾。 |

| v157 | [copy_task_demonstrations](v157_20261212_copy_task_demonstrations/README.md) | v153/v155 | 完成 | 7B 示範將純文字複本題從 50% 拉至 100%，真聲仍 50%。 |

| v158 | [exact_copy_replication](v158_20261212_exact_copy_replication/README.md) | v153/v155 | 完成 | 留出 68 對；三段精確複本 Omni 合成 50.0%、同類自然聲 88.5%、跨類 97.6%；兩段題重現。 |

| v159 | [description_and_copy](v159_20261212_description_and_copy/README.md) | v153/v155/v158 | 完成 | 真人同人不同詞原檔 100%，不同人同詞 52.5%，同人同詞 50.0%。 |
| v160 | [description_only_matching](v160_20261212_description_only_matching/README.md) | v159 | 完成 | 語音不同人同詞原音排序 88.8%、描述 63.8%；同事件自然聲原音首選 91.7%、描述 67.7%。 |
| v161 | [speech_speaker_rule](v161_20261212_speech_speaker_rule/README.md) | v159 | 完成 | 同詞直接辨人 50%；詞、人衝突時問人仍 86.2% 選同詞。 |

| v162 | [electronic_copy_human_gate](v162_20261213_electronic_copy_human_gate/README.md) | v153/v158/v159/v160 | 完成 | 新電子聲原檔 36/72，全部答 A；自然控制 11/12，觸發人測頁。 |
| v163 | [electronic_listening_pilot](v163_20261213_electronic_listening_pilot/README.md) | v162 | 工具完成，人測待收 | 18 對同音檔的離線盲測頁，JSON 匯出。 |

| v164 | [electronic_feature_screen](v164_20261213_electronic_feature_screen/README.md) | v155/v162/v163 | 完成 | 電子音三項單段屬性，僅單聲／四聲過開發門檻（23/24）。 |

| v165 | [electronic_feature_transfer](v165_20261213_electronic_feature_transfer/README.md) | v164/v162/v160 | 完成 | 留出 24 對，直接比 78.1%，提示數聲 63.5%，模型自產屬性記號 95.8%；原音配對排序 97.9%。 |
| v166 | [feature_in_shared_context](v166_20261213_feature_in_shared_context/README.md) | v165 | 未啟動 | v165 原音超過預設 75% 上限，保留同前綴定位設計。 |

| v167 | [crossmodal_source_dependence](v167_20261213_crossmodal_source_dependence/README.md) | v123/v159/v165 | 完成 | 四種載體下只換來源 ID。辨詞全對，純文字與來源診斷未過門檻。 |
| v168 | [deduplication_controls](v168_20261213_deduplication_controls/README.md) | v167 | 完成 | 精確文字＋整數規則仍失敗。強報告在末端時，獨立臂兩載體均 0%。 |
| v169 | [decision_profile](v169_20261213_decision_profile/README.md) | v121/v126/v128/v137/v148 | 完成 | 新事件類別上依成本選模態未達門檻。解碼器讀取已知班別後收益為零。 |
| v170 | [boundary_transfer](v170_20261213_boundary_transfer/README.md) | v159/v161/v165 | 完成 | 臨時分類可用，三個房間詞聲來源條件皆 64/64。 |

| v171 | [segmentation_by_question](v171_20261213_segmentation_by_question/README.md) | v019/v159/v169/v170 | 完成 | 逐 PCM 一致的分段近乎打平；裁切辨詞維持，背景主要轉向火聲。 |
| v172 | [segmentation_under_masking](v172_20261213_segmentation_under_masking/README.md) | v171 | 完成 | 新背景、兩個負 SNR，對齊相較偏移 +1.04 點，未達門檻。 |
| v173 | [shared_state_oracle](v173_20261213_shared_state_oracle/README.md) | v170/v167/v169 | 完成 | CPU 枚舉 16 個共同裝置世界，驗證校準與介入範圍均須可見。 |

| v174 | [acoustic_update_transfer](v174_20261213_acoustic_update_transfer/README.md) | v170/v173 | 完成 | 同裝置、更新範圍交叉；兩載體皆 75% 但四格全對為零。 |
| v175 | [deterministic_update_witness](v175_20261213_deterministic_update_witness/README.md) | v174 | 完成 | 補齊規則與無校準對照，固定保留舊值策略仍在。 |

| v176 | [update_component_checks](v176_20261213_update_component_checks/README.md) | v175 | 完成 | 拆問共用關係與明示關係後更新，兩個組件皆未過門檻。 |

| v177 | [audio_alias_transfer](v177_20261213_audio_alias_transfer/README.md) | v081/v130/v176 | 第一階段完成，未擴跑 | Omni-3B 共 4,508 筆、6 段真聲。純文字直接 24/24，選門 35/48。真聲本名與代號直接題未過門檻，總差距集中一組。 |

| v178 | [alias_readout](v178_20261213_alias_readout/README.md) | v177 | 完成，選門未過控制 | 5,952 筆。純文字本名選門 A/B 67.2%、詞答 64.6%。末層升精度消除平手但未救回。 |

| v179 | [alias_conflict](v179_20261213_alias_conflict/README.md) | v177/v178 | 完成 | 1,920 筆。公開字典代號寫衝突規則，問代號 33/48、問本名 3/48、真聲 9/48。全匿名兩種世界輸入重合。 |

| v180 | [update_retest](v180_20261213_update_retest/README.md) | v081/v124/v129/v137/v179 | 完成 | 4,890 筆。154 段同類內規則反應 r=.739，控制後 .526，衝突正確率 r=−.020。文字幼獸名僅 3/24 兩邊皆對。 |

| v181 | [tie_supervision](v181_20261213_tie_supervision/README.md) | v164/v165/v180 | 文獻與設計草案，未執行 | 比較完全同音與單一屬性平手訓練，檢驗未見聲音的方向排序及跨問題抗干擾能力。 |

| v182 | [identical_speech](v182_20261213_identical_speech/README.md) | v181 | 完成可行性試驗 | 相同真人語音向量在不同位置仍有 LoRA 梯度，訓練 loss 接近均勻最小值。單軸換序排序音高 79.7→71.9%，快慢 70.3→65.6%，未見遷移改善。 |

| v183 | [wording_cross](v183_20261213_wording_cross/README.md) | v180 | 完成 | 純文字 1,920 筆。只換規則行，幼獸舊組 3→18/24、新組 10→19/24。叫聲天花板。 |

| v184 | [rule_syntax](v184_20261213_rule_syntax/README.md) | v180/v183 | 完成 | 1,728 筆。The + is 主比較未過門檻。is called 次比較真聲 55→103/192，文字 3→18/24 及 10→19/24。 |

| v185 | [question_states](v185_20261213_question_states/README.md) | v180/v183/v184 | 完成 | 1,920 筆。24 層同類內預測問句排名 47.2%，未過。探索性 32 層共用文字方向下兩格式投影對調 4 與 80/192。 |

| v186 | [tts_speaker_screen](v186_20261214_tts_speaker_screen/README.md) | v159/v161 | 完成 A 的辨人前測 | 兩模型共 768 題。跨句換聲線兩題皆對，Omni 18/96、Qwen2-Audio 2/96。Omni 分差 69/96 往正確方向移。 |

| v187 | [speaker_readout](v187_20261214_speaker_readout/README.md) | v186 | 完成探索性診斷 | Omni 投影音訊向量跨句近鄰 22/24，直接 Yes/No 兩題皆對 34/96，未達辨人前測門檻。 |

| v188 | [pitch_kv_switch](v188_20261214_pitch_kv_switch/README.md) | v182 | 完成 | 18,944 次固定權重介入。保留前 19 層後換反向音訊仍有 102/110 改答，保留前 22 層剩 15/110；同向控制保留正分差。 |

| v189 | [operation_matrix](v189_20261214_operation_matrix/README.md) | v081/v180/v185 | 完成 | 20,580 題。全運算 350 對交叉，限文字過關後 0 對。聲學與辨識預測優於類別均值，入口 PCA 無誤差增益。 |

| v190 | [operation_diagnostics](v190_20261214_operation_diagnostics/README.md) | v189 | 完成 | 2,304 題。真聲反向 17.7%、單問另一事件 84.9%、交叉規則 78.6%。兩步明示中間顏色 69.3→100%。 |

| v191 | [order_independent](v191_20261214_order_independent/README.md) | v189 | 完成 | 13,910 題。新真聲組合減直查分差 r=.913、正確率差 .443、交叉 0/72。題本 B 文字兩步 74.0%。 |

| v192 | [transfer_prediction](v192_20261214_transfer_prediction/README.md) | v081/v189/v191 | 完成 | 48 段新音的組合相對直查分差排序為 66.7%，加入口 72.2%，差值區間跨零。 |

| v193 | [composition_control](v193_20261214_composition_control/README.md) | v190/v191 | 完成 | 11,904 題。共用答案後真聲直查 96.9%、兩步 82.1%，文字 100%／94.3%，雙向翻轉 0/72。 |

| v194 | [pitch_kv_windows](v194_20261214_pitch_kv_windows/README.md) | v188 | 完成 | 4,608 筆。等寬早／中／晚各五層改答 6／93／1 次（各 110）。中段同向保留正分差，只有 K 或 V 未穩定翻向 Y。 |

| v195 | [question_patch](v195_20261214_question_patch/README.md) | v185/v193 | 完成 | 9,216 筆。32 層問句末尾單一 token 替換不改答，真聲單步供體兩臂均 0。 |

| v196 | [pitch_kv_holdout](v196_20261214_pitch_kv_holdout/README.md) | v194 | 完成留出複驗 | 32 位新說話者及 up/down；固定早／中／晚各五層改答 4／42／3 次（各 54）。同向中段保留正分差，通過事前判準。 |

| v197 | [question_span](v197_20261214_question_span/README.md) | v195 | 完成 | 8,064 筆。32 層整段問句 0/136、0/142，作答位置 136/136、141/142；末層重現供體。 |

| v198 | [rule_attention_edges](v198_20261214_rule_attention_edges/README.md) | v193/v197 | 完成 | 2,688 筆。真聲遮問句 85.4→56.8%，遮第二步 →50%，單遮第一步無損。 |

| v199 | [first_rule_paths](v199_20261214_first_rule_paths/README.md) | v198 | 完成 | 4,608 筆。真聲切第一步→第二表或目標由 85.4% 降至 50.5%／53.6%，只切到答案無損。 |

| v200 | [rule_path_restoration](v200_20261214_rule_path_restoration/README.md) | v193/v199 | 完成 | 3,840 筆。新錄音只開單路徑約 50%，重開第一步到第二表與目標補回 87.5%。 |

| v201 | 改編號後保留原始試跑紀錄 | v193/v199/v200 | 已移至 v202 | 與音高工作撞號，兩條正式目錄使用 v202、v203。 |

| v202 | [table_order_counterexample](v202_20261214_table_order_counterexample/README.md) | v193/v199/v200 | 完成 | 17,280 題。反表序真聲兩步 82.1→70.2%，第一／二映射皆對 40.8%／49.7%。 |

| v203 | [pitch_query_routes](v203_20261214_pitch_query_routes/README.md) | v188/v194/v196 | 完成 | 3,072 筆。中段只讓最後位置讀反向音訊改答 2/110；只開音訊後非最後文字位置 97/110，分差反向。 |

| v204 | [pitch_query_polarity](v204_20261214_pitch_query_polarity/README.md) | v194/v196 | 完成 | 960 筆。higher／lower 音訊 K/V 逐位相同，higher 新語音改答 37/44，lower 基線 14/24 與 12/24 未過。 |

| v205 | [pitch_text_spans](v205_20261214_pitch_text_spans/README.md) | v203 | 完成 | 4,608 筆，整段 97/110 改答，單開問句 46、映射 27；停掉問句讀取後平均分差轉回 X。 |

| v206 | [pitch_span_holdout](v206_20261214_pitch_span_holdout/README.md) | v196/v203/v205 | 完成 | 1,792 筆。留出問句＋映射改答 43/54；兩組同為 21 query 的對照 19/54、24/54，通過預設配對判準。 |

| v207 | [pitch_span_order](v207_20261214_pitch_span_order/README.md) | v204/v205/v206 | 完成 | 1,728 筆。等長對調後問句＋映射改答 27/34、23/26，兩個布局都強於等長的問句＋作答指示。 |

| v208 | [pitch_worlds_pilot](v208_20261214_pitch_worlds_pilot/README.md) | v206/v207 | 完成先導 | 12 位真人語音，96 個衝突排列封存預測 RMSE .069，較強單臂 .112；選項吻合 92/96 對 91/96。 |

| v209 | [pitch_worlds_holdout](v209_20261214_pitch_worlds_holdout/README.md) | v208 | 完成留出驗證 | 32 位未用於先導的說話者。1,024 個衝突排列封存預測的 RMSE .0409，較強單路 .0806；首選吻合 987 對 963。固定一側而加強對側的 256 個配置中有 64 個合成方向翻轉。 |

| v210 | [pitch_anchor_audit](v210_20261214_pitch_anchor_audit/README.md) | v209 | 完成事後分析 | 16 種非中性基準均支持加法預測，RMSE .0382–.0561，首選 95.7–97.8%。 |

| v211 | [pitch_answer_state](v211_20261214_pitch_answer_state/README.md) | v203/v206 | 完成 | 前方文字介入第 27 層起出現較強反向讀出；乾淨反向末尾狀態在第 23 與 28 層移植分別改答 3/110、108/110。 |

| v212 | [pitch_text_handoff](v212_20261214_pitch_text_handoff/README.md) | v203/v211 | 完成留出驗證 | 32 位新說話者。正常 43/54 改答；替換第 24–27 層讀取的前文 K/V 後 3/54。28–31、32–35 為 42/54、41/54。 |

| v213 | [pitch_text_window_rescue](v213_20261214_pitch_text_window_rescue/README.md) | v212 | 完成留出驗證 | 正常 43/54；改讀原版 24–27 層降至 3/54，只恢復這四層回到 42/54。只恢復第 27 層為 35/54。 |

| v214 | [sentence_handoff](v214_20261214_sentence_handoff/README.md) | v209/v213 | 完成 | 真人短句 44/48 改答，關掉 26–27 降到 1/48，只開回這兩層 44/48 |

| v215 | [rate_handoff](v215_20261214_rate_handoff/README.md) | v182/v213 | 完成 | 語速 36/42 改答，原版前文替換 26–27 層後 0/42，只開回這兩層 33/42 |

| v216 | [head_screen](v216_20261214_head_screen/README.md) | v213 | 完成開發篩查 | 開發選定 (26,0)、(27,1)、(26,5)、(27,7)，由 v217 驗證 |

| v217 | [head_validation](v217_20261214_head_validation/README.md) | v216 | 完成 | 54 個留出雙對排列，只恢復入選四頭 31，匹配四頭 2；移除入選四頭降至 14 |

| v218 | [feature_selection](v218_20261214_feature_selection/README.md) | v215 | 完成 | 音高反轉比語速反轉多 .2059 有向分差，僅開 26–27 仍有 .2104。語速乾淨 19/32，診斷性呈相反方向。 |

| v219 | [disagreeing_features](v219_20261214_disagreeing_features/README.md) | v209/v218 | 完成 | 音高題的雙屬性衝突 241/256 對 228/256；加法 RMSE .0409 對較強單路 .0857。 |

| v220 | [head_transfer](v220_20261214_head_transfer/README.md) | v214/v215/v217 | 完成 | 固定同四頭恢復語速 24/42、短句音高 24/48，低分匹配頭為 2/42、0/48。 |

| v221 | [numeric_answer_tokens](v221_20261214_numeric_answer_tokens/README.md) | v220 | 完成 | 1/2 乾淨兩方向 24/32、23/32。同四頭恢復 23/38，低分配對 0/38。 |

| v222 | [head_feature_selection](v222_20261214_head_feature_selection/README.md) | v217/v218 | 完成 | 四個入選頭恢復音高全頭選擇性分差的 66%；優於四組等量同層隨機對照。 |

| v223 | [mapping_before_question](v223_20261214_mapping_before_question/README.md) | v219 | 完成 | 音高乾淨 27/32 降到 18/32，M 效應 RMS .1736 降到 .0247，加法與較強單路 RMSE 相近。 |

| v224 | [cross_model_pitch_baseline](v224_20261214_cross_model_pitch_baseline/README.md) | v209/v223 | 完成 | 各 256 排列。Qwen2-Audio 128/256、Voxtral 127/256，均未達聲學門檻。 |

| v225 | [audio_flamingo_pitch](v225_20261214_audio_flamingo_pitch/README.md) | v224 | 完成（AF3 更正見 v231） | 雙錄音對照 Qwen2-Audio 43/64、Voxtral 64/64。AF3 原始批次有對齊問題。 |

| v226 | [voxtral_word_routing](v226_20261214_voxtral_word_routing/README.md) | v203/v225 | 完成留出驗證 | Voxtral 逐字稿比對；第 9–13 層只動最後 0/64 改答，只動前文 59/64。 |

| v227 | [qwen_word_routing](v227_20261214_qwen_word_routing/README.md) | v225/v226 | 完成留出驗證 | Qwen2-Audio 9–13 層，只換前文改答 19/22，只換最後位置 0/22。 |

| v228 | [single_audio_word_routing](v228_20261214_single_audio_word_routing/README.md) | v225/v227 | 完成 | 單錄音前文換音訊，Qwen2-Audio 54/62、Voxtral 38/64 改答，最後位置均零。AF3 批次對齊後續於 v230 更正。 |

| v229 | [af3_transcript_routing](v229_20261214_af3_transcript_routing/README.md) | v228 | 完成診斷 | AF3 原生轉寫的批次結果出現對齊問題，不用於機制推論。 |

| v230 | [af3_isolated_word_routing](v230_20261214_af3_isolated_word_routing/README.md) | v228 | 完成留出驗證 | 逐筆音訊編碼後 AF3 單錄音乾淨 64/64；14–18 層只動前文 51/64、只動最後位置 0/64。 |

| v231 | [af3_isolated_baseline](v231_20261214_af3_isolated_baseline/README.md) | v225 | 完成更正 | AF3 逐字稿正控制 62/64，音高 136/256；標準分差正方向 20/32、18/32，未過門檻。 |

| v232 | [omni_matched_word_routing](v232_20261214_omni_matched_word_routing/README.md) | v228/v230 | 完成 | 同題 Omni 仍選中 19–23 層；末尾直接 0/64、前文 19/64 改答。 |

| v233 | [cross_model_handoff](v233_20261214_cross_model_handoff/README.md) | v228/v230/v232 | 完成 | Omni、Voxtral、Qwen2-Audio、AF3 的四層恢復比分別 92.7%、89.3%、52.8%、70.3%。 |

| v234 | [cross_model_head_handoff](v234_20261214_cross_model_head_handoff/README.md) | v233 | 完成 | 四模型入選四頭均勝同層隨機頭；恢復 26–72% 完整分差。Omni 的音高與詞句四頭重疊兩頭。 |

| v235 | [cross_model_lexical_composition](v235_20261214_cross_model_lexical_composition/README.md) | v233/v219 | 完成 | 四模型詞句原提示均由 M 主導。加法未穩定優於單路；Voxtral、AF3 的較強單路誤差更低。 |

| v236 | [voxtral_qm_prompt_order](v236_20261214_voxtral_qm_prompt_order/README.md) | v235 | 完成 | 逐字稿移入問句後主要效應由 M 換成 Q；倒序後乾淨 31/64，分差優勢與答題能力分離。 |

| v237 | [qm_handoff_routes](v237_20261214_qm_handoff_routes/README.md) | v233/v235 | 完成 | 只開回含逐字稿的 M，恢復 Voxtral 91.1%、AF3 72.7% 的整窗分差；Q 接近零。 |

| v238 | [candidate_mapping_factorial](v238_20261214_candidate_mapping_factorial/README.md) | v236 | 完成 | Voxtral 交換候選後，問句先 16/16 隨規則反轉，規則先 0/16 且 16/16 都偏第一候選。 |

| v239 | [acoustic_rule_controls](v239_20261214_acoustic_rule_controls/README.md) | v238 | 完成 | 直接辨識 63/64；輸入逐字稿時問句先 128/128、規則先 69/128。規則查詢有格式混淆。 |

| v240 | [new_speaker_rule_order](v240_20261214_new_speaker_rule_order/README.md) | v238/v239 | 完成 | 新的 32 位同聲線題中，四模型規則先均 0/32，原句問句先 Voxtral 和 Omni 32/32。 |

| v241 | [rule_reminder](v241_20261214_rule_reminder/README.md) | v238 | 完成 | 規則置前，末尾重複規則 83/128、等長無關句 62/128；雙候選規則方向未完全恢復。 |

| v242 | [rule_retrieval](v242_20261214_rule_retrieval/README.md) | v239/v241 | 完成 | 改用字母與自然順位查詢，規則仍未能穩定獨立提取。 |

| v243 | [rule_causal_readout](v243_20261214_rule_causal_readout/README.md) | v241 | 完成 | 無關錄音供體的末尾規則有部分因果效應，L14–17 追回約 90% 的全層規則效應。 |

| v244 | [candidate_audio_conflict](v244_20261214_candidate_audio_conflict/README.md) | v235/v238 | 完成 | 加法 RMSE .205/.291，兩種順序皆優於單路；規則錯向時仍可加。 |

| v245 | [candidate_evidence_strength](v245_20261214_candidate_evidence_strength/README.md) | v244 | 完成 | 三種提示整體加法 RMSE 均較低，強度增加時絕對殘差和相對單路優勢同時增加。 |

| v246 | [normalized_head_handoff](v246_20261214_normalized_head_handoff/README.md) | v234/v237 | 完成 | 補齊 Q/M；同比例頭數比較；Voxtral 原四顆聲學頭追回 83% 全層規則效應。 |

| v247 | [omni7b_checks](v247_20261214_omni7b_checks/README.md) | v224/v238 | 完成 | Omni-7B 詞句順序效應重現，詞句交棒恢復 63.2%；原生音高未過門檻。 |

| v248 | [four_way_rule](v248_20261214_four_way_rule/README.md) | v240/v247 | 完成 | 四選一的指定字母優勢在兩 Omni 音訊先導通過，持續答錯的子集效果偏弱。 |

| v249 | [four_way_holdout](v249_20261214_four_way_holdout/README.md) | v248 | 完成 | 五模型四選一驗證，AF3 及 Omni-3B 有全組維持預設答案但指定字母領先的條件。 |

| v250 | [rule_logit_amplification](v250_20261214_rule_logit_amplification/README.md) | v248/v249 | 完成 | 部分中性模板下增強規則能改善重映射，效果受模板與原映射退步影響。 |

| v251 | [acoustic_strength](v251_20261214_acoustic_strength/README.md) | v248/v249 | 完成 | 輕噪音無明確增益，重噪音使兩模型重映射下降，直接辨識近天花板。 |
| v252 | [rule_head_amplification](v252_20261214_rule_head_amplification/README.md) | v234/v249 | 完成 | L27 預選聲學頭在兩種提示改善重映射，跨錄音遷移弱，原映射不變。 |
| v253 | [answer_label_order](v253_20261214_answer_label_order/README.md) | v249 | 完成 | 同一 Omni-3B 換成 WXYZ 後，重映射 15→422/1,368，普通映射 152→149/152。 |

| v254 | [double_centering](v254_20261215_double_centering/README.md) | v249/v253 | 完成 | 重現校正增益。Omni-3B 改寫 ABCD 15→981/1368，嚴格切分 2→438/528。 |

| v255 | [centering_controls](v255_20261215_centering_controls/README.md) | v248/v254 | 完成 | 全排列增益通過錄音及規則打散。先辨識再外部映射在 Omni 語音達 100%。 |

| v256 | [centering_new_speakers](v256_20261215_centering_new_speakers/README.md) | v248/v255 | 完成 | 四個新資料條件重現，Omni-3B 改寫 4→391/480。 |
| v257 | [representation_comparison](v257_20261215_representation_comparison/README.md) | v253/v256 | 完成 | 四套符號原生差距 32.1 個百分點，校正後 4.8；文字也能校正。 |
| v258 | [hidden_interaction](v258_20261215_hidden_interaction/README.md) | v256/v257 | 完成 | L27 後中心化線性探針 427/480，跨符號及跨規則泛化依層而異。 |
| v259 | [interaction_patching](v259_20261215_interaction_patching/README.md) | v258 | 完成 | L27 同題向量增補 4→31/480，移除為 0/480，等長控制較弱。 |
| v260 | [cross_symbol_interaction](v260_20261215_cross_symbol_interaction/README.md) | v257/v259 | 完成 | 跨符號同錄音 29/480，錯規則 27/480，對齊規則的相對分差可測。 |

| v261 | [native_text_handoff](v261_20261215_native_text_handoff/README.md) | v214 | 完成 | 正常反向供體只換 L26–27 前文改答 46/48，相鄰窗 0/48 與 1/48。 |
| v262 | [handoff_timing](v262_20261215_handoff_timing/README.md) | v214/v261 | 完成 | 6 個有效注入窗最佳讀取皆 L26–27。L16–20 與 L21–25 互不重疊。 |
| v263 | [handoff_qkv](v263_20261215_handoff_qkv/README.md) | v214/v261 | 完成 | 固定 X Q 時，L26–27 只換 K .199、只換 V .021。自然更新 Q 時只換 V .121。 |
| v264 | [pitch_recomparison](v264_20261215_pitch_recomparison/README.md) | v209/v214 | 完成診斷 | 直接錄音換入效應 +.1393；短文字段替換最佳 +.0066，嚴格正控制只有 6/32。 |
| v265 | [native_path_redundancy](v265_20261215_native_path_redundancy/README.md) | v203/v214/v261 | 完成 | 原生只關 L26–27 前文分差 +.171→+.008。全關前文讓 A/B 格式消失。 |
| v266 | [full_text_recomparison](v266_20261215_full_text_recomparison/README.md) | v264/v214 | 完成診斷 | 固定供體第一段，只更換舊比較對象就使完整前文移植分差改 .0874。 |
| v267 | [native_lexical_handoff](v267_20261215_native_lexical_handoff/README.md) | v233/v261 | 完成 | 四模型正常供體文字在既定四層改答 31–64 題，恢復全層位移的 50–91%。 |
| v268 | [native_pitch_new_speakers](v268_20261215_native_pitch_new_speakers/README.md) | v261 | 完成留出複驗 | 新說話者上 L26–27 改答 50/53，相鄰等寬各 2/53；全層 52/53。 |
| v269 | [query_update_between_layers](v269_20261215_query_update_between_layers/README.md) | v263 | 完成 | L26 V 的效果依賴 L27 Q 更新；只換 L27 K 也能獨立改答。 |
| v270 | [direct_audio_with_neutral_text](v270_20261215_direct_audio_with_neutral_text/README.md) | v265/v261 | 完成 | 固定近等音高前文仍維持作答格式，直接換音只移動 .0038 分差。 |

| v271 | [cross_model_query_update](v271_20261215_cross_model_query_update/README.md) | v267/v269 | 完成 | 三模型逐字稿均 K-only 強，V 效應對後續 Q 的依賴為 4%／23%／42%，Qwen 約半數 KV 位移在主要窗後。 |
| v272 | [query_update_new_recordings](v272_20261215_query_update_new_recordings/README.md) | v271/v268 | 完成留出複驗 | 預封存少量掃窗三模型命中最佳窗，跨模型 V→Q 配對 2/3，Qwen 的依賴跨到窗外。 |
| v273 | [candidate_key_roles](v273_20261215_candidate_key_roles/README.md) | v246/v267/v271 | 完成 | 固定 W 中候選行 K 恢復 90–98% 前文 K 效應，固定原 Q 仍能改答。 |
| v274 | [knowledge_gain](v274_20261230_knowledge_gain/README.md) | v081/v145/v189/v191 | 完成 | 七種動物、48 條無關知識。每段錄音一個音量可預測未見知識題，同概念內 r=.953；問「這句話是錯的嗎」時正確率倒轉為文字 11.9%、真聲 24.9%。音量解釋 46% 的錄音差異。 |
| v275 | [gain_across_models](v275_20261230_gain_across_models/README.md) | v274 | 完成 | 換四個模型與 56 段新錄音，否定問法都是打字比真聲錯得多。依事前規則 3/3 通過；但 Voxtral 只聽出 27% 的動物，加上事後的辨識門檻後只剩兩個模型，未達三個。 |
| v276 | [turn_the_volume](v276_20261230_turn_the_volume/README.md) | v274/v275 | 完成 | 調小字使一般題 93.2→61.0%、否定題 11.9→26.5%，但在 α .75 與 .5 之間跳變。放大聲音無法提高音量，操作無效。小聲的字比原字更像錄音，仍不如直線公式。 |
| v277 | [words_switch_sounds_fade](v277_20261230_words_switch_sounds_fade/README.md) | v276 | 完成 | 向量內插時字突然切換、錄音漸變（過渡寬度 .047 對 .242），不是 token 數量造成；但含糊打字也常落在中間，主張縮小。事後發現：錄音加雜訊使一般題 80.5→58.0%、否定題 30.2→47.8%。 |
| v278 | [two_kinds_of_traps](v278_20261230_two_kinds_of_traps/README.md) | v274/v275 | 完成，不支持 | 五種新否定寫法與錯誤提示，四個模型只有 Qwen2-Audio、Audio Flamingo 3 同時通過。兩個 Omni 上文字與真聲的差距跨零，依事前規則放棄「聽得越清楚錯越多」的一般說法。v277 的雜訊現象大半是算術。 |
| v279 | [what_stays_after_a_question](v279_20261230_what_stays_after_a_question/README.md) | v203/v248 | 完成 | 兩輪問答，第一題後切斷音訊。四個模型都沒有留下整體印象（問別件事保留率 ≤ .10）；「只留被問的」也未達標。事後發現的「記得男女、忘了內容」已被 v280 否定，原因是兩種指標不對等。 |
| v280 | [voice_without_words](v280_20261230_voice_without_words/README.md) | v279 | 完成，不支持 | 32 位新說話者、三種問法，四個模型都沒通過。男女資訊大多只跟著「What sentence does the speaker say?」這一種問法；句子其實也有微弱資訊。打字描述的同樣現象更強，不是聲音特有。 |
| v281 | [scores_fade_errors_do_not](v281_20261230_scores_fade_errors_do_not/README.md) | v274/v275 | 完成，事後分析 | 「往靜音淡掉」在三個模型解釋 81–85% 的分數，卻只解釋 9–97% 的正確率落差，不能說答錯是因為變淡。線索：聽到牛叫後說「是牛、不是羊」，仍有 11–41% 會同意羊的專屬事實，打字為 2–28%。v282 以事前判準重測，未通過。 |
| v282 | [can_choose_cannot_reject](v282_20261230_can_choose_cannot_reject/README.md) | v281/v275 | 完成，不支持 | 十種新聲音，四個模型都沒通過。聽到比打字更常同意別人的專屬事實（+2 到 +21 點），但二選一也變差 5–10 點，所以不能說「選得對、只是拒絕不了」。事後看到的「只壞在該說不是」在動物資料上沒有重現。 |
| v283 | [new_line_pilots](v283_20261230_new_line_pilots/README.md) | 換主線 | 完成，探索 | 三個小測。「知道是什麼卻不知道有東西」淘汰，方向相反。「聽六次等於聽一次」三個模型都留下，接 v285。「哭聲讓模型對無關的事變悲觀」三個模型都成立，但打字在兩個模型更強，列備案。 |
| v284 | [slower_means_more_words](v284_20261230_slower_means_more_words/README.md) | 換主線、v280 語音 | 完成，淘汰 | 同一句話放慢，問說了幾個字。四個模型都沒過：連打字的句子也數不對。 |
| v285 | [say_it_six_times](v285_20261230_say_it_six_times/README.md) | v283 小測 B | 完成，不支持 | 同一段吵雜的聲音連續放六次，和分開聽六次再投票相比。說話 3/4 過、聲音 1/4，未達標。不同噪音的六次常贏過同噪音的六次，所以模型有用到新資訊，只是在兩個模型裡被「重複本身的壞處」抵消。這條線停止。 |
| v286 | [moved_by_sound_or_by_voice](v286_20261230_moved_by_sound_or_by_voice/README.md) | v283 小測 C | 完成，原猜想不支持 | 猜背景聲會讓模型對無關的事變悲觀、說話的語氣不會。0/4 過：語氣一樣有影響，四個模型的區間都在 0 以上。環境聲的影響用新錄音、新題目在四個模型重現。事後看到「覺得多開心」換算成「多樂觀」的比例，在環境聲與語氣之間接近，尚未驗證。 |
| v287 | [gloom_or_nice_words](v287_20261230_gloom_or_nice_words/README.md) | v286 | 完成，不支持 | 把「哪個比較可能」反過來問成「比較不可能」。只有兩個模型看得懂，而且環境聲、語氣各只有一個真的反過來。連「哪一句比較長」都會跟著錄音心情變，所以 v283、v286 的「變悲觀」至少一部分只是愛選好聽的句子。這條線停止。 |
| v288 | [ask_again_or_play_again](v288_20261230_ask_again_or_play_again/README.md) | v203–v268、v285 | 完成，不支持 | 從「聲音由問題的字接收」推出：聽不清楚時重播沒用、重問才有用。四個模型在說話與聲音上重問都沒有幫助（−.026 到 +.011），重播也沒有，噪音小 3 dB 則是 +.040 到 +.239。無關問題的對照因題目洩漏答案而作廢，不影響結論。這條線停止。 |
| v289 | [does_writing_draw_the_line](v289_20261231_does_writing_draw_the_line/README.md) | 換主線（多 agent 討論） | 完成，不支持 | 猜模型用不到文字沒記下來的聲音差別（好 hǎo／hào 寫法相同）。同樣的錄音只換選項，有效的兩個 Omni 模型上，寫法相同與不同幾乎沒有差距（+.002、+.014）。模型把兩段錄音寫成同一個字時，仍分得出意思（事後，數量少）。國字對注音的訓練不做。 |
| v290 | [single_right_multi_wrong](v290_20261231_single_right_multi_wrong/README.md) | v007、SAKURA | 完成，事前猜想不支持；事後有線索 | Single 答對、寫 CoT 的 Multi 為什麼還會錯。「Multi 題害它聽錯」16 格只過 1 格（Audio Flamingo 3 語言題）。人工讀 90 題答錯的：性別題 45 題有 26 題從頭到尾沒說聽到什麼，8 題說錯。叫它先說聽到什麼，三個模型的性別題進步 .09 到 .16，還缺對照。Audio Flamingo 3 第一份因批次對齊問題作廢，已一次一題重跑。 |
| v291 | [say_what_you_hear_first](v291_20261231_say_what_you_hear_first/README.md) | v290 | 完成，事前判準沒全過 | 300 題新的性別題。「先說男女」在三個模型重現有用（+.10 到 +.17），但同時勝過「先說有幾個選項」的只有兩個模型。沒說出男女時，正確率跟亂猜差不多（.44 到 .62）。答案寫明後，聲音不會干擾。事後線索：Omni 聽得出女聲，先寫下字再推理時，卻因句子裡有 he 而說她是男的（.63、.83）。 |

下一個實驗版本從 v292 開始。版本日期以 Asia/Taipei 為準；版本表示一次可追溯的工作，不保證假說成立。

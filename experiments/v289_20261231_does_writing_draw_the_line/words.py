"""The material. One line per character C with two readings: C, reading 1, reading 2, P (another character, only read as reading 1), Q (another character, only read as reading 2),
then the meanings of C read as 1, C read as 2, P and Q. Meanings never contain C, P, Q or any character that can be read as either syllable (checked by build.py).
'merged' marks characters that are one character in Simplified writing but two in Traditional writing. DEV pairs are used only to choose how the syllable is presented."""
TEST = '''
好 hao3 hao4 郝 耗|令人满意，很棒|热衷，喜爱|一个少见的姓氏|用掉，花费掉
长 chang2 zhang3 尝 掌|距离大，不短|发育，变成大人|用舌头试味道|手心那一面
行 xing2 hang2 形 航|走路|某种职业|东西的外表模样|开船或开飞机
重 zhong4 chong2 众 虫|分量大，不轻|再一次|许多人|蚂蚁、蝴蝶之类的小动物
还 hai2 huan2 孩 环|仍然|把借来的东西送回去|年幼的人|圆圈模样的东西
背 bei4 bei1 被 杯|胸部的反面|用肩膀驮东西|睡觉时盖在身上的东西|喝水的容器
间 jian1 jian4 尖 剑|两样东西当中|隔开，不相连|末端细而锐利|古代的一种兵器
数 shu4 shu3 树 鼠|一、二、三、四之类|逐个点算|有枝有叶的高大植物|猫爱抓的小动物
扇 shan4 shan1 善 山|夏天摇动生风的用具|用手掌打脸|心地好，仁慈|高高隆起的地形
磨 mo2 mo4 魔 墨|来回擦使东西光滑|碾碎粮食的石头工具|妖怪|写毛笔字用的黑色液体
倒 dao3 dao4 岛 盗|由直立变成横躺|把水从容器里倾出来|海里的一块陆地|偷东西
缝 feng2 feng4 逢 凤|用针线连接|窄小的裂口|遇见|传说里的神鸟
处 chu3 chu4 楚 触|惩罚|地方，场所|清晰，明白|碰到，接近
中 zhong1 zhong4 钟 众|两端之间的位置|正好射到目标|报时的器具|许多人
假 jia3 jia4 甲 嫁|不真实|休息不上班的日子|排名第一|女子结婚
冠 guan1 guan4 关 罐|帽子|比赛第一名|合上，闭上|装饮料的金属容器
教 jiao1 jiao4 浇 叫|传授知识|信仰佛或上帝的团体|把水淋在植物上|大声喊
相 xiang1 xiang4 香 象|彼此|人的外貌|气味好闻|长鼻子的大型动物
弹 tan2 dan4 谈 蛋|用手指拨动琴弦|枪炮发射出去的东西|说话，讨论|母鸡生下的圆形食物
降 jiang4 xiang2 酱 祥|落下，变低|认输|浓稠的调味品|吉利
调 tiao2 diao4 条 掉|使配合得均匀合适|更换工作职位|细长的东西|落下，丢失
传 chuan2 zhuan4 船 赚|由一方交给另一方|记录某人一生的文字|水上交通工具|做生意得到利润
朝 chao2 zhao1 潮 招|面对某个方向|早晨|海水涨落|挥手叫人来
曾 ceng2 zeng1 层 增|以前有过|一个常见的姓氏|楼房的一级|变多，加多
干 gan1 gan4 甘 赣|没有水分|做事情|甜|江西的简称|merged
只 zhi1 zhi3 织 纸|计算动物的量词|仅仅|用线做成布|写字画画用的薄片|merged
几 ji1 ji3 鸡 挤|放茶具的小桌子|询问多少|清早打鸣的家禽|很多人紧紧靠在一起|merged
斗 dou3 dou4 抖 豆|量粮食的方形容器|互相打，争胜负|身体颤动|可以磨成浆的圆粒作物|merged
尽 jin3 jin4 紧 近|力求达到最大限度|用光，完了|不松|距离短，不远|merged
曲 qu1 qu3 区 取|弯，不直|歌|城市里划分的一块地方|拿
强 qiang2 jiang4 墙 酱|力量大|固执，不听劝|房屋四面的砖砌部分|浓稠的调味品
盛 sheng4 cheng2 剩 城|兴旺|把饭装进碗里|余下|都市
铺 pu1 pu4 扑 瀑|把东西展开摊平|商店|向前猛冲压上去|从高处落下的水流
应 ying1 ying4 鹰 硬|该当|回答|会抓兔子的猛禽|坚固，不软
正 zheng4 zheng1 证 争|不歪，不斜|农历的第一个月|用来表明身份的文件|抢着要
差 cha4 chai1 岔 拆|不好，不够标准|派人去做事|分开的路口|把整体弄散
兴 xing4 xing1 姓 星|对事物喜爱的情绪|受欢迎，旺盛|家族共用的名字|夜空里发光的小点
载 zai4 zai3 再 宰|用车运送|年|又一次|杀牲口
占 zhan4 zhan1 站 沾|用力量取得|算卦|直立，不坐|因接触而附着上
折 zhe2 she2 哲 蛇|弄断|亏损|有智慧的人|没有脚的爬行动物
没 mei2 mo4 煤 陌|无|人沉到水面以下|可以烧的黑色矿物|生疏，不熟悉
恶 e4 wu4 饿 雾|很坏，凶狠|讨厌，憎恨|肚子空，想吃东西|弥漫在空气里的小水滴
会 hui4 kuai4 绘 筷|能够，懂得怎么做|替公司管账的工作|画图|夹菜用的两根小棍
角 jiao3 jue2 脚 决|牛羊头上长的硬东西|演员扮演的人物|用来走路的身体部位|拿定主意
率 lv4 shuai4 绿 帅|两个数相比的比值|带领队伍|草的颜色|男子英俊
塞 sai1 sai4 腮 赛|把洞堵住|边界上险要的地方|脸颊的两旁|比较高低胜负
系 xi4 ji4 细 寄|大学里的教学单位|打结，扣上|不粗|通过邮局送出去
校 xiao4 jiao4 笑 轿|学生读书的地方|核对并改正|高兴时的表情|古代由人抬着走的坐具
参 can1 shen1 餐 深|加入|一种名贵的补药|饭食|从上到下的距离大
都 dou1 du1 兜 督|全部|大城市|衣服上的口袋|监管
将 jiang1 jiang4 姜 匠|快要|带兵的高级军官|辛辣的调味植物|有手艺的工人
禁 jin4 jin1 近 斤|不准许|忍受得住|距离短，不远|五百克的重量单位
泊 bo2 po1 脖 坡|船靠岸停下|湖|头和身体相连的部位|倾斜的地面
炸 zha4 zha2 诈 闸|爆破|用热油煎熟|欺骗|控制水流的门
纤 xian1 qian4 鲜 欠|细小|拉船用的绳子|食物刚采收，不陈旧|借了钱没有归还
观 guan1 guan4 官 灌|看|道士修行的庙|政府里有职位的人|把水注入
'''
DEV = '''
买 mai3 卖 mai4|拿钱换东西|拿东西换钱
汤 tang1 糖 tang2|煮出来喝的菜汁|吃起来甜的零食
猫 mao1 帽 mao4|爱抓老鼠的宠物|戴在头上的东西
鱼 yu2 雨 yu3|在水里游的动物|从云里落下的水滴
花 hua1 画 hua4|植物上开的漂亮部分|用笔描出来的图
包 bao1 抱 bao4|装东西的袋子|用手臂搂住
灯 deng1 等 deng3|晚上照明的用具|留在原地直到某人来
狗 gou3 口 kou3|会看门的宠物|嘴巴
红 hong2 龙 long2|血的颜色|传说里会飞的神兽
刀 dao1 高 gao1|切菜的工具|个子大，不矮
牛 niu2 刘 liu2|耕田的大动物|一个常见的姓氏
茶 cha2 牙 ya2|用叶子泡的饮料|嘴里咬东西的硬物
'''
def rows():
    out = []
    for l in TEST.strip().splitlines():
        h, *m = l.split('|'); c, x, y, p, q = h.split(); out.append(dict(use='test', c=c, x=x, y=y, p=p, q=q, a=m[0], b=m[1], mp=m[2], mq=m[3], merged=len(m) > 4))
    for l in DEV.strip().splitlines():
        h, a, b = l.split('|'); c, x, q, y = h.split()
        out.append(dict(use='dev', c=c, x=x, y=y, q=q, a=a, mq=b))
    return out

---
title: 后训练的艺术：OPD 家族全谱系图鉴
description: 从 MiniLLM、GKD、DistiLLM 到 MOPD、OPSD，梳理 On-Policy Distillation 如何把大模型后训练从稀疏奖励推进到逐 Token 的密集监督。
date: 2026-06-10
category: 大模型后训练
image: /images/blog/opd-family/06_opd_taxonomy.jpg
---

# 后训练的艺术：OPD 家族全谱系图鉴（从 MiniLLM、GKD 到 MOPD、OPSD 与大厂落地实录）

> **写在前面**：大模型后训练圈子这两年有一个很黑色幽默的现象——两年前大家还在疯狂吹“千亿参数配海量 SFT”，去年开始又集体跪拜“纯 RLVR 涌现慢思考”，结果今年一算 GPU 账单，大厂和创业公司似乎都没了动静
>
> 于是，**OPD（On-Policy Distillation，同策略蒸馏）** 带着它的庞大家族杀了出来——如今从 **MiniLLM / GKD** 到 **DistiLLM**，再到 **MOPD（多教师同策略蒸馏）**、**OPSD（同策略自蒸馏）** 以及 **OPD + RLVR **，OPD家族可谓人丁兴旺。

---

## 一、 为什么SFT 和纯 RLVR不好

在展开 OPD 家族的族谱之前，先花吐槽一下这两个：

* **传统 SFT / 离线蒸馏（Off-Policy KD）：暴露偏差（Exposure Bias）**
  离线蒸馏让 Teacher 把标准答案 rollout 出来，Student 对着做 SFT，其目标函数本质上是最小化**前向 KL 散度（Forward KL）**：
  $$\mathcal{L}_{\text{SFT}}(\theta) = -\mathbb{E}_{y \sim p_{\text{teacher}}(\cdot \mid x)} \left[ \sum_{t=1}^{T} \log \pi_\theta(y_t \mid x, y_{<t}) \right]$$
  注意看期望的下标是 $y \sim p_{\text{teacher}}$：训练时，每一步的条件上文 $y_{<t}$ 永远来自完美的 Teacher；但到了推理阶段，上文变成了 Student 自己生成的 $y_{<t} \sim \pi_\theta$。只要中间手抖错了一个词，后续分布就会发生**协变量偏移（Covariate Shift）**，误差按序列长度 $O(T^2)$ 级联放大，直接滑进 OOD 深渊。

* **纯 RLVR（如 GRPO / PPO）的死穴：信用分配难题（Credit Assignment）+ 强依赖 Verifier**
  RLVR 虽然把采样分布切回了 On-Policy（$y \sim \pi_\theta$），但它的策略梯度长这样：
  $$\nabla_\theta J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \left[ \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) \cdot \hat{A}(x, y) \right]$$
  痛点全在这个 $\hat{A}(x, y)$ 上：因为只有最终结果的二元奖励 $R(x, y) \in \{0, 1\}$（比如 GRPO 里按组归一化 $\hat{A}_i = \frac{R_i - \text{mean}(R)}{\text{std}(R)}$），整条序列的 **4000 个 Token 被迫共享同一个标量 $\hat{A}(x, y)$**。只要最后一步把 $3 \times 7$ 算成 $24$，Verifier 照样给 `Reward = 0`，前面 3998 个写得无比正确的推理 Token 全跟着一起挨罚（梯度方差爆炸）。整条轨迹只换来 **1 bit** 的监督信息，模型根本不知道自己错在哪一行，全靠暴力采样猜盲盒。

![RLVR 稀疏奖励现场](/images/blog/opd-family/01_rlvr_sparse_reward_meme.jpg)
*▲ 配图：RLVR 稀疏奖励现场——写了四千字思维链，最后只换来一个大红叉（致敬《武林外传》风格原创梗图）*

因此，RLVR 离不开 **Verifier**。这就引出了圈内那句经久不衰的暴论——**“多模态是区（bushi）”**。纯文本数学和代码组天天拿着现成的编译器和答案匹配器高喊 RLVR Scaling Law，看隔壁多模态组就像看下水道：*“你们多模态连个像样的通用 Verifier 都写不出来，天天在那边数生成图里有几根手指、给猫狗画框，发篇 SOTA 还得祈祷审稿人千万别把图放大看。”*

![后训练鄙视链现状](/images/blog/opd-family/02_rlvr_vs_multimodal_meme.jpg)
*▲ 配图：后训练鄙视链现状（致敬《武林外传》风格原创梗图）*


---

## 二、 基础 OPD 的核心直觉：把“期末打红叉”改成“逐字批改”

OPD 的思路简单到让人怀疑：

1. **Student 自己On-Policy Rollout**：给一个 Prompt $x$，让 Student 自己从头到尾生成一条轨迹 $y = (y_1, \dots, y_T)$。彻底消灭暴露偏差。
2. **Teacher 并行打分（Dense Token-level Supervision）**：把 Student 刚刚写完的轨迹，直接丢给 Teacher 做一次前向传播（Forward Pass）。注意，**Teacher 不需要自己慢吞吞地自回归生成**，只需要并行算出每个位置 $t$ 的对数概率 $\log p_{\text{teacher}}(y_t \mid x, y_{<t})$。
3. **逆向 KL 纠偏（Reverse KL）**：用 Student 的轨迹去对齐 Teacher 的分布。相比传统 SFT 使用的 Forward KL（Mode-Covering，小模型学不过来双峰分布就会把中间无意义的“山谷”也填满，导致幻觉），Reverse KL 具有 **Mode-Seeking（寻峰）** 特性——小模型脑容量不够，那就死死锁住 Teacher 概率最高的那一条正确路径，绝不在低概率区乱编。

![SFT vs RLVR vs OPD 架构对比](/images/blog/opd-family/03_sft_rlvr_opd_comparison.jpg)
*▲ 图源：SFT、RLVR 与 OPD 三种后训练范式对比示意图*

![OPD 逐字批改手把手教学](/images/blog/opd-family/04_opd_handholding_meme.jpg)
*▲ 配图：OPD 的核心直觉——把期末打红叉升级成每写一个字就手把手纠偏（致敬《武林外传》风格原创梗图）*

![Forward KL vs Reverse KL 分布对比](/images/blog/opd-family/05_forward_vs_reverse_kl.jpg)
*▲ 图源：Forward KL (Mode-Covering) 与 Reverse KL (Mode-Seeking) 概率分布对比*

在现代 RL 化的 OPD 实现里（例如直接套进 GRPO/PPO 框架），甚至不需要写复杂的 Reward Model，直接把每个 Token 的优势函数（Advantage）设成负的逐 Token Reverse KL 项：

$$A_t = \log p_{\text{teacher}}(y_t \mid x, y_{<t}) - \log p_{\text{student}}(y_t \mid x, y_{<t})$$

一条长度为 $N$ 的序列，RLVR 只给 $O(1)$ bit 的反馈，OPD 直接塞进去 $O(N)$ 维的稠密梯度。这相当于把“期末考完只告诉你挂科”，升级成了“每写一个字，顶级私教就在你耳边实时批改”。

---

## 三、 OPD 家族全景图鉴：从初代先驱到 MOPD、OPSD

真正让OPD火起来的，是后续学术界和工业界卷出来的各种变体，这直接把 OPD 扩建成了一整套后训练流水线（“老师我会成为斗圣的”）。先上一张完整的家族演化树：

![OPD 家族演化谱系图](/images/blog/opd-family/06_opd_taxonomy.jpg)
*▲ 图源：根据 MiniLLM (ICLR 2024)、GKD (ICLR 2024)、DistiLLM (ICML 2024) 及现代 OPD / MOPD / OPSD 范式整理重绘*

下面把家族里最重要的几个挨个拉出来盘一遍：

### 1. 初代双雄：MiniLLM 与 GKD（理论奠基期）

* **MiniLLM**（Gu et al., ICLR 2024）：最早把 Reverse KL 和策略梯度（Policy Gradient）系统性地引入大语言模型蒸馏的工作之一，正面硬刚了传统 Forward KL 导致小模型“胡言乱语”的痛点。其核心目标函数是直接最小化**逆向 KL 散度**：
  $$\mathcal{L}_{\text{MiniLLM}}(\theta) = D_{\text{KL}}(\pi_\theta \parallel p_T) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \left[ \sum_{t=1}^{T} \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{p_T(y_t \mid x, y_{<t})} \right]$$
  因为期望里的采样 $y \sim \pi_\theta$ 没法直接反向传播，MiniLLM 用策略梯度（Policy Gradient）来算梯度，相当于把每一句生成都当成一次 RL 交互。

* **GKD（Generalized Knowledge Distillation）**（Agarwal et al., Google DeepMind, ICLR 2024）：正式把 **On-Policy Distillation** 这个概念打响。它不局限于死磕 Reverse KL，而是提出了一个广义散度框架——比如用更平滑的**广义 JS 散度（Generalized JSD）**：
  $$D_{\text{JSD}}^{(\beta)}(p_T \parallel \pi_\theta) = \beta \, D_{\text{KL}}(p_T \parallel m_\beta) + (1 - \beta) \, D_{\text{KL}}(\pi_\theta \parallel m_\beta), \quad m_\beta = \beta p_T + (1-\beta)\pi_\theta$$
  通过调节超参数 $\beta \in (0,1)$，可以在 Forward KL（$\beta \to 1$）和 Reverse KL（$\beta \to 0$）之间丝滑插值，并且支持把 **On-Policy 采样** 和 **Off-Policy 数据** 按比例混着训，甚至能直接和 RLHF 联合优化。

### 2. 效率优化派：DistiLLM 系列（把“太慢太抖”治好了）

* **DistiLLM**（Ko et al., ICML 2024）：MiniLLM 和 GKD 虽然香，但搞过工程的都知道，纯 Reverse KL 梯度方差大、容易训崩（一旦 Teacher 给某个 Student 采样的词打了极低概率，$\log p_T$ 直接炸成负无穷），而且每步都让 Student 自回归 Rollout，训练速度慢得像老牛拉破车。DistiLLM 提出了 **Skew KL（偏斜 KL）** 散度来稳住梯度：
  $$D_{\text{SKL}}^{(\alpha)}(\pi_\theta \parallel p_T) = D_{\text{KL}}\Big(\pi_\theta \;\big\|\; \alpha p_T + (1 - \alpha)\pi_\theta\Big)$$
  由于分母里混入了一部分 Student 自己的分布 $(1-\alpha)\pi_\theta$，彻底封死了 $\log$ 爆炸的后路，梯度方差大幅下降；再配合**自适应的 Off-Policy / On-Policy 混合调度机制**——前期模型太菜时多看点现成数据，稍微上道了再切回 On-Policy 自己练，既省算力又防训崩。

### 3. RL 统一派：现代 OPD（Thinking Machines Lab 范式）

* **现代 RL-native OPD**（以 Thinking Machines Lab 2025 年的技术博客为代表）：彻底撕掉了“蒸馏只是用来压缩小模型”的刻板印象。它把 OPD 直接塞进现代 RL（PPO/GRPO）管线，把 Teacher 的 Logprobs 差值直接当成逐 Token 稠密 Advantage：
  $$\hat{A}_t = \log p_T(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$$
  然后直接套用标准策略梯度更新 $\nabla_\theta J(\theta) = \mathbb{E}_{y \sim \pi_\theta}\left[\sum_{t=1}^T \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) \cdot \hat{A}_t\right]$。实验表明，在领域适配、修复灾难性遗忘、迁移推理能力等场景下，OPD 的算力效率可以**甩开纯 RLVR 一个数量级以上**。

---

### 4. 一：MOPD（Multi-Teacher On-Policy Distillation，多教师同策略蒸馏）

在社区讨论中，MOPD 最核心的含义是 **Multi-Teacher On-Policy Distillation**，即**多教师同策略蒸馏**；偶尔也有人用它指代 Mixed 或 Multimodal OPD，底层逻辑一脉相承。

**它解决了一个让所有大厂后训练组头秃的世纪难题：多专家融合与灾难性遗忘。**

大厂训一个旗舰全能模型，从来不是把所有数据倒进一锅里乱炖的。实际做法往往是：数学组用 RLVR 训出一个数学expert，代码组训出一个算法糕手，多模态组训出一个看图专家（笑死），闲聊组训出一个高情商大师。

问题来了：**怎么把这四五个垂类模型合成一个全能模型？**
- 以前大家搞 **Model Merging（参数平均 / TIES / DARE）**，结果经常是“1 + 1 < 1.5”，一融合就掉点；
- 如果拿所有专家生成的数据做大杂烩 SFT，不仅 Off-Policy 掉点严重，而且数据配比稍微不对就会发生灾难性遗忘——刚把代码刷上去，数学直接退化回小学二年级。

**MOPD 的解法堪称降维打击**：
只养一个 **Generalist Student** $\pi_\theta$，把各个领域的垂类专家请来当 **Specialist Teachers** $\{p_T^{(1)}, p_T^{(2)}, \dots, p_T^{(K)}\}$。训练时，Router $\mathcal{R}(x)$ 根据当前 Prompt $x$ 的类型（数学题、写代码、还是多模态看图），让 Student 自己 On-Policy 写出一条轨迹 $y \sim \pi_\theta(\cdot \mid x)$，然后**只把这条轨迹派发给对应领域的专家 Teacher $k = \mathcal{R}(x)$**，由这位专业对口的老师给出 Token 级 Reverse KL 批改：

$$\mathcal{L}_{\text{MOPD}}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\; y \sim \pi_\theta(\cdot \mid x)} \left[ \sum_{t=1}^{T} \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{p_{T}^{(\mathcal{R}(x))}(y_t \mid x, y_{<t})} \right]$$

写成 RL Advantage 形式就是 $\hat{A}_t = \log p_{T}^{(\mathcal{R}(x))}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$。每个样本只激活对应的专家前向打分，既避免了多教师分布直接平均导致的“四不像”，又因为全程 On-Policy 彻底锁死了灾难性遗忘。

![A型B型O型AB型全都有](/images/blog/opd-family/wulin_all_types.jpg)
*▲ 数学、代码、多模态、闲聊，MOPD 一个 Student 全都有*

![MOPD 多教师同策略蒸馏架构图](/images/blog/opd-family/07_mopd_arch.jpg)
*▲ 图源：根据 Multi-Teacher On-Policy Distillation (MOPD) 架构原理绘制*


而且顺便提一嘴，MOPD 直接把前面被嘲笑的**多模态组**给救活了（疑似）：多模态任务虽然难写通用 Verifier，但只要把家里最大号的闭源/旗舰 VLM 塞进 MOPD ，照样能用稠密的 Token 级信号把小尺寸多模态模型训上去。

---

### 5. 二：OPSD（On-Policy Self-Distillation，同策略自蒸馏）

讲完 MOPD，另一个变体就是 **OPSD（On-Policy Self-Distillation，同策略自蒸馏，有时也与 Context Distillation / SDFT 一并讨论）**。

问题来了：**如果我手里这个模型已经是最强的旗舰了，根本找不到更大的 Teacher，怎么玩 OPD？**

OPSD 给出的答案是：**左脚踩右脚**

怎么做？靠**信息差（Privileged Context，特权上下文 $c$）**！
- **Student（考场上的自己）**：只能看到原始题目 $x$，老老实实自己 On-Policy 写出一条推理轨迹 $y \sim \pi_\theta(\cdot \mid x)$。
- **Teacher（开卷的自己）**：**用完全相同的模型权重** $\pi_{\bar{\theta}}$（通常是冻结的 stop-gradient 或 EMA 更新的副本），但在输入里偷偷给它塞进**特权信息 $c$**——比如标准答案、解题提示（Hint）、评分细则（Rubric），甚至是代码跑完后的报错日志。
- 然后让“开卷的自己”去逐字评估“闭卷的自己”刚刚写出来的轨迹，算出 Token 级 KL Advantage，反向更新 Student：

$$\hat{A}_t^{\text{OPSD}} = \log \pi_{\bar{\theta}}(y_t \mid x, c, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$$

对应的优化目标就是最小化闭卷分布与开卷分布之间的逆向 KL 散度：

$$\mathcal{L}_{\text{OPSD}}(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \left[ \sum_{t=1}^{T} \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\bar{\theta}}(y_t \mid x, c, y_{<t})} \right]$$

![OPSD 同策略自蒸馏架构图](/images/blog/opd-family/09_opsd_arch.jpg)
*▲ 图源：根据 On-Policy Self-Distillation (OPSD) / Context Distillation 原理绘制*

这招的本质，是通过 On-Policy 蒸馏把“看小抄能做对”的条件分布 $\pi_{\bar{\theta}}(\cdot \mid x, c)$ 内化成闭卷时的**肌肉记忆** $\pi_\theta(\cdot \mid x)$。不需要更大的 Teacher，不需要训练额外的 Reward Model，甚至不需要把标准答案硬塞进 SFT 搞脏自己的分布。

![OPSD 左脚踩右脚核心原理](/images/blog/opd-family/10_opsd_meme.jpg)
*▲ 配图：OPSD 左脚踩右脚核心原理（致敬《武林外传》风格原创梗图）*

---

### 6. 合体：OPD + RLVR 混合双打与跨词表探索

- **OPD + RLVR Hybrid（突破天花板）**：纯 OPD 有个躲不开的宿命叫 **Ceiling Effect（上限锁死）**——老师不会的题，学生跟着学只会一本正经地走歪。因此现在经常是把两者混在一起：要么先用 OPD 快速把小模型拉到 Teacher 的 95% 功力，再接 RLVR 拔高；要么直接在 Advantage 里把两者的信号加权融合：
  $$\hat{A}_t^{\text{hybrid}} = \lambda_{\text{RL}} \cdot \hat{A}_{\text{RLVR}}(x, y) + \lambda_{\text{OPD}} \cdot \Big(\log p_T(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})\Big)$$
  既要 OPD 的稠密收敛速度，又要 RLVR 靠 Verifier 突破老师上限的野心，主打一个青出于蓝。
- **跨词表 / 黑盒蒸馏探索（Cross-Tokenizer KD）**：标准 Token-level OPD 要求 Teacher 和 Student 必须共用**同一套 Tokenizer**（否则词表空间 $\mathcal{V}_T \neq \mathcal{V}_S$，Logprobs 没法逐位对齐相减）。学术界虽然陆续提出了基于最优传输（如 ULD）、最小编辑距离对齐（如 MinED）或子空间投影等跨词表对齐方法，但在大厂真实工程落地里，大家用脚投票的共识依然是：**“从预训练第一天起，全家族大中小模型老老实实用同一套词表（还真是）。”**
---

## 四、 一张表看懂 OPD 家族成员怎么选

| 家族成员 | 代表出处 | 核心机制 | 专治什么疑难杂症 |
| :--- | :--- | :--- | :--- |
| **MiniLLM / GKD** | ICLR 2024 (Tsinghua/MSRA; Google DeepMind) | Student 自己采样 + Reverse KL / Generalized JSD | 治好传统 SFT 的暴露偏差与小模型幻觉 |
| **DistiLLM** | ICML 2024 | Skew KL + 自适应 Off/On-Policy 混合调度 | 治好纯 Reverse KL 训得慢、方差大、容易崩 |
| **现代 RL 化 OPD** | Thinking Machines Lab Blog (2025) | Token 级 Logprobs 差值直接充当 RL 的 Advantage | 吊打纯 RLVR 的算力效率，快速领域适配/恢复遗忘 |
| **MOPD** | 工业界多专家融合 / 多教师蒸馏范式 | Router 调度多个垂类专家 Teacher 共同批改一个全能 Student | 治好 Model Merging 掉点、多任务灾难性遗忘、多模态缺 Verifier |
| **OPSD / SDFT** | 自蒸馏 / 特权上下文蒸馏范式 | 同一模型加特权上下文（答案/Hint）当 Teacher 教闭卷的自己 | 治好“已经是最强模型、找不到更大老师”的困境 |
| **OPD + RLVR** | 现代大厂多阶段后训练标配 | 稠密蒸馏信号 + 稀疏 Verifier 奖励联合或分阶段优化 | 治好纯 OPD 上限锁死，实现小模型/新模型青出于蓝 |

---

## 五、 大厂落地实录：

最后看一眼大厂的集群账单（并非）：

1. **Google DeepMind（OPD 的祖师爷）**
   作为 GKD 的原创团队，DeepMind 在把旗舰大模型（Pro / Ultra 级）能力压进高速低成本小模型（如 **Gemma** 系列、**Gemini Flash** 家族）这件事上积累最深。在线蒸馏让小模型在保持极高吞吐和低延迟的同时，指令遵循和长文本稳定性没有崩盘。
2. **阿里 Qwen 家族（明牌晒出全套工程打法的卷王）**
   在 **Qwen3 技术报告** 中，阿里非常坦诚地公开了他们的 **Strong-to-Weak Distillation（强到弱蒸馏）** 两阶段流水线：
   * **第一阶段（Off-Policy）**：拿旗舰大模型的思考（Thinking）和非思考（Non-Thinking）输出先做离线蒸馏，帮小模型冷启动、学会切换模式；
   * **第二阶段（On-Policy Distillation）**：直接切入 OPD，让小模型自己 Rollout，大模型在线算 Logits 最小化 KL 散度。正是这套组合拳，把 Qwen3 的轻量密集模型和小 MoE 的性价比卷到了让竞品头皮发麻的程度。
3. **Thinking Machines Lab（把 OPD 重新定义成后训练基础设施）**
   由 Mira Murati、John Schulman 等人领衔的 Thinking Machines Lab，用一篇刷屏全网的 OPD 博客直接改变了社区的默认直觉——过去大家觉得“做对齐就得上 RLVR”，现在大家算完账发现：只要手里有好 Teacher（甚至只要有特权上下文能做 OPSD），先跑一轮 OPD 往往能省下 90% 以上的算力，把省下来的卡留给真正需要探索未知上限的 RLVR。
4. **行业新标配：“SFT 冷启动 + OPD/MOPD 密集融合 + RLVR 拔高上限”**
   如今各大头部实验室（包括开源生态的 Qwen、NVIDIA Nemotron 等多阶段后训练管线）基本都形成了默契：先用少量高质量 SFT 把格式定住；再用 **OPD / MOPD** 把各个垂类专家（数学、代码、Agent、多模态）的能力无损、低成本地灌进同一个全能基座里；最后再用 **RLVR** 冲刺榜单、突破老师的天花板。

---

## 六、 泼点冷水：

最后按照惯例，给准备明天就在公司集群上把 GRPO 改成 OPD 的同学提个醒：

1. **显存与调度刺客**：Teacher 虽然不用自回归解码，但你得把一个动辄几百 B 参数的庞然大物塞进集群做实时 Forward（或者起专门的推理/打分服务）。如果是 **MOPD**，同时挂好几个专家 Teacher，推理引擎（vLLM/SGLang）和训练框架（FSDP/Megatron）之间的权重同步、显存切分和通信带宽，够infra组同事连喝三周冰美式。
2. **词表锁死**：想白嫖别家开源旗舰当 Teacher？先看一眼 `tokenizer.json` 一不一样。不一样就准备迎接跨词表对齐的工程炼狱吧。
3. **Reward Hacking 的变体（模式坍缩）**：Reverse KL 虽然能防幻觉，但如果完全不管多样性（比如温度设太低或 KL 权重拉太满），Student 可能会过度保守，变成只会说标准官话、毫无创造力的“复读机”。这也是为什么 GKD 和 DistiLLM 一直强调要在不同散度和混合策略之间找平衡。

不过话说回来，在显卡价格涨飞、高质量人类数据快被挖穿的今天，OPD 家族还是用朴素观点告诉我们，从专家到学生，从大模型到小模型这条路还是make sense的，bro.

---

### 参考资料与出处清单（References）

1. **MiniLLM**: Gu, Y., Dong, L., Wei, F., & Huang, M. *MiniLLM: Knowledge Distillation of Large Language Models*. ICLR 2024.
2. **GKD**: Agarwal, R., Vieillard, N., Zhou, Y., Stanczyk, P., Ramos, S., Geist, M., & Bachem, O. (Google DeepMind). *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*. ICLR 2024.
3. **DistiLLM**: Ko, J., Kim, S., Chen, T., & Yun, S. *DistiLLM: Towards Streamlined Distillation for Large Language Models*. ICML 2024.
4. **Modern RL-Unified OPD**: Thinking Machines Lab. *On-Policy Distillation* (Technical Blog, 2025).
5. **Qwen3 Strong-to-Weak Distillation**: Qwen Team, Alibaba. *Qwen3 Technical Report* (2025).
6. **配图说明**：文中架构图与谱系图均根据上述论文与公开技术范式原理重绘.

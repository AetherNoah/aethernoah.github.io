---
title: JEPA 防坍缩简史（SIGReg 与所谓“表征王” SADL）
description: 从 JEPA 的完全坍缩与维度坍缩出发，梳理 LeJEPA / SIGReg 的各向同性高斯正则，以及 SADL 对 Projector 梯度传递与供需几何的分析。
date: 2026-06-30
updatedDate: 2026-11-30
category: 自监督学习与世界模型
image: /images/blog/jepa-anti-collapse/02_representation_geometry.png
---

> **写在前面**：本文是我在负责写关于ACWM（action conditioned world model） 中latent WM 一块时所引发的一些思考，表征问题一直是latent 空间里面比较关心的问题，虽然表征对齐之类的一直由于好讲故事好水paper被大家诟病（笑），但是我觉得在表征这边防坍缩其实是一个很有意思的topic。上次我们聊到了LLM/VLM里面的OPD家族，如果你觉得OPD的痛苦已经很深刻了，那自监督学习和世界模型（JEPA）的痛苦则要诡异得多——**你的 Loss 曲线平滑得像教科书，结果拿去做 Linear Probe 一测，精度直接等于随机瞎猜。**
>
> 恭喜你，你喜提了 SSL 圈子最经典的“电子阳痿”——**表征坍缩（Representation Collapse）**。
>
> 为了治好这个绝症，Yann LeCun 领衔的 JEPA 阵营和整个学界卷出了无数花活。包括但不限于上古时期的负样本对比学习之类，但是今天我们不聊这个，我们直接切入当下最火的两大防坍缩流派：一个是把高维分布捏成完美高斯的学院派优雅代表 **SIGReg（LeJEPA）**，另一个是最近被社区戏称为**“表征王来了”的 **SADL**。

---

## 一、JEPA 天生就爱“摆烂”

先用一句话复习 JEPA（Joint-Embedding Predictive Architecture）的理念：
传统的 MAE 喜欢在像素空间里做重建，连背景里一根草的纹理都要重建，太费劲；JEPA 觉得这太低级了，不如把图像 $x$ 和目标 $y$ 都通过 Encoder 映到隐空间（Latent Space），直接在表征空间里用 Predictor 去预测目标表征，“压缩即智能”，这是很好的。

听起来很美，但优化器（SGD / Adam）是个“摸鱼大师”。当你只给它一个预测损失：

$$\mathcal{L}_{\text{pred}} = \|\text{Predictor}(E(x)) - E(y)\|^2$$

优化器只花了 0 秒就发现了终极捷径：

> **“把所有输入都映射成同一个常数向量 $E(x) = c$，无论输入的是猫、狗还是什么，输出全一样，预测误差瞬间归零”**

![完全坍缩现场](/images/blog/jepa-anti-collapse/wulin.png)


*▲ 配图：完全坍缩现场——Loss 曲线完美归零，结果猫、狗在隐空间里全是一个点*

这就是**完全坍缩（Complete Collapse）**。就算你用 Stop-Gradient、EMA（动量编码器）等玄学手段勉强按住了它，模型还是会偷偷退化成**维度坍缩（Dimensional Collapse）**——给你 1024 维的特征空间，它只用其中 3 个维度，剩下 1021 维全不用。

![表征几何三态对比](/images/blog/jepa-anti-collapse/02_representation_geometry.png)
*▲ 图源：完全坍缩（Complete Collapse）、维度坍缩（Dimensional Collapse）与健康各向同性高斯表征 $\mathcal{N}(0, I)$ 几何对比示意图*

为了防止模型摆烂，大家搞过一堆启发式补丁（EMA 动量、非对称预测头、VICReg 方差-协方差正则等），调起超参来像在炼丹。直到 **SIGReg** 站出来用一个非常优雅的方式杀死了比赛。

---

## 二、 SIGReg（LeJEPA）：

**SIGReg（Sketched Isotropic Gaussian Regularization）** 出自 Yann LeCun 与 Randall Balestriero 等人的 **LeJEPA**。它的想法非常简单：**扔掉负样本、扔掉动量编码器、扔掉 Stop-Gradient，只靠一个纯粹的数学正则项防坍缩**。（是笔者喜欢的simple and effective的解法）

### 1. Why 各向同性高斯 $\mathcal{N}(0, I)$？
LeJEPA 在理论上证明了一件事：如果把下游线性探测（Linear Probing）的最坏情况风险写出来，想要风险最小，最优的表征分布就是**各向同性高斯分布 $\mathcal{N}(0, I)$**——每一维方差都是 1（绝不坍缩），维度之间完全不相关（绝不冗余），满秩且各方向均匀展开。

### 2. 数学怎么实现？（随机切片 + 特征函数检验）
问题在于：表征有 1024 维，直接在高维空间里算“当前 Batch 的分布离 $\mathcal{N}(0, I)$ 的距离”，算力直接爆炸。

SIGReg 祭出了概率论里的**克拉默-沃尔德定理（Cramér–Wold Theorem）**：**一个高维分布是各向同性高斯，当且仅当它投影到任意 1 维方向上，都是标准正态分布 $\mathcal{N}(0, 1)$**。（Perfect！）

于是 SIGReg 的操作极其优雅：
1. **随机切片（Sketching）**：每次在单位球面上随机抽 $N_s$ 个 1 维方向向量 $u_j \in \mathbb{S}^{d-1}$（比如 1024 个），把 Batch 里的表征 $z_n$ 全部点乘投影成 1 维标量 $u_j^\top z_n$。
2. **特征函数打分（Epps–Pulley 检验）**：到了和 $\mathcal{N}(0, 1)$对齐的时候，直接算它们的**经验特征函数**（傅里叶变换）$\hat{\phi}_j(t) = \frac{1}{M}\sum_{n=1}^{M} e^{i t u_j^\top z_n}$，然后和标准正态分布的理论特征函数 $\phi^*(t) = e^{-t^2/2}$ 算加权距离：
   $$\mathcal{L}_{\text{SIGReg}} = \frac{1}{N_s} \sum_{j=1}^{N_s} \int_{-\infty}^{\infty} \left| \hat{\phi}_j(t) - e^{-t^2/2} \right|^2 w(t) \, dt$$
   其中 $w(t) = e^{-t^2/2}$ 是高斯窗函数（数值积分用小学学的梯形法）。
3. **总目标极其干净**：
   $$\mathcal{L}_{\text{LeJEPA}} = (1 - \lambda)\mathcal{L}_{\text{pred}} + \lambda \mathcal{L}_{\text{SIGReg}}$$
   全篇只有一个超参数 $\lambda$，彻底告别调参炼丹。

![SIGReg 架构原理图](/images/blog/jepa-anti-collapse/03_sigreg_arch.png)

*▲ 图源：根据 LeJEPA / SIGReg 论文原理重绘的随机切片与 Epps–Pulley 特征函数检验示意图*


这看起来极好，同时确实证明非常有效，因此我觉得这篇文章是一篇极其simple and effective的文章，在这里先叠个甲，由于笔者只是一名本科生，taste有限，所以我的观点也不见得是好的，但是我认为真正好的优解必然是优雅且高效的。

### 3. 看起来这么完美，对吗？
正当你准备说 SIGReg 有多好多好，现实很快给了两记重拳：
* **第一点（梯度衰减隐患）**：当表征已经开始严重坍缩时，SIGReg 的梯度会跟着衰减甚至趋近于消失——也就是说**万一问题不在FFN和Attention的时候呢**。
* **第二点 **：大家习惯把 SIGReg（或者 VICReg 等任何正则项）加在 **Projector 的输出 $Z = P_\phi(H)$** 上，以为只要 $Z$ 乖乖变成完美高斯，前面的 Encoder 表征 $H$ 就万事大吉了。

所以SADL的作者claim了他们的发现，说问题在projector的时候就已经显露。

---

## 三、 “表征王来了？”——SADL

最近在 JEPA 世界模型圈子刷屏的 **SADL（Supply And Demand Loss）**（来自浙大 3DV 团队，arXiv:2611.21596），靠一套极具经济学味道的直觉，把 10 个随机种子下世界模型的坍缩率从 **50% 直接干到了 0%**，社区起哄喊“表征王来了”。

### 1. 破案：Projector 有什么问题？
把 Encoder 输出记作 $H$，Projector 输出记作 $Z = P_\phi(H)$。你在 $Z$ 上加的任何正则项（不管是 SIGReg 还是 VICReg），SADL 统称为**需求正则器（Demand Regularizer）** $\mathcal{D}(Z)$。

按链式法则，正则项传回给 Encoder 的梯度是：

$$\nabla_H \mathcal{D}(Z) = J_P(H)^\top \nabla_Z \mathcal{D}(Z)$$

其中 $J_P(H)$ 是 Projector 的雅可比矩阵。

**关键来了**：如果 Encoder 输出 $H$ 的某个变化方向 $\Delta H$，落在 $J_P(H)$ 的**零空间（Null Space）**里（即 $J_P(H)[\Delta H] = 0$），那么**传回给 $H$ 的梯度就严格等于 $0$**

最经典的罪魁祸首就是 **带 BatchNorm（BN）的 Projector**：
* 从初始化开始，Encoder 的特征 $H$ 就被一个所有样本共享的均值分量 $\mathbf{1} c^\top$ 主导。
* 而 BN 在训练时会**直接减掉 Batch 均值**
* 这意味着，哪怕 Encoder 把所有样本都往同一个公共方向 $\mathbf{1} c^\top$ 上疯狂挤压，过完 BN 之后，$Z$ 纹丝不动


### 2. SADL 的解法：
既然问题出在“终端 $Z$ 的需求很饱满，但源头 $H$ 的供给跟不上”，SADL 提出了极其直观的**供需几何（Demand–Supply Geometry）**：

1. **量一下终端的需求容量 $q$（Demand Capacity）**：
   在截断梯度（stop-gradient）的 $Z$ 上，计算需求容量 $q = \sqrt{q_{\text{reg}} \cdot q_{\text{exc}}}$，它同时衡量 $Z$ 满足正则化的程度（$q_{\text{reg}}$）以及 $Z$ 的样本差异度（$q_{\text{exc}}$）。
2. **量一下源头的供给容量 $k$（Supply Capacity）**：
   直接绕过 Projector，去查 Encoder 表征 $H$ ，取两项指标里的**短板**：
   $$k = \min(k_{\text{exc}}, k_{\text{tr}})$$
   * $k_{\text{exc}}$（Excitation）：$H$ 自身样本之间的真实差异能量与展开程度；
   * $k_{\text{tr}}$（Transmission）：$H$ 里的这些差异，到底有多少真正通过线性关联传到了 $Z$（通过正则化典型相关分析衡量）。
3. **单边供给正则项（Adaptive One-sided Supply Regularizer）**：
   **只有在“供不应求”（$k < q$）时才出手惩罚 Encoder；一旦供给达标（$k \ge q$），惩罚严格为 $0$，绝不瞎指挥**：
   $$\mathcal{S}(H, \text{sg}(Z)) = \Big[ \log(q + \epsilon) - \log(k + \epsilon) \Big]_+^2$$
   总损失函数直接无缝外挂：
   $$\mathcal{L} = \mathcal{L}_{\text{task}} + \lambda_D \mathcal{D}(Z) + \lambda_S \mathcal{S}(H, \text{sg}(Z))$$

![SADL 供需几何架构图](/images/blog/jepa-anti-collapse/06_sadl_arch.png)
*▲ 图源：根据 SADL (Supply And Demand Loss) 论文原理重绘的供需几何与梯度旁路审计示意图*

### 3. 社区为什么叫它“表征王”
* **外挂方便**：不加任何辅助网络、不加任何可训练参数、不改模型结构，而且**兼容任何 Demand Regularizer**（你前面用 SIGReg、VICReg 还是别的，后面直接挂一个 SADL 就行，这个和我前面的LCM-Lora有点像）。
* **效果**：在 JEPA 世界模型（LeWM、INTACT）上，10 个种子下坍缩率从 **50% 降到 0%**；第一个 Epoch 就能把 Encoder 的有效秩（Effective Rank）拉高 **3.4–6.4 倍**；无搜索机器人控制成功率直接飙到 **>95%**。
* **“起死回生”**：拿一个已经快坍缩死的 Checkpoint 接着训，挂上默认权重 $\lambda_S = 0.01$ 的 SADL，仅仅多训 1 个 Epoch，INTACT 的成功率就从 **18.9% 暴力拉回了 68.3%**。

### 4. 我的评价？

再次叠甲，我不过是一个本科生，我的想法不见得正确。首先这个效果确实看起来还不错，防坍缩做的确实还行，但是由于**我的显卡资源极度匮乏**（一张没有hh），我无法进行复现工作，不确定有没有进行压baseline的操作。

我认为它的影响力是远不如老爷子提出的Sigreg的（当然），而且十个随机种子的操作样本比较有限，我无法判断他的价值所在。但是可以肯定的是，他把已经坍缩的表征重新救回来，这点有一定价值的。

其次这种外挂组件的方法我认为必须要simple才方便接入，而这篇的insight虽然很有意思，但是我觉得方法依旧非常冗余（不好评价是否有水论文的嫌疑），而且一个非常大的局限是，这篇适用的projector只能用BN去做归一化，JEPA社区在这种极为热闹的情况下，谁也不知道哪天会来个牢大把Jepa Scale起来（当然前提是被基模干爆之前），所以我觉的明年再看这篇文章还有意义吗？大概率没有。表征王我觉得更多是戏称，只是觉得这篇挺有意思，算是对我之前写的sigreg来个补充。

![What can i say](/images/blog/jepa-anti-collapse/Man.png)

*▲ 配图：Man, what can I say ?*
---

## 四、 一张表看 SIGReg 与 SADL

| 维度 | SIGReg (LeJEPA) | SADL (Supply And Demand Loss) |
| :--- | :--- | :--- |
| **痛点** | 传统防坍缩太依赖 EMA、负样本等玄学启发式 | Projector（尤其是 BN）的零空间会截断梯度，导致 $Z$ 假繁荣、$H$ 真坍缩 |
| **作用位置** | 主要作用在 Projector 输出 $Z$（充当 Demand Regularizer） | 直接作用在 Encoder 输出 $H$，对齐 $\text{sg}(Z)$ 的需求 |
| **数学** | Cramér–Wold 随机切片 + Epps–Pulley 特征函数检验 | 雅可比零空间分析 + 供需容量单边铰链损失 $[\log q - \log k]_+^2$ |
| **关系** | **不是互斥** SIGReg 负责在终端定好高标准的需求（$\mathcal{D}(Z)$），SADL 负责盯着 Encoder 别偷工减料（$\mathcal{S}(H, \text{sg}(Z))$） | 同左，主打一个“查账 + 督工” |

---

## 五、 写在最后

回看 JEPA 防坍缩的演进路线，其实特别像公司管理：
* 早期靠 EMA、Stop-Gradient，属于**玄学画饼管理**；
* **SIGReg** 进场后，用极其漂亮的统计学把 KPI 定死了（“所有人的输出必须服从各向同性高斯”）；
* **SADL** 则是个审计员，一眼看穿了中层（BN Projector）、拿着单边供需公式下到一线（Encoder）督工
---

### 参考资料与出处清单（References）

1. **LeJEPA / SIGReg**: Balestriero, R., & LeCun, Y. *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*.
2. **SADL**: *Preventing Representation Collapse in Joint-Embedding World Models via Supply-and-Demand Regularization* (ZJU 3DV, arXiv:2611.21596).

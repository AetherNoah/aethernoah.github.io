---
title: JEPA 防坍缩简史（SIGReg）
description: 预测误差都降到零了，为什么模型还是分不清猫和狗？从完全坍缩和维度坍缩聊起，看看 LeJEPA 里的 SIGReg 怎么用随机投影约束表征分布。
date: 2026-06-30
updatedDate: 2026-11-30
category: 自监督学习与世界模型
image: /images/blog/jepa-anti-collapse/02_representation_geometry.png
---

> **写在前面**：本文是我在负责写关于ACWM（action conditioned world model） 中latent WM 一块时所引发的一些思考，表征问题一直是latent 空间里面比较关心的问题，虽然表征对齐之类的一直由于好讲故事好水paper被大家诟病（笑），但是我觉得在表征这边防坍缩其实是一个很有意思的topic。上次我们聊到了LLM/VLM里面的OPD家族，如果你觉得OPD的痛苦已经很深刻了，那自监督学习和世界模型（JEPA）的痛苦则要诡异得多——**你的 Loss 曲线平滑得像教科书，结果拿去做 Linear Probe 一测，精度直接等于随机瞎猜。**
>
> 恭喜你，你喜提了 SSL 圈子最经典的“电子阳痿”——**表征坍缩（Representation Collapse）**。
>
> 防坍缩的办法有很多。今天就聊聊我很喜欢的一个，LeJEPA 里的 **SIGReg**。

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

## 二、SIGReg（LeJEPA）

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

---

### 参考资料

Balestriero, R., & LeCun, Y. *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*.

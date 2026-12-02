---
title: Efficient Diffusion（五）：LCM-LoRA 与通用少步生成
description: 从 Latent Consistency Distillation 到加速向量与风格向量的线性组合，梳理 LCM-LoRA 为什么可以在不重新训练的情况下给定制化 Stable Diffusion 提速。
date: 2026-06-04
category: 高效扩散模型
image: /images/blog/lcm-lora-teaser.png
---

Stable Diffusion 的问题一直很直白：一张图好看不难，难的是让它在普通 GPU 上尽快出来。扩散模型通常要沿着反向噪声轨迹走很多步；把步数压到 4 步以内之后，画面质量、提示词遵循和采样稳定性又会互相拉扯。

Latent Consistency Model（LCM）已经把“少步生成”这件事做得很漂亮了。但如果我手里还有一个已经训练好的风格 LoRA，或者一个经过定制的 Stable Diffusion 模型，问题就变成了：能不能只拿来一份加速模块，直接插到这些模型上？

LCM-LoRA 的答案是：把加速本身也训练成一个 LoRA，然后把它看成一条可以和风格 LoRA 相加的**加速向量**。这样，风格负责“画什么样”，LCM-LoRA 负责“用几步画出来”。

![LCM-LoRA 的加速向量与风格向量组合示意图](/images/blog/lcm-lora-teaser.png)

*图：论文 Figure 1。LCM-LoRA 把加速 LoRA 和风格 LoRA 写成两个参数向量，再在线性空间中组合；图片来自 [LCM-LoRA 原论文](https://arxiv.org/abs/2311.05556)，图注与原图见 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。*

## 目录

- [LCM 解决了什么问题](#lcm-解决了什么问题)
- [为什么要把蒸馏写成 LoRA](#为什么要把蒸馏写成-lora)
- [LCM-LoRA 的训练到底在对齐什么](#lcm-lora-的训练到底在对齐什么)
- [加速向量和风格向量怎样相加](#加速向量和风格向量怎样相加)
- [“通用”到底通用到哪里](#通用到底通用到哪里)
- [这篇工作的意义和边界](#这篇工作的意义和边界)

## LCM 解决了什么问题

先把 LCM 放回扩散模型的采样过程里。普通 Latent Diffusion Model 在 latent 空间里逐步求解反向扩散过程。把这条轨迹写成 Probability Flow ODE（PF-ODE）后，采样就变成了从噪声沿着一条连续轨迹走到干净 latent。

传统做法使用 DDIM、DPM-Solver 这类数值 ODE solver，在很多个时间点上反复估计向量场。solver 可以把步数从几百降到几十甚至十步左右，但每一步仍然需要调用网络；classifier-free guidance 还会进一步增加每一步的计算量。

LCM 的思路是换一个问题：与其每次只预测一小段移动，不如训练一个一致性函数，直接把同一条 PF-ODE 轨迹上的任意点映射到它的终点。理想情况下，若 $x_t$ 和 $x_s$ 在同一条轨迹上，那么

$$
f_\theta(x_t,t) \approx f_\theta(x_s,s).
$$

这样，推理时只需要少量时间点，甚至一步，就可以从噪声得到接近最终图像的 latent。LCM 本身是通过 Latent Consistency Distillation（LCD）从预训练扩散模型蒸馏出来的：教师模型负责提供一段 PF-ODE 轨迹，学生模型学习让轨迹上相隔较远的两个点得到一致的输出。

这里有一个容易混淆的地方：LCM 不是把原来的 U-Net 换成一个更小的 U-Net，也不是简单把 scheduler 的步长调大。它训练的是一个新的网络行为：输入一个带噪 latent，直接预测这条轨迹的终点。

## 为什么要把蒸馏写成 LoRA

普通 LCD 直接更新 Stable Diffusion 的大量参数。这样做能够得到一个 LCM，但每个底座模型都要单独蒸馏一次；如果之后换成 SDXL、SSD-1B 或某个已经训练好风格的模型，还要重新处理。

LCM-LoRA 观察到，LCM 本质上是对预训练扩散模型的一次参数高效微调。既然目标不是重新学习全部视觉知识，就可以固定原来的权重，只学习低秩更新。

对于一个线性层权重 $W_0 \in \mathbb{R}^{d \times k}$，LoRA 写成：

$$
W = W_0 + \Delta W = W_0 + BA,
$$

其中 $B \in \mathbb{R}^{d \times r}$、$A \in \mathbb{R}^{r \times k}$，并且 $r$ 远小于 $d$ 和 $k$。训练时冻结 $W_0$，只更新 $A$ 与 $B$。因此，蒸馏得到的不再是一份完整的 LCM 权重，而是一组可以附加到 Stable Diffusion 上的低秩参数。

论文报告的可训练参数量如下：SD-V1.5 约 67.5M，SSD-1B 约 105M，SDXL 约 197M；对应的完整模型参数量分别约为 0.98B、1.3B 和 3.5B。LoRA 没有让蒸馏变成“免费”，但它把显存和存储压力压到了更容易接受的范围，也让同一套方法可以继续扩展到更大的底座。

## LCM-LoRA 的训练到底在对齐什么

可以把论文里的 LCD 流程压缩成一个问题：教师从较远的噪声点走到较近的时间点，学生能不能直接给出和教师目标一致的结果？

给定编码后的干净 latent $z$ 和文本条件 $c$，训练时随机采样一个时间索引 $n$、跳步间隔 $k$ 以及 guidance scale $\omega$。先在较晚的时间点 $t_{n+k}$ 加噪：

$$
z_{t_{n+k}} \sim \mathcal{N}\bigl(\alpha(t_{n+k})z,\;\sigma^2(t_{n+k})I\bigr).
$$

然后用教师 ODE solver $\Psi$ 从 $t_{n+k}$ 走到 $t_n$。条件分支和无条件分支按照 classifier-free guidance 合并，得到教师目标：

$$
\hat z_{t_n}^{\Psi,\omega}=z_{t_{n+k}}+(1+\omega)\Psi(z_{t_{n+k}},t_{n+k},t_n,c)-\omega\Psi(z_{t_{n+k}},t_{n+k},t_n,\varnothing).
$$

学生网络在原始的 $z_{t_{n+k}}$ 上前向一次，EMA teacher 则在 $\hat z_{t_n}^{\Psi,\omega}$ 上前向一次。两者的输出用距离函数约束：

$$
\mathcal{L}=d\Bigl(f_\theta(z_{t_{n+k}},\omega,c,t_{n+k}), f_{\theta^-}(\hat z_{t_n}^{\Psi,\omega},\omega,c,t_n)\Bigr).
$$

参数更新后，目标网络不直接反向传播，而是用 EMA 更新：

$$
\theta^- \leftarrow \mu\theta^-+(1-\mu)\theta.
$$

这段流程可以这样理解：教师用较慢但可靠的 solver 走一段路，学生学习把这段路“折叠”掉。$k$ 越大，学生一次要跨过的时间区间越长；一致性训练的目标，就是让这个跳跃后的输出仍然落在正确的轨迹终点附近。

LCM-LoRA 的变化只发生在参数化方式上：学生的可训练部分由完整网络参数换成 LoRA 分支，原始 Stable Diffusion 权重保持不动。蒸馏目标仍然是 LCM 的一致性目标，LoRA 只是让这次改变更轻量、更容易携带。

## 加速向量和风格向量怎样相加

现在来到这篇论文最有意思的地方。假设底座模型参数是 $\theta_{\text{base}}$，用风格数据训练出来的 LoRA 参数可以看成：

$$
\tau'=\theta'-\theta_{\text{base}}.
$$

同理，LCM-LoRA 蒸馏得到的加速更新是：

$$
\tau_{\text{LCM}}=\theta_{\text{LCM}}-\theta_{\text{base}}.
$$

论文把这两个更新称为 style vector 和 acceleration vector。将它们按系数相加：

$$
\tau'_{\text{LCM}}=\lambda_1\tau'+\lambda_2\tau_{\text{LCM}},
$$

再加回同一个底座模型：

$$
\theta'_{\text{LCM}}=\theta_{\text{base}}+\tau'_{\text{LCM}}.
$$

这里的关键不是“把两个文件拼起来”，而是把两次微调看成参数空间里的方向。style vector 把模型推向某种画风，acceleration vector 把模型推向 LCM 的少步采样行为。线性组合之后，模型同时获得风格和速度，而且组合后不需要再训练。

这也解释了 Figure 1 里的四个模型：

1. **Base LDM**：原始模型，既没有定制风格，也没有少步加速。
2. **Customized LDM**：加上 style LoRA，风格有了，但仍然需要普通扩散采样步数。
3. **LCM**：加上 acceleration vector，速度有了，但它不负责某个特定风格。
4. **Customized LCM**：把两个向量组合起来，得到风格和速度兼具的模型。

论文给出的示例在 SDXL 上使用 $\lambda_1=0.8$、$\lambda_2=1.0$，并用 LCM 的多步 sampler 进行推理。这里的系数不是普适常数：风格 LoRA 的强度、底座模型和目标画风都会影响合适的取值。

## “通用”到底通用到哪里

LCM-LoRA 的“universal”不是说一份权重可以无条件适配所有生成模型。它的通用性主要来自三个层面：

第一，它不绑定单一的风格数据。只要另一个模型或 LoRA 建立在兼容的 Stable Diffusion 参数空间上，就可以尝试把加速更新叠加进去。

第二，它不要求为每个风格重新做一致性蒸馏。风格 LoRA 负责自己的任务，LCM-LoRA 负责少步采样，两者可以在推理前组合。

第三，它不只是一个 scheduler 参数。DDIM 和 DPM-Solver 是数值方法，需要在每个时间点调用原模型；LCM-LoRA 则把 PF-ODE 的求解行为蒸馏进网络参数，可以看作一个神经网络形式的 PF-ODE solver。

但边界也很清楚。不同架构的模型不能直接相加；LoRA 的注入层和底座权重必须对应。加速向量也不是一个完全独立的“外挂网络”，它依赖具体的 Stable Diffusion 参数空间。除此之外，少步采样仍然会牺牲一部分细节或提示词控制，4 步并不是所有任务的最优点。

## 这篇工作的意义和边界

LCM-LoRA 真正解决的不是“如何再把采样步数降一点”，而是把加速从一次性的模型蒸馏，变成了可复用的参数模块。以前，定制模型和加速模型经常是两条互相牵制的路线：要风格，就回到多步采样；要速度，就重新蒸馏一份模型。LCM-LoRA 用 LoRA 和参数算术把这两件事拆开，再重新组合。

从这个角度看，它和普通 LoRA 的关系也很有意思。普通 LoRA 把“任务能力”压缩成低秩更新，LCM-LoRA 则把“推理算法”也压缩成低秩更新。模型权重不再只是存储知识的容器，也可以承载一个采样求解器的行为。

当然，线性组合成立并不意味着参数空间真的完全线性。不同 LoRA 之间可能发生干扰，系数选择也会改变风格强度、构图稳定性和细节质量。因此，LCM-LoRA 更像一个非常实用的工程接口，而不是关于模型权重可加性的普遍定理。

回到最开始的问题：能不能让一个已经定制好的 Stable Diffusion 直接变快？LCM-LoRA 给出的答案是，先把“快”本身训练成一条低秩方向，再把它和“画什么样”的方向相加。它把一次蒸馏结果变成了可以迁移、组合、复用的模块，这正是它比单独训练一个 LCM 更有意思的地方。

### 参考

Luo, S., Tan, Y., Patil, S., Gu, D., von Platen, P., Passos, A., Huang, L., Li, J., & Zhao, H. (2023). [LCM-LoRA: A Universal Stable-Diffusion Acceleration Module](https://arxiv.org/abs/2311.05556). arXiv:2311.05556.

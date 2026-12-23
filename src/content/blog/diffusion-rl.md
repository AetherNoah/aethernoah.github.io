---
title: "What can I learn from diffusion RL? ——从DiffusionNFT读到DiffusionART"
description: 从 Flow-GRPO 的随机采样讲起，推一遍 DiffusionNFT 的正负分支损失，再看 DiffusionART 为什么先聚合奖励、再分两步更新模型。
date: 2026-12-23
category: 扩散模型与强化学习
image: /images/blog/diffusion-rl/06_diffusion_rl_roadmap.png
---

写在前面：虽然diffusion一直被人诟病不能scale（苦笑），仿佛在 LLM 狂飙突进的时代里成了某种“文艺复兴手工艺品”，但是还是因其美妙的马尔可夫数学和生成本身的美妙性哄骗了一波又一波人（当然我也算是受害者了hh）。
而 Diffusion RL，在我眼里更是把 Diffusion 的随机微积分美学和 RL 的策略优化玄学缝在一起的“究极受难艺术”。那这篇blog就来回顾一下我读diffusionNFT和diffusionART过程中的一些心路历程（痛苦的被折磨过程）。

## 一、 讲diffusion RL之前，我们先来聊聊diffusion里面的采样问题

抛开 MeanFlow、LCM 这类专门把步数压成 1~4 步的快速蒸馏方法不谈，如今大家最熟知的扩散建模范式基本就是两条路：**DDPM** 和 **Flow Matching（流匹配）**。DDPM 因为加噪/去噪路径弯弯绕绕、步数长且数值不够稳，如今在新一代文生图/文生视频旗舰（比如 SD3.5、FLUX、HunyuanVideo）里基本已经退居二线，现在主流用的还是flow matching。

不过，很多刚入坑的同学（包括曾经的我）容易把**“建模范式”**和**“采样器（Solver）”**混为一谈：这里就详细讲一下两者的区别。


![建模范式与采样器配图](/images/blog/diffusion-rl/wulin.jpg)

* **DDPM / Flow Matching** 解决的是高维噪声到低微图片的这个建模过程（现代概率图形学普遍认为干净图像区别于噪声的原因是图像集中分布在一些低维的区域）。DDPM 走的是类似 SDE 的道路；而 Flow Matching（以 Rectified Flow 为代表）直接把数据 $x_0$ 和高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$ 之间拉成了一条确定路径，也就是我们知道的ODE：

$$
x_t = \alpha_t x_0 + \sigma_t \epsilon
$$

取 $\alpha_t = 1-t$、$\sigma_t = t$，就得到 Rectified Flow 的直线路径。

$$
x_t = (1-t)x_0 + t\epsilon
$$

（这就是fm里大家熟知的前向加噪过程）

对应的速度场就是对 $t$ 求导：$v_t = \dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$（直线路径下干脆就是常数方向 $\epsilon - x_0$，部分论文按去噪方向也写成 $u_t = x_0 - \epsilon$，读论文时注意正负号约定）。

了解了这两个区别之后，显然有聪明的同学就想到了，fm和ddpm之所以统称为diffusion是有原因的，速度场和噪声之间存在一些美妙的数学关联，但是这里由于篇幅限制我们就先不展开了，后面有机会再说吧。

* **采样器（Sampler / Solver）** 则是规定了去噪过程中的target获得的方式：

| 方法 | 代表采样器 | 数学直觉 | 优缺点 |
| :--- | :--- | :--- | :--- |
| **一阶 ODE** | **Euler（欧拉法）**<br>**DDIM** | **Euler**：指向 $v_\theta(x_t, t)$，直接进行一阶段积分$x_{t-\Delta t} = x_t - \Delta t \cdot v_\theta$。<br>**DDIM**：把 DDPM 里的随机抖动项（SDE）直接砍掉，等价于在概率流 ODE 上做一阶积分。 | 代码三行写完，Flow Matching 默认标配；但步数太少时截断误差大，预测不准（所以后面有了少步去噪的出现）。 |
| **高阶 ODE** | **Heun（二阶 RK）**<br>**DPM-Solver / DPM-Solver++**<br>**UniPC** | **Heun**：先用 Euler 积分一步，看看积分后的方向，再把起点和积分后的方向取平均重新积分（中点采样法）。<br>**DPM-Solver++ / UniPC**：专门利用扩散 ODE 半线性结构做高阶泰勒展开和多步历史复用，外加预测-校正。 | 优点是丝滑、精准、省步数，10~20 步就能干出 Euler 50 步的画质。 |
| **SDE 随机采样** | **DDPM 原生采样**<br>**Euler-Maruyama (Flow-SDE)**<br>**SDE-DPM-Solver++ / CPS** | 每走一步，除了顺着速度场前向去噪，还要加上随机噪声 $\sigma_t \sqrt{\Delta t}\,\varepsilon$。 | 探索性强、有时能靠随机性救回细节，但去噪步数一少就容易崩画质。 |

![ODE 丝滑采样与一阶 SDE 随机采样对比](/images/blog/diffusion-rl/01_ode_vs_sde_sampling.png)
*▲ 图源：确定性高阶 ODE 采样（快、稳、无似然）与被迫退回一阶 SDE 随机采样（慢、高方差、爆显存）的技术对比示意图*

**问题来了：既然高阶 ODE 采样器又快又稳，为什么早期的 Diffusion RL（如 DDPO、Flow-GRPO、DanceGRPO）非要开历史的倒车，强行把好好的 Flow Matching 改回一阶 SDE 采样呢？**

答案非常黑色幽默：**因为传统策略梯度（PPO / GRPO）离了“概率似然”是非常难采样的（笑）。**

在 **Reverse-process RL** 的视角里，大家硬是把扩散模型的 50 步去噪过程，类比成 LLM 生成 50 个 Token，套进了马尔可夫决策过程（MDP）里。你要算策略梯度 $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$，就必须能写出从 $x_t$ 跳到 $x_{t-\Delta t}$ 的转移概率 $\pi_\theta(x_{t-\Delta t} \mid x_t)$。

* 可确定性 ODE 根本没有随机性，给定 $x_t$，下一步 $x_{t-\Delta t}$ 是唯一确定的（概率分布是个狄拉克 $\delta$ 函数），既没法搞 RL 探索，也没法算 $\log \pi_\theta$！
* 于是 Flow-GRPOer 们只好把 Flow Matching 的 ODE 强行改写回等价的**一阶 SDE**，在每一步硬塞进高斯噪声，人为捏出一个高斯转移概率 $\mathcal{N}(\mu_\theta, \sigma_t^2 I)$，好凑出似然比来做 GRPO。

怎么说呢，其实这么看也没有什么问题，效果确实不错，而且credit assignment也比较好做，但是还是会引入几个缺点：
1. **绑死采样器**：DPM-Solver++、Heun 这些高阶 ODE 全废了，只能老老实实跑又慢又不稳的一阶 SDE（哪怕后来 MixGRPO 搞了个滑动窗口混合 ODE-SDE，本质也还是在反向链条上打补丁）。
2. **显存与算力**：必须把几十步完整的去噪轨迹全部存下来，每一步挨个反传算似然，训练成本直线上升。
3. **破坏前向一致性（Forward Consistency）**：原本合法的扩散模型应该满足 Fokker-Planck 方程，但反向过程里硬拿 RL 抠每一步的高斯转移，训着训着模型就退化成了一串生硬拼凑的“级联高斯（Cascaded Gaussians）”，不再对应一个合法的前向加噪过程。这就是为什么flow grpo容易训崩的原因。

然后，**DiffusionNFT（ICLR 2026 Oral）** 踢开了大门，开始了dpo的盛世。

---

## 二、 DiffusionNFT：既然反向去噪这么痛苦，不如回到“前向加噪”做 RL


**DiffusionNFT（Diffusion Negative-aware FineTuning，Zheng et al.）** 的核心脑洞极其优雅：**直接舍弃了顺着反向去噪的似然？扩散模型本质就是“前向加噪 + Flow Matching 回归”，所以他直接在干净图上做前向加噪**

这意味着什么？
* **彻底 Likelihood-Free**：不写一步转移概率，不存中间去噪轨迹，Rollout 完只留最终的干净图片 $x_0$ 和 Reward 分数 $r$；
* **采样器彻底free**：Rollout 时无论是 Euler、Heun、DPM-Solver++ 还是什么黑盒加速采样器都可以，训练和采样完全解耦；
* **CFG-Free 效果也很好**：论文里直接把 SD3.5-Medium 在 GenEval 上从 0.24 暴拉到 0.98 只用了不到 1k 步，而 Flow-GRPO 开了 CFG 跑了 5k+ 步才到 0.95

下面来了解一下diffusionNFT里面的数学原理：

### 1. 正负分布拆分与“速度场三点共线”

假设当前冻结的采样策略是 $\pi^{\text{old}}(x_0 \mid c)$，它生成了一批干净图片 $x_0$，奖励模型给每张图打完分，经过归一化映射到 $r(x_0, c) \in [0, 1]$（$r$ 越接近 1 代表图越好，越接近 0 代表图越不符合偏好）。

我们拿这个分数 $r$，把旧策略的生成分布分成“好”和“差”两批：
* **正样本分布**：$\pi^+(x_0 \mid c) \propto r(x_0, c)\,\pi^{\text{old}}(x_0 \mid c)$
* **负样本分布**：$\pi^-(x_0 \mid c) \propto (1 - r(x_0, c))\,\pi^{\text{old}}(x_0 \mid c)$

现在，把 $\pi^{\text{old}}$、$\pi^+$、$\pi^-$ 这三个终点分布，全部用**同一个前向加噪过程**加噪到时刻 $t$，它们各自都会诱导出一个理想的速度场：$v^{\text{old}}(x_t, c, t)$、$v^+(x_t, c, t)$ 和 $v^-(x_t, c, t)$。

令 $\alpha = \mathbb{E}[r \mid x_t, c]$ 表示在当前带噪状态 $x_t$ 下，这张图最终属于好图的条件概率。由于所有样本的权重 $r + (1-r) = 1$，按全期望公式直接一加，你会发现一个的恒等式：

$$
v^{\text{old}} = \alpha v^+ + (1 - \alpha) v^-
$$

稍微移一下项：

$$
\alpha (v^+ - v^{\text{old}}) = (1 - \alpha)(v^{\text{old}} - v^-) \triangleq \Delta(x_t, c, t)
$$

**所以我们证明了**：在速度场空间里，$v^+$、$v^{\text{old}}$、$v^-$ 三个点**严格共线**（🙌）
* 顺着 $v^+ - v^{\text{old}}$ 走，是**“向好图靠拢”**；
* 顺着 $v^{\text{old}} - v^-$ 走，是**“离坏图远点”**；
* 它俩指向的是**完全同一个改进方向 $\Delta$**

因此，受到 CFG（Classifier-Free Guidance）的启发，DiffusionNFT 直接把我们想要学的新策略目标写成：

$$
v^*(x_t, c, t) := v^{\text{old}}(x_t, c, t) + \frac{1}{\beta}\Delta(x_t, c, t)
$$

其中 $\Delta$ 叫 **Reinforcement Guidance（强化引导）**，$\frac{1}{\beta}$ 就是引导强度。


### 2. 隐式参数化（一个网络同时拟合正反分布）：

但是这么做会发现新的问题：我们手头只有带噪样本和真实速度 $v$，并没有现成的 $v^+$ 和 $v^-$。

所以DiffusionNFT 选择了一种非常巧妙的设计**隐式参数化（Implicit Parameterization）**。**只训一个网络 $v_\theta$**，用它和冻结的旧策略 $v^{\text{old}}$ 做线性外推，拟合虚拟的正policy和负policy：

$$
v_\theta^+(x_t, c, t) := (1 - \beta)\,v^{\text{old}}(x_t, c, t) + \beta\,v_\theta(x_t, c, t) = v^{\text{old}} + \beta(v_\theta - v^{\text{old}})
$$

$$
v_\theta^-(x_t, c, t) := (1 + \beta)\,v^{\text{old}}(x_t, c, t) - \beta\,v_\theta(x_t, c, t) = v^{\text{old}} - \beta(v_\theta - v^{\text{old}})
$$

然后，把这两个虚拟速度塞进 **Flow Matching 均方误差 Loss** 里一起训：

$$
\mathcal{L}_{\text{NFT}}(\theta) = \mathbb{E}_{x_0 \sim \pi^{\text{old}},\, t,\, \epsilon} \Big[ r\,\big\|v_\theta^+(x_t, c, t) - v\big\|_2^2 + (1 - r)\,\big\|v_\theta^-(x_t, c, t) - v\big\|_2^2 \Big]
$$

![DiffusionNFT 前向加噪与正负双分支隐式参数化架构](/images/blog/diffusion-rl/03_diffusionnft_arch.png)
*▲ 图源：根据 DiffusionNFT (ICLR 2026 Oral) 论文原理重绘的前向加噪、隐式正负双分支参数化及三点共线几何示意图*

来，接下来对 $v_\theta$ 求个偏导：

注意到 $\frac{\partial v_\theta^+}{\partial v_\theta} = +\beta$，而 $\frac{\partial v_\theta^-}{\partial v_\theta} = -\beta$。令总 Loss 在每个状态 $(x_t, c, t)$ 上对 $v_\theta$ 的条件期望梯度等于 $0$：

$$
\mathbb{E}\Big[ r \cdot \beta(v_\theta^+ - v) - (1-r) \cdot \beta(v_\theta^- - v) \;\Big|\; x_t, c \Big] = 0
$$

把 $v_\theta^\pm = v^{\text{old}} \pm \beta(v_\theta - v^{\text{old}})$ 代进去展开（因为 $r + (1-r) = 1$，对称项直接合并）：

$$
\beta(v_\theta^* - v^{\text{old}}) = \mathbb{E}\big[(2r - 1)(v - v^{\text{old}}) \mid x_t, c\big]
$$

现在请看右边的期望，假设旧策略满足完美的前向一致性，即 $\mathbb{E}[v \mid x_t, c] = v^{\text{old}}$，再结合 $\mathbb{E}[rv \mid x_t, c] = \alpha v^+$ 和 $\mathbb{E}[r \mid x_t, c] = \alpha$：

$$
\text{右边} = 2\alpha v^+ - v^{\text{old}} - (2\alpha - 1)v^{\text{old}} = 2\alpha(v^+ - v^{\text{old}}) = 2\Delta
$$

把 $\beta$ 除过去，最优解出现了：

$$
v_\theta^*(x_t, c, t) = v^{\text{old}}(x_t, c, t) + \frac{2}{\beta}\Delta(x_t, c, t)
$$

### 3. 实际训练怎么办？NFT还有哪些路没走完？

这就是DiffusionNFT的数学原理，接下来我们看一下实际训练过程是怎么办的。

实际在训练的过程，不需要去显示计算这样两个正负速度（当然也算不出来），在训练过程中实际上就是使用EMA副本维护冻结旧的策略模型（no_grad 不传递梯度，这样在没更新的时候梯度不会消失），拿到 Rollout 出来的干净图 $x_0$ 和归一化权重 $r \in [0, 1]$ 后，实际训练的一步就是下面这几行 PyTorch 逻辑：

```python

# 1. 前向加噪（以 Rectified Flow 为例：x_t = (1 - t) * x_0 + t * eps）
t = sample_timesteps(batch_size)
eps = torch.randn_like(x_0)
x_t = (1 - t) * x_0 + t * eps
v_target = eps - x_0  # 单样本真实速度目标 v（不需要知道真实 v+ / v-）

# 2. 同一批 (x_t, t, c) 分别过一遍旧模型和新模型（各只需 1 次 Forward）
with torch.no_grad():
    v_old = old_model(x_t, t, c)
v_theta = model(x_t, t, c)

# 3. 用固定超参数 beta，直接线性拼出 v_pos (v_theta^+) 和 v_neg (v_theta^-)
v_pos = (1 - beta) * v_old + beta * v_theta   # = v_old + beta * (v_theta - v_old)
v_neg = (1 + beta) * v_old - beta * v_theta   # = v_old - beta * (v_theta - v_old)

# 4. 用 r 和 (1 - r) 同时加权算 MSE，反向传播只更新 model (v_theta)
loss_pos = ((v_pos - v_target) ** 2).mean(dim=(1, 2, 3))
loss_neg = ((v_neg - v_target) ** 2).mean(dim=(1, 2, 3))
loss = (r * loss_pos + (1 - r) * loss_neg).mean()

loss.backward()

```

那这个loss怎么办呢？

$$
\mathcal{L}_{\text{NFT}}(\theta) = \mathbb{E}_{x_0 \sim \pi^{\text{old}},\, t,\, \epsilon} \Big[ r\,\big\|v_\theta^+(x_t, c, t) - v\big\|_2^2 + (1 - r)\,\big\|v_\theta^-(x_t, c, t) - v\big\|_2^2 \Big]
$$

这个公式的意义在哪呢？

实际上我们手里只有旧策略 $\pi^{\text{old}}$ 采出来的样本 $x_0$，没法直接从 $\pi^+$ 和 $\pi^-$ 采样。所以训练时用重要性加权把对 $\pi^+ / \pi^-$ 的期望，等价改写成对 $\pi^{\text{old}}$ 的期望。按正负分布各自的占比 $Z^+(c)$ 和 $Z^-(c)$ 把两个 Flow Matching 损失加在一起：

$$
\begin{aligned} \mathcal{L}_{\text{NFT}}(\theta) &= Z^+(c)\,\mathbb{E}_{x_0 \sim \pi^+,\, t,\, \epsilon}\!\Big[\big\Vert{}v_\theta^+(x_t, c, t) - v\big\Vert{}_2^2\Big] + Z^-(c)\,\mathbb{E}_{x_0 \sim \pi^-,\, t,\, \epsilon}\!\Big[\big\Vert{}v_\theta^-(x_t, c, t) - v\big\Vert{}_2^2\Big] \\ &= \mathbb{E}_{x_0 \sim \pi^{\text{old}},\, t,\, \epsilon}\!\Big[\, Z^+(c) \cdot \frac{r(x_0, c)}{Z^+(c)}\,\big\Vert{}v_\theta^+ - v\big\Vert{}_2^2 \;+\; Z^-(c) \cdot \frac{1 - r(x_0, c)}{Z^-(c)}\,\big\Vert{}v_\theta^- - v\big\Vert{}_2^2 \,\Big] \\ &= \mathbb{E}_{x_0 \sim \pi^{\text{old}},\, t,\, \epsilon}\!\Big[\, r(x_0, c)\,\big\Vert{}v_\theta^+(x_t, c, t) - v\big\Vert{}_2^2 \;+\; \big(1 - r(x_0, c)\big)\,\big\Vert{}v_\theta^-(x_t, c, t) - v\big\Vert{}_2^2 \,\Big] \end{aligned}
$$

最难算的分母 $Z^+(c)$ 和 $Z^-(c)$ 恰好完全约掉了。这就让训练代码显的非常非常简单了。


好的，看完了训练和数学，接下来说说NFT有什么问题，这就要引出diffusionART了。

1. **单分支必崩**：理论上正分支和负分支都指着同一个改进方向 $\Delta$，但作者说一旦去掉负分支、只训正分支，在线训练**几乎瞬间坍缩**；
2. **离开 EMA 必崩**：如果每次迭代完，直接把最新权重硬同步给采样策略（严格 On-Policy，$\theta^{\text{old}} \leftarrow \theta$），训练会变得极其不稳定。必须靠软更新 EMA（$\theta^{\text{old}} \leftarrow \eta_i \theta^{\text{old}} + (1 - \eta_i)\theta$），而且 $\eta$ 换个任务、换个模型（比如从 SD3.5 换到 FLUX 或 13B 视频模型）就得重新炼丹精调，不然可能会疯狂震荡，或者早早卡死在平台期。

所以这就有了后面的DiffusionART的事情。

## 三、 从 DiffusionNFT 到 DiffusionART

**DiffusionART（Diffusion Reinforcement with Aggregation-First Reward Tilting，Wan et al., ICLR 2027）** 我认为堪称近几年 Diffusion RL 领域写的最好的分析论文了。他先分析了 DiffusionNFT 不稳定的真正元凶，然后反手给出了一个**零 EMA、零逐任务调参、在 HunyuanVideo-13B 上直接省下 12 倍 GPU 小时**的极简方法。

### 1. 在梯度里面的Forward-Reverse Consistency Force

我们在上一节推导 DiffusionNFT 最优解时，我们默认成立了一个假设：

$$
\mathbb{E}[v \mid x_t, c] \stackrel{?}{=} v^{\text{old}}(x_t, c, t)
$$

**而DiffusionART认为，真实训练里这是不成立的**

首先，你要知道我们的训练样本 $x_0$ 是用**有限步数的反向采样器**一步步去噪采出来的，把这批反向采出的终点 $x_0$ 重新前向加噪回状态 $s_t$ 后，它诱导出的理想前向v $\mathbb{E}[u_t \mid s_t]$（DiffusionART 记前向目标为 $u_t = x_0 - \epsilon$），和模型原本在 $s_t$ 处输出的反向速度 $v^{\text{old}}(s_t)$ 之间，存在一个**Consistency Gap**：

$$
e(s_t) \triangleq \mathbb{E}[u_t \mid s_t] - v^{\text{old}}(s_t) \neq 0
$$


记当前状态的平均好图概率为 $q = \mathbb{E}[r \mid s_t]$，并记奖励和目标速度的协方差为 $g = \text{Cov}(r, u_t \mid s_t)$（注意：**$g$ 才是我们真正想要的纯粹 Reward 改进方向**，奖励高对应的速度往前推，奖励低对应的速度往后拽）。

根据协方差定义 $\mathbb{E}[r u_t \mid s_t] = g + q\,\mathbb{E}[u_t \mid s_t]$，重新算一遍刚才那个右端期望：

$$
\begin{aligned}
\mathbb{E}\big[(2r - 1)(u_t - v^{\text{old}}) \mid s_t\big]
&= 2\mathbb{E}[r u_t \mid s_t] - \mathbb{E}[u_t \mid s_t] - (2q - 1)v^{\text{old}} \\
&= 2g + (2q - 1)\big(\mathbb{E}[u_t \mid s_t] - v^{\text{old}}\big) \\
&= \underbrace{2g}_{\text{纯净的奖励引导}} + \underbrace{(2q - 1)e}_{\text{隐藏的前向-反向一致性力}}
\end{aligned}
$$

这就是 DiffusionART 论文里对NFT的数学分析：

$$
F_{\text{NFT}}(s_t) = 2g + (2q - 1)e
$$

**所以，你知道了吗？**：
* **为什么单开正分支会立刻崩？** 因为只开正分支时，多出来的幽灵项是 $+q\,e$（符号恒正，毫无抵消），模型全被幽灵力拉去强行拟合自己采样器的误差。
* **为什么正负双分支一起开能勉强稳住？** 因为正分支塞进一个 $+q\,e$，负分支塞进一个 $-(1-q)\,e$，俩股力撞在一起变成了 $(2q-1)e$——**碰巧在 $q = 0.5$ 时互相抵消**
* **那为什么还是会卡死、会震荡？** 你可以在整个 Batch 上把奖励居中让全局均值等于 $0.5$，但你不可能保证**每一个带噪状态 $s_t$** 的条件均值 $q = \mathbb{E}[r \mid s_t]$ 都恰好等于 $0.5$！于是，无数残留的 $(2q-1)e$ 经过梯度聚合后稀释真正的奖励信号 $g$——这就是 DiffusionNFT 在大模型（FLUX、HunyuanVideo）上经常早早平台期卡死、或者突然训飞的原因。


### 2. EMA可以稳训练的原因是？

所以这里有人其实在上一节就有疑问，**EMA 到底干了啥？**

作者做了个消融实验：用 EMA 策略去采 Off-Policy 数据，但我把 Loss 里的参考锚点 $v^{\text{old}}$ 撤掉结果训练还是会崩，说明 Off-Policy 数据本身不是问题。

真相藏在初中生都会的**平方展开**里。设当前模型的输出偏移为 $d = v_\theta - v^{\text{old}}$，真实目标偏移为 $h = u_t - v^{\text{old}}$。把 DiffusionNFT 的 Loss 展开：

为了少抄几遍符号，先给两个“相对旧锚点的偏移量”起个简称（这里 $u_t$ 是前向加噪的目标速度；如果前文记作 $v$ 就直接替换）：
* **模型输出偏移（漂移量）**：$d \triangleq v_\theta - v^{\text{old}}$（新模型比冻结锚点偏了多少）
* **目标速度偏移**：$h \triangleq u_t - v^{\text{old}}$（真实加噪目标比冻结锚点偏了多少）

回想 DiffusionNFT 的正负分支 $v_\theta^\pm = v^{\text{old}} \pm \beta(v_\theta - v^{\text{old}}) = v^{\text{old}} \pm \beta d$，两边同时减去 $u_t$，$v^{\text{old}}$ 就直接抵消了：
$$
v_\theta^+ - u_t = \beta d - h, \qquad v_\theta^- - u_t = -\beta d - h
$$

代进 DiffusionNFT 的 Loss 里把平方项暴力展开：
$$
\begin{aligned}
\mathcal{L}_{\text{NFT}}
&= \mathbb{E}\Big[ r\,\|\beta d - h\|_2^2 + (1 - r)\,\|-\beta d - h\|_2^2 \Big] \\
&= \mathbb{E}\Big[ \underbrace{\beta^2 \|d\|_2^2}_{\text{二次回复项（橡皮筋）}} - \underbrace{2\beta(2r - 1)\langle d, h \rangle}_{\text{一次线性项（引导 + 幽灵力）}} + \underbrace{\|h\|_2^2}_{\text{常数}} \Big]
\end{aligned}
$$

重点盯紧第一项 $\beta^2 \|d\|_2^2$：
* 对上面展开式**里的单样本项**关于 $d$（等价于关于 $v_\theta$）求负梯度，得到输出空间的更新力：$2\beta(2r - 1)h - 2\beta^2 d$。
* 刚起步（$d = 0$，即 $v_\theta = v^{\text{old}}$）时，$-2\beta^2 d$ 严格为 $0$
* 一旦模型跑偏（$d \neq 0$），第一项对应的 $-2\beta^2 d$ 就会产生一股**回复力（Restoration Force）**，把 $v_\theta$ 往 $v^{\text{old}}$ 拉回。

**这下明白了**：
* 为什么严格 On-Policy（每次更新一步就立马把 $v^{\text{old}} \leftarrow v_\theta$）会崩？因为每次更新后，$d$ 就被清零了
* **EMA 的真正作用，是让 $v^{\text{old}}$ 慢半拍，人为留住一个非零漂移量 $d$**
* 悲剧的是，回复力虽然在单样本上看很小，但所有样本的回复方向是一致的，而奖励引导在不同状态上却不一致（实验里不调好节奏，达到同样 OCR 0.9 要多花 **15.2 倍** 步数）。所以用 EMA 滞后太小拉不住、滞后太大直接拖死收敛，只能每个任务苦哈哈地玄学调参。

### 3. DiffusionART怎么做的？

那DiffusionART 直接把“反向过程采样的真实状态”和“前向过程无需似然的 MSE 回归”的优点结合了：

#### 一：Aggregation-First Reward Tilting（先聚合，再回归）——从构造上干掉$e$
既然逐样本回归会被残余的 $(2q-1)e$ 污染，前向重加噪还会造出前向-反向错配，DiffusionART 干脆**直接在反向 Rollout 真正走过的状态上训练**。
对于同一个 Prompt $c$ 采样出来的一组干净终点 $\{x_0^{(k)}\}$ 和对应奖励 $\{R^{(k)}\}$，**先算聚合协方差，再做 RMS 归一化**，提炼出一个全组共享的、干净无偏的指引方向 $G(c)$：

$$
G(c) = \frac{\overline{\text{Cov}}(R, x_0 \mid c)}{\text{RMS}\big(\overline{\text{Cov}}(R, x_0 \mid c)\big)}
$$

（若协方差为零，则 $G(c) = 0$）。

然后，直接给冻结旧策略加上这个方向，拼出一个固定的回归目标 $v^{\text{old}} + G$，拿最朴素的 MSE 去拟合：

$$
\mathcal{L}_{\text{ART}}(\theta) = \big\| v_\theta - (v^{\text{old}} + G) \big\|_2^2
$$

你看它的输出空间负梯度（更新方向）：

$$
-\nabla_{v_\theta}\mathcal{L}_{\text{ART}} \propto (v^{\text{old}} + G) - v_\theta = G - d
$$

**所以** 公式里连 $u_t$ 的影儿都没了，那个折磨了 DiffusionNFT 一整年的前向-反向一致性力 $e$，**压根就不存在于构造之中** 😎

#### 二：Drift-Adaptive Restoration（两步互不相交 Minibatch 更新）

DiffusionART 给出了一招堪称工业美学的极简操作——**用同一个冻结锚点 $v^{\text{old}}$，在两个互不相交（Disjoint）的 Minibatch 上连续做两次 MSE 更新**：

1. **第一次更新**（此时刚起步，$v_\theta = v^{\text{old}}$，漂移 $d = 0$）：输出空间的更新方向就是纯粹的 **$G$**，毫无阻力，大步流星朝着高 Reward 迈进，顺手造出一个适度的真实漂移 $d$。
2. **第二次更新**（锚点 $v^{\text{old}}$ 依然冻结不动，此时 $d \neq 0$）：输出空间的更新方向自动变成了 **$G - d$**，一边继续跟着新 Batch 的奖励指引 $G$ 走，一边刚好按照你第一步迈出去的幅度 $d$，施加一记**漂移自适应的回复拉力**

这两步一走完，直接同步锚点进入下一轮 Rollout，**EMA 衰减率 $\eta$ free了**

![DiffusionART 聚合优先与无 EMA 两步回复架构](/images/blog/diffusion-rl/05_diffusionart_arch.png)
*▲ 图源：根据 DiffusionART (arXiv:2610.12572) 论文原理重绘的聚合优先倾斜（Aggregation-First Tilting）与两步互不相交 Minibatch 无 EMA 自适应回复示意图*

顺便一提，因为 DiffusionART 把信用分配（Credit Assignment）和一致性噪声理得太顺了，论文还顺手白嫖了两个的玩法：
* **DiffusionART-Pairwise**：连标量打分器都不需要，直接喂两两偏好对比（Pairwise）标签替换权重，照样跑得飞快；
* **DiffusionART-Flash**：训练时不用遍历全部去噪时间步，极端情况下**只训第一个时间步（$t=1$）**（其实是不在早期去噪步训练会崩😂）

---

## 四、 总结：回顾被 Diffusion RL 折磨的心路历程😇

最后，我把这一路的被他这个数学折磨的历程浓缩成一张“三代演进图鉴”，再看 Diffusion RL 论文：

![Diffusion RL 三代范式演进路线图](/images/blog/diffusion-rl/06_diffusion_rl_roadmap.png)
*▲ 图源：Diffusion RL 三代演进全景路线图（从反向 MDP 到前向隐式参数化，再到聚合优先无 EMA 回复）*


虽然扩散模型大概率还会继续被纯文本大佬们调侃“不好 Scale”，但至少在 Diffusion RL 这块自留地里，从 Flow-GRPO 到 DiffusionNFT 再到 DiffusionART，这条优雅的路线，确实值得我当一次心甘情愿的“受害者”hh。

---

### 参考资料与出处清单（References）

1. **DiffusionNFT**: Zheng, K., Chen, H., et al. (NVlabs / Tsinghua). *DiffusionNFT: Online Diffusion Reinforcement with Forward Process*. ICLR 2026 Oral, arXiv:2509.16117.
2. **DiffusionART**: Wan, Z., et al. *DiffusionART: Efficient, Stable and Scalable Reinforcement of Diffusion Models*. arXiv:2610.12572 (2026).
3. **MixGRPO**: Li, J., et al. *MixGRPO: Unlocking Flow-based GRPO Efficiency with Mixed ODE-SDE*. arXiv:2507.21802.
4. **DiffusionART Official Project Page & Code**: `vanzll.github.io/diffusionart-project` / `github.com/vanzll/DiffusionART`.

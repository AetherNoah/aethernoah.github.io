---
title: Q-Former：让视觉特征学会“回答问题”
description: 我用一张图梳理 BLIP-2 的两阶段训练，以及 32 个查询如何把图像编码器和语言模型接起来。
date: 2026-05-30
category: 多模态学习
image: /images/blog/blip2-paper-figure1.png
---

把一张图片交给大语言模型，中间那道坎是什么？图像编码器输出的是一长串视觉特征，语言模型接收的却是文本 token。BLIP-2 的回答很简洁：不用把两端都重新训练一遍，先训练一个小一些的接口，让它从视觉特征里挑出语言模型用得上的信息。

这个接口就是 **Q-Former**，全名 Querying Transformer。可以把它想成一组会主动“提问”的查询：图像特征是可供查阅的资料，查询通过交叉注意力读取资料，最后形成一份紧凑的视觉摘要。

![BLIP-2 原论文图 1：Q-Former 衔接图像编码器和大型语言模型的两阶段预训练框架](/images/blog/blip2-paper-figure1.png)

*图 1：转载自 Li 等人发表于 ICML 2023 的 BLIP-2 论文 Figure 1，依据 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用；图片裁切自论文首页以便单独展示，图本身未改绘。* [论文原文](https://proceedings.mlr.press/v202/li23q.html)。

## 先看整体：冻结两端，训练中间

BLIP-2 的出发点是计算成本。训练视觉语言模型时，如果图像编码器、语言模型和跨模态部分一起更新，训练代价会很高。BLIP-2 因此使用预训练好的**冻结图像编码器**和**冻结语言模型**，主要训练中间的 Q-Former；第二阶段还会训练一个线性投影层，把 Q-Former 的输出映射到语言模型所需的维度。

这里的“冻结”说的是训练时不更新这些预训练模型的参数，不代表它们不参与前向计算。图像编码器仍负责把图片变成视觉特征，语言模型仍负责生成文本。

## Q-Former 如何压缩视觉信息

Q-Former 以 BERT-base 初始化，交叉注意力层则随机初始化。论文中的配置包含 **32 个可学习查询**，每个查询的维度是 768；Q-Former 总计约 **1.88 亿参数**，其中也包括查询参数。它不是把全部图像 patch 直接拼进语言模型，而是让这 32 个查询通过交叉注意力读取图像特征，得到较短的一组表示。

结构上，Q-Former 的查询和文本 token 共用 Transformer 的自注意力层；交叉注意力层插在部分 Transformer block 中，让查询能够读取冻结图像编码器输出。自注意力掩码会根据训练目标改变，因此查询与文本在不同任务中能看到的内容不同。

这也是我觉得 Q-Former 最值得记住的地方：它不是“把图片翻译成文字”的独立模型，而是一个**受任务约束的信息瓶颈**。查询得学会把视觉内容压缩到有限的表示里，同时留下对图文对齐或文本生成有用的信息。

## 第一阶段：用三个目标训练查询

第一阶段把 Q-Former 接到冻结图像编码器上，用图文数据训练视觉—语言表示。论文联合使用三个目标；它们分别从对齐、判别和生成角度约束同一组查询。

- **ITC，图文对比学习**：让匹配的图片和文本靠近，让不匹配的配对远离。文本侧使用 `[CLS]` 表示；图像侧有多个查询表示，因此分别计算查询与文本的相似度，再取最高值作为图文相似度。这里使用单模态注意力掩码，避免查询和文本在编码时互相泄露信息。
- **ITM，图文匹配**：判断图片与文本是否匹配。这个目标允许查询与文本双向交互；每个查询都会产生匹配预测，最后对查询预测取平均。训练中也使用 hard negative mining，让模型面对更难区分的负例。
- **ITG，图像条件文本生成**：给定图像生成文本。查询不能读取文本，文本 token 可以读取查询和之前的文本 token。这样，文本要想生成得贴合图像，就必须依赖查询传来的视觉信息。

三个目标各有侧重：ITC 学全局相似性，ITM 学配对判断，ITG 则要求查询提供足以支持生成的视觉条件。它们共同训练出一组可供后续语言模型使用的查询表示。

## 第二阶段：把查询接到语言模型

第一阶段学好查询后，BLIP-2 接入一个冻结的大语言模型，并继续冻结图像编码器。Q-Former 读取图像后产生查询表示，再通过**线性投影**映射到语言模型的输入维度，作为视觉提示送入语言模型。此阶段训练 Q-Former 和投影层，让视觉提示能配合语言模型完成生成。

具体接法取决于语言模型结构。对于 OPT 这类 decoder-only 模型，视觉表示作为前缀提示；对于 Flan-T5 这类 encoder–decoder 模型，则接到编码器侧的输入。语言模型本身负责把这些视觉条件转成自然语言输出。

所以，Q-Former 并没有绕开适配层：投影层仍然存在。它解决的是如何先把大量视觉特征筛成一组紧凑表示，再把这组表示接入冻结的语言模型。

## 从代码看查询怎样读取图像

下面这个精简的 PyTorch 模块保留了结构示例的重点：**可学习的 query 作为 Query，图像编码器输出作为 Key 和 Value**。这样查询通过交叉注意力读取视觉特征，而不是把图像 patch 和 query 直接拼成一串 token。

```python
import torch
import torch.nn as nn


class QueryToImage(nn.Module):
    """用一组可学习查询，从冻结图像编码器的特征中读取信息。"""

    def __init__(
        self,
        image_feature_dim=1024,
        num_queries=32,
        hidden_dim=768,
        num_heads=8,
    ):
        super().__init__()
        self.query_tokens = nn.Parameter(
            torch.randn(1, num_queries, hidden_dim) * 0.02
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            kdim=image_feature_dim,
            vdim=image_feature_dim,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, image_features):
        # image_features: [batch, patches, 1024]
        batch_size = image_features.shape[0]
        queries = self.query_tokens.expand(batch_size, -1, -1)

        visual_context, _ = self.cross_attention(
            query=queries,
            key=image_features,
            value=image_features,
            need_weights=False,
        )
        queries = self.norm1(queries + visual_context)
        queries = self.norm2(queries + self.ffn(queries))
        return queries


# 假设图像编码器输出 [batch, patches, 1024] 的特征
image_features = torch.randn(2, 257, 1024)
query_block = QueryToImage()
query_outputs = query_block(image_features)
print(query_outputs.shape)  # torch.Size([2, 32, 768])
```

`query_tokens` 是会随训练更新的查询参数；交叉注意力让每个查询从所有图像 patch 中读取信息；输出的 `[batch, 32, 768]` 则是压缩后的查询表示。

这段代码**只演示 Q-Former 的查询—图像交叉注意力核心，不是完整的 BLIP-2 实现**。论文中的 Q-Former 还包含与文本共享的自注意力层、交错插入的交叉注意力层、不同任务使用的注意力掩码，以及 BERT-base 初始化。它们共同构成前文介绍的 ITC、ITM 和 ITG 训练过程。完整模型可以直接使用 [Hugging Face Transformers 的 BLIP-2 实现](https://huggingface.co/docs/transformers/model_doc/blip-2)。

## 记住这一点就够了

Q-Former 的核心不是“32 个 token 就能装下整张图片”，而是：**用少量可学习查询，从冻结视觉模型的输出中提取与语言任务相关的信息，再将这些信息交给冻结语言模型。**

它用一段可训练的跨模态接口，把两个已经很强的单模态模型接起来。理解这个接口，也就抓住了 BLIP-2 高效预训练策略的主线。

### 参考

Li, J., Li, D., Savarese, S., & Hoi, S. (2023). [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://proceedings.mlr.press/v202/li23q.html). *Proceedings of ICML 2023*.

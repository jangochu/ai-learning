# Transformer 架构深度解析

> 创建日期：2026-06-02
> 主题：从 RNN 到现代 LLM 的"地基"——一篇讲透 Transformer
> 适合：已经知道 Transformer 名字、但说不清 RoPE/GQA/MLA 区别的人

---

## 📌 为什么单独写这一篇

> Transformer 是 **所有现代 LLM 的地基**。
>
> 不管你做预训练、后训练还是 Agent,只要你绕不开 KV Cache、上下文长度、推理速度、显存占用,你就绕不开 Transformer 的细节。

时间线一览(为什么 Transformer 是必然产物):

```
2014 ── RNN/LSTM/GRU       序列建模主流,但不能并行、长距离遗忘
   │
2015 ── Attention 机制       Bahdanau,用于 Seq2Seq
   │
2017 ── Transformer          《Attention Is All You Need》— 抛弃 RNN
   │
2018 ── BERT / GPT-1         Encoder-Only 与 Decoder-Only 两条路
   │
2020 ── GPT-3                Decoder-Only + Scaling Law 一战封神
   │
2023 ── LLaMA / Qwen         RoPE + RMSNorm + SwiGLU + GQA = 现代标配
   │
2024 ── DeepSeek-V2/V3       MLA(KV Cache 革命) + MoE 极致工程
```

---

## 一、从 RNN 到 Transformer:动机

### 1.1 RNN 的两大原罪

```
RNN 计算图(时间步串行):
  h₁ ──→ h₂ ──→ h₃ ──→ h₄ ──→ ...
   ↑      ↑      ↑      ↑
  x₁     x₂     x₃     x₄
```

| 痛点 | 表现 |
|---|---|
| **无法并行** | h₂ 必须等 h₁ 算完,GPU 算力浪费 |
| **长距离梯度消失/爆炸** | 100 步以前的信息基本传不到当前 |
| **状态瓶颈** | 整个历史压缩成一个 hidden vector,信息有损 |

### 1.2 Attention 的核心洞察

> **让每个位置直接"看到"序列中的所有位置,而不是经过中间状态层层传递。**

```
Self-Attention 计算图(全连接):
  y₁ ←── (x₁,x₂,x₃,x₄)
  y₂ ←── (x₁,x₂,x₃,x₄)
  y₃ ←── (x₁,x₂,x₃,x₄)   ← 所有 y 可并行计算
  y₄ ←── (x₁,x₂,x₃,x₄)
```

代价:计算复杂度从 RNN 的 O(n·d²) 变成 O(n²·d)——这也是后面所有"长上下文优化"的根源问题。

---

## 二、整体架构:三种范式

```
   ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
   │ Encoder-Decoder │    │  Encoder-Only   │    │  Decoder-Only   │
   │   (原 T 论文)    │    │     (BERT)      │    │  (GPT/LLaMA)    │
   ├─────────────────┤    ├─────────────────┤    ├─────────────────┤
   │  双向 Encoder    │    │  双向 Encoder    │    │  单向 Decoder    │
   │       ↓         │    │       ↓         │    │  (Causal Mask)   │
   │  单向 Decoder    │    │   [CLS] 输出     │    │  自回归生成      │
   ├─────────────────┤    ├─────────────────┤    ├─────────────────┤
   │   翻译/Seq2Seq   │    │ 分类/抽取/NLU    │    │  生成式 LLM      │
   │   T5、BART       │    │ BERT、RoBERTa    │    │  GPT、LLaMA、Qwen │
   └─────────────────┘    └─────────────────┘    └─────────────────┘
```

**为什么现代 LLM 几乎全是 Decoder-Only?**
1. 一个 next-token-prediction 目标即可覆盖所有任务(分类、抽取、翻译皆可改写为生成)
2. 训练目标统一 → 数据利用率高 → Scaling 更顺
3. 推理阶段天然支持流式输出
4. KV Cache 让自回归推理可加速

---

## 三、核心组件逐个拆解

### 3.1 Tokenization & Embedding

把字符串变成模型能吃的数字。

```
"Hello world"
   │ tokenize (BPE)
   ↓
[15043, 3186]                  ← token ids(整数)
   │ Embedding 查表 (V × d)
   ↓
[[0.12, -0.34, ...],            ← 形状 [seq_len, d_model]
 [0.88,  0.05, ...]]
```

| 算法 | 代表 | 特点 |
|---|---|---|
| **BPE** (Byte Pair Encoding) | GPT 系列 | 从字节合并,词表稳定,中英文都不错 |
| **WordPiece** | BERT | 类似 BPE,合并准则略不同 |
| **SentencePiece** | LLaMA、T5 | 直接在原始字节流上跑,语言无关 |

**词表大小**:典型 32K~200K。太小→序列太长;太大→Embedding 矩阵爆炸。

### 3.2 位置编码 (Positional Encoding)

**为什么需要**:Self-Attention 是**置换不变**的——把 "我打你" 和 "你打我" 的 token 顺序打乱,输出会一样。必须显式注入位置信息。

#### 三大派别对比

| 派别 | 代表模型 | 注入方式 | 外推性 | 现状 |
|---|---|---|---|---|
| **Sinusoidal** | 原论文 / GPT-2 | 加到 Embedding 上 | 差 | 已淘汰 |
| **Learned** | BERT / GPT-3 | 可学习的位置 Embedding | 极差 | 已淘汰 |
| **RoPE** | LLaMA / Qwen / DeepSeek | 旋转 Q、K 向量 | 好,可外推 | **现代主流** ✅ |
| **ALiBi** | MPT / BLOOM | 在 Attention 分数上加线性偏置 | 极好 | 少数派 |

#### Sinusoidal 公式(原论文)

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```
每个维度对应一个不同频率的正弦波,模型可通过线性组合学到"相对位置"。

#### RoPE 的核心思路(为什么它赢了)

不再"加"位置,而是**把 Q 和 K 向量按位置进行旋转**:

```
旋转后:Q'_m · K'_n 的内积 = f(Q_m, K_n, m - n)
```

也就是说,attention 分数天然只依赖 **相对位置 (m-n)**,不依赖绝对位置。
带来三个好处:
1. **相对位置感知**——和 NLP 任务本质契合
2. **外推性好**——训练时 4K,推理时硬上 32K 也能凑合(配合 NTK/YaRN 等技巧后更好)
3. **不增加参数**——纯几何操作

#### ALiBi(顺带一提)

直接在 attention 分数矩阵上减一个跟距离成正比的惩罚:`score -= m·|i-j|`。
长度外推几乎是免费的,但表达能力略弱,主流被 RoPE 取代。

---

### 3.3 Self-Attention(核心中的核心)

每个 token 拿三个向量参与计算:Q(Query 查)、K(Key 被查)、V(Value 内容)。

```
对每个输入 x:
  Q = x · W_Q        (我想找什么)
  K = x · W_K        (我能被怎么找到)
  V = x · W_V        (我能贡献什么信息)

Attention(Q, K, V) = softmax( Q · Kᵀ / √d_k ) · V
                       ─────────────────       ───
                       注意力分数矩阵           加权求和
```

#### 直观理解

- `Q · Kᵀ`:每个 token 的 Q 向量与所有 token 的 K 向量做内积 → 得到一张 n×n 的"亲和度矩阵"
- `softmax`:归一化为概率分布(每行和=1)
- `· V`:用这个概率分布对 V 加权求和 → 输出

**人话**:每个位置去"询问"序列中所有位置——"我跟你有多相关?"——然后按相关性加权汇总信息。

#### 为什么要除以 √d_k?

当 d_k(单头维度)很大时,Q·Kᵀ 的方差会变大 → softmax 会饱和到 one-hot → 梯度消失。
除以 √d_k 把方差控制在 O(1),让 softmax 维持柔和分布。

#### Causal Mask(Decoder 必备)

```
注意力矩阵(4 个 token,√ 表示可见):
                          看到的位置 →
       t₁    t₂    t₃    t₄
  t₁ [ √    ─    ─    ─ ]       ← t₁ 只能看到自己
  t₂ [ √    √    ─    ─ ]       ← t₂ 看到 t₁, t₂
  t₃ [ √    √    √    ─ ]
  t₄ [ √    √    √    √ ]
```

实现:把上三角填成 -∞,经过 softmax 就变成 0。
作用:防止训练时偷看未来,让"预测下一个 token"的目标在数学上成立。

#### Multi-Head Attention

把 d_model 切成 h 份(典型 h=8/16/32/...),每份独立做 attention,最后拼回来。

```
d_model = 4096, num_heads = 32  →  d_k = 4096/32 = 128
```

**为什么要多头**:不同子空间可捕捉不同关系——有的头关注语法、有的关注共指、有的关注语义。

---

### 3.4 Attention 变体演化(KV Cache 救命史)

推理时每生成一个新 token 都要重算所有历史 token 的 K/V → 极慢。
**KV Cache**:把已算过的 K/V 存下来,新 token 只算自己的 → 时间从 O(n²) 降到 O(n)。
但 KV Cache **占显存**——尤其在长上下文场景下会爆炸。
下面这些变体就是为了**省 KV Cache 显存**:

| 变体 | 出处 | 思路 | KV 显存 | 代表模型 |
|---|---|---|---|---|
| **MHA** | 原论文 (2017) | 每个 Head 独立 K/V | 1× | GPT-3、原版 LLaMA |
| **MQA** | PaLM (2022) | **所有 Head 共享 1 组 K/V** | 1/h × | PaLM、Falcon |
| **GQA** | LLaMA-2 (2023) | Head 分 g 组,组内共享 K/V | g/h × | **LLaMA-2/3、Qwen2、Mistral** ✅ |
| **MLA** | DeepSeek-V2 (2024) | **低秩压缩 K/V**,推理时再解压 | 极小 (~1/16) | DeepSeek-V2/V3 |

```
ASCII 直观对比(假设 4 个 Head):

MHA:  H1[K,V]  H2[K,V]  H3[K,V]  H4[K,V]    ← 4 套 K/V
MQA:  H1─┐   H2─┤  H3─┤  H4─┘ [K,V]         ← 1 套 K/V,信息瓶颈
GQA:  H1,H2─[K,V]   H3,H4─[K,V]              ← 2 套(g=2),折中
MLA:  低秩潜变量 c (维度<<d)  ←  推理时解压回 K,V
```

**结论**:
- 工程实践默认选 **GQA**(性价比最高,主流模型基本都用)
- 追求极致 KV 压缩 → 看 **MLA**(DeepSeek 路线)

---

### 3.5 FFN(Feed-Forward Network)

每个 Transformer Block 里,Attention 之后跟一个 FFN(也叫 MLP),对每个位置**独立**做非线性变换:

```
FFN(x) = W₂ · σ(W₁ · x + b₁) + b₂

  x ∈ ℝᵈ
  W₁ ∈ ℝ^(d × d_ff)    通常 d_ff = 4d
  W₂ ∈ ℝ^(d_ff × d)
```

**容易被忽略的事实**:FFN 一般占模型总参数的 **2/3**(因为 d_ff = 4d,而 Attention 部分参数主要是 Q/K/V/O 四个 d×d 矩阵)。

#### 激活函数演化

| 激活 | 公式(粗略) | 出处 |
|---|---|---|
| **ReLU** | max(0, x) | 原论文 |
| **GeLU** | x · Φ(x) (高斯 CDF 加权) | BERT、GPT-2/3 |
| **SwiGLU** | (Swish(W₁x)) ⊙ (W₃x) (门控 + Swish) | **LLaMA、Qwen、DeepSeek** ✅ |

SwiGLU 引入额外参数(W₃),实测涨点明显,目前是事实标准。

---

### 3.6 LayerNorm vs RMSNorm

#### LayerNorm(原 Transformer)

```
LN(x) = γ · (x - μ) / √(σ² + ε) + β

  μ, σ: 对最后一维计算均值和方差
  γ, β: 可学习的缩放和偏移
```

#### RMSNorm(LLaMA 之后的现代主流)

```
RMS(x) = √(mean(x²) + ε)
RMSNorm(x) = γ · x / RMS(x)
```

**去掉了中心化(减均值)和偏移项 β**。
为什么?
1. **更快**——少算一个均值,工程效率显著提升
2. **效果不掉**——经验上跟 LayerNorm 几乎一样
3. **更稳**——尤其在大模型上

#### Pre-Norm vs Post-Norm

```
Post-Norm(原论文):              Pre-Norm(现代主流):
  out = LN(x + SubLayer(x))          out = x + SubLayer(LN(x))
```

| 维度 | Post-Norm | Pre-Norm |
|---|---|---|
| 训练稳定性 | 差,深层易崩 | **好**,可以堆很深 |
| 收敛速度 | 慢,需要 warmup | 快 |
| 现代用法 | 已淘汰 | **标准** ✅ |

---

### 3.7 残差连接(Residual)

```
x ─────────────┐
 │             │
 ▼             │
SubLayer ──→ (+) ──→ out
```

> 没有残差,Transformer 堆几层就完蛋。

作用:
1. **梯度高速公路**——反向传播时梯度可直接绕过 SubLayer,避免深层网络梯度消失
2. **信息保真**——SubLayer 只学"增量",原始信息原样保留
3. 让"深度可扩展"——GPT-3 96 层、Qwen3 80 层都靠它

---

## 四、完整数据流(Decoder-Only)

```
              ┌─────────────────────────┐
   tokens ──→ │   Token Embedding       │
              └─────────────────────────┘
                          │
                          ▼  (无显式位置嵌入,RoPE 在 Attention 内部生效)
              ┌─────────────────────────┐
              │   Transformer Block × N │
              │  ┌───────────────────┐  │
              │  │   RMSNorm         │  │
              │  │       ↓           │  │
              │  │   Self-Attn(GQA) │  │ ← 在 Q,K 上做 RoPE
              │  │       ↓           │  │
              │  │  ─── + Residual ──│  │
              │  │       ↓           │  │
              │  │   RMSNorm         │  │
              │  │       ↓           │  │
              │  │   FFN (SwiGLU)    │  │
              │  │       ↓           │  │
              │  │  ─── + Residual ──│  │
              │  └───────────────────┘  │
              └─────────────────────────┘
                          │
                          ▼
              ┌─────────────────────────┐
              │   Final RMSNorm         │
              └─────────────────────────┘
                          │
                          ▼
              ┌─────────────────────────┐
              │   LM Head (Linear → V)  │   通常与 Token Embedding 权重绑定
              └─────────────────────────┘
                          │
                          ▼
                      logits / softmax
                          │
                          ▼
                     采样下一个 token
```

---

## 五、训练 vs 推理:同一个模型,两种工作模式

### 5.1 训练阶段(Teacher Forcing)

```
输入:  "我 喜欢 大 模型"
目标:  "喜欢 大 模型 <eos>"
```

整个序列一次前向,**Causal Mask** 保证每个位置的输出只依赖左侧 token → 一次性算出每个位置的 loss → 训练极高效。

### 5.2 推理阶段(自回归生成)

```
"我" → 生成 "喜欢"
"我 喜欢" → 生成 "大"
"我 喜欢 大" → 生成 "模型"
"我 喜欢 大 模型" → 生成 "<eos>"
```

#### KV Cache 与 Prefill / Decode 两阶段

| 阶段 | 计算量 | 瓶颈 |
|---|---|---|
| **Prefill(填充)** | 一次性算完所有 prompt 的 K/V → 缓存 | **算力瓶颈**(并行度高) |
| **Decode(解码)** | 每步只算 1 个新 token 的 Q,与缓存的 K/V 算 attention | **显存带宽瓶颈**(并行度低) |

> 这就是为什么"输入长 = 慢,输出长 = 更慢"——也是 vLLM、SGLang 等推理引擎要解决的核心问题。

#### 采样策略

| 策略 | 描述 | 何时用 |
|---|---|---|
| **Greedy** | 永远取概率最大 | 翻译、确定性任务 |
| **Top-k** | 在概率 Top-k 内归一化后采样 | 平衡 |
| **Top-p (Nucleus)** | 累积概率 > p 的最小集合内采样 | **创意写作主流** |
| **Temperature T** | logits ÷ T 再 softmax;T 越大越随机 | 与上面组合使用 |

---

## 六、现代主流架构对比

| 模型 | Attention | 位置编码 | Norm | 激活 | 备注 |
|---|---|---|---|---|---|
| **GPT-3** (2020) | MHA | Learned | LayerNorm | GeLU | 经典老款 |
| **LLaMA-2** (2023) | GQA | RoPE | RMSNorm | SwiGLU | "现代标配"诞生 |
| **Qwen2.5** (2024) | GQA | RoPE | RMSNorm | SwiGLU | LLaMA 系架构 |
| **Mistral-7B** (2023) | GQA + SWA | RoPE | RMSNorm | SwiGLU | 滑动窗口注意力 |
| **DeepSeek-V3** (2024) | **MLA** | RoPE | RMSNorm | SwiGLU + **MoE** | KV 极致压缩 + 专家混合 |

> 可以这样记:**「LLaMA-2 之后,正确答案就基本统一了」**:RoPE + RMSNorm + SwiGLU + GQA + Pre-Norm。
> 真正在创新的只剩**注意力变体**(MLA)和**MoE**(稀疏激活)两条主线。

---

## 七、复杂度与瓶颈

### 7.1 时间复杂度

```
Attention:  O(n² · d)        ← 序列长度 n 平方爆炸
FFN:        O(n · d²)         ← 与 n 线性
```

当 n 很大时(长文档、Agent 长上下文),Attention 是主要瓶颈。

### 7.2 显存瓶颈:KV Cache

```
KV Cache 显存 = 2(K,V) × n × L(层数) × h_kv(KV 头数) × d_h × precision
```

举例:LLaMA-2 70B,n=32K,fp16
→ 约 **20+ GB**(只是 KV Cache,模型本身权重还要单独占)

### 7.3 长上下文的优化方向

| 方向 | 代表方案 | 思路 |
|---|---|---|
| **算子优化** | FlashAttention v1/v2/v3 | 分块计算,避免实例化 n×n 矩阵 |
| **稀疏注意力** | Sliding Window (Mistral)、StreamingLLM | 只看附近 + 几个锚点 |
| **KV 压缩** | **MLA**(DeepSeek)、KV 量化 | 低秩潜变量 / int4/int8 KV |
| **线性注意力** | Mamba、RWKV、Linear Attn | 抛弃 softmax,把 O(n²) 降到 O(n) |
| **位置外推** | NTK-aware、YaRN | RoPE 频率调整,训 4K 推 128K |

---

## 八、必读论文 & 资源

### 经典论文(按时间排序)

| 年份 | 论文 | 关键贡献 |
|---|---|---|
| 2017 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Transformer 原论文 |
| 2018 | [GPT-1](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) | Decoder-Only + 预训练范式 |
| 2018 | [BERT](https://arxiv.org/abs/1810.04805) | Encoder-Only + MLM |
| 2019 | [RoBERTa](https://arxiv.org/abs/1907.11692) | 训练 trick 集大成 |
| 2021 | [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864) | 旋转位置编码 |
| 2022 | [PaLM (MQA)](https://arxiv.org/abs/2204.02311) | Multi-Query Attention |
| 2023 | [GQA](https://arxiv.org/abs/2305.13245) | Grouped-Query Attention |
| 2024 | [DeepSeek-V2 (MLA)](https://arxiv.org/abs/2405.04434) | Multi-head Latent Attention |
| 2022 | [FlashAttention](https://arxiv.org/abs/2205.14135) | IO-aware attention 算子 |

### 可视化与教程

- 📊 [The Illustrated Transformer — Jay Alammar](https://jalammar.github.io/illustrated-transformer/) — 全网最好的可视化讲解
- 🎬 [Andrej Karpathy: Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) — 从零手撕 nanoGPT
- 📖 [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/2018/04/03/attention.html) — 论文 + 代码逐行注释

### 中文资源
- 苏剑林的博客 [科学空间](https://kexue.fm/) — RoPE 原作者,理论扎实
- B 站李宏毅老师 — Transformer 入门最友好

---

## 九、一句话总结

> **Transformer = Attention(让信息流动) + FFN(让信息加工) + Residual(让梯度通畅) + Norm(让训练稳定)**
>
> 现代 LLM 在这套地基上的改造只做了三件事:**位置编码换成 RoPE、Norm 换成 RMSNorm、Attention 换成 GQA/MLA**——剩下的就是堆参数和卷数据。

---

## 十、术语表(对首篇的补充)

| 缩写 | 全称 | 含义 |
|---|---|---|
| **Q / K / V** | Query / Key / Value | Self-Attention 三大向量 |
| **MHA** | Multi-Head Attention | 多头注意力(原版) |
| **MQA** | Multi-Query Attention | 多查询单 K/V 注意力 |
| **GQA** | Grouped-Query Attention | 分组共享 K/V 注意力(主流) |
| **MLA** | Multi-head Latent Attention | DeepSeek 低秩潜变量注意力 |
| **RoPE** | Rotary Position Embedding | 旋转位置编码 |
| **ALiBi** | Attention with Linear Biases | 线性偏置位置编码 |
| **RMSNorm** | Root Mean Square Norm | 均方根归一化 |
| **SwiGLU** | Swish-Gated Linear Unit | 门控 Swish 激活 |
| **Pre/Post-Norm** | — | 残差前/后做归一化 |
| **KV Cache** | — | 推理时缓存历史 K/V 加速 |
| **Prefill / Decode** | — | 推理的两个阶段 |
| **Causal Mask** | — | 因果遮罩,阻止看到未来 |
| **SWA** | Sliding Window Attention | 滑动窗口注意力 |
| **MoE** | Mixture of Experts | 混合专家(稀疏激活) |

---

## 🎯 学完之后应该能回答的几个问题

- [ ] 为什么 Self-Attention 要除以 √d_k?
- [ ] RoPE 比 Sinusoidal 好在哪里?为什么主流模型都换了?
- [ ] GQA 和 MQA 相比 MHA,本质上省的是什么资源?
- [ ] 为什么 LLM 推理时 Prefill 是算力瓶颈,Decode 是显存带宽瓶颈?
- [ ] Pre-Norm 为什么比 Post-Norm 更稳?
- [ ] 一个 Decoder-Only Transformer Block 里参数大头在哪?

> 如果上述问题都答得出,这一篇就算过关了。下一篇可以转向 **03 - Prompt Engineering 实战** 或直接进入 **04 - RAG 系统设计与实现**。

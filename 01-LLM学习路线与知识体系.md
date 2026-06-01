# 大语言模型方向的知识体系与成长路径

> 创建日期：2026-06-01
> 主题：从 0 到 1 进入 LLM 领域的完整学习路线
> 适合：想从事大模型研究/开发、特定领域模型训练、智能体开发的工程师

---

## 📌 总览

LLM 领域的工作大致可分为 **3 个核心方向 + 2 个支撑方向**。不同方向所需的知识栈差异很大,建议先选定主攻方向,再补齐基础。

```
                  大语言模型 (LLM)
                       │
       ┌───────────────┼───────────────┐
   基础模型研发    后训练与对齐      智能体与应用
   (Pre-training)  (Post-training)    (Agent)
       │               │                 │
   方向一           方向二             方向三
```

---

## 🧱 共同基础(所有方向都需要)

```
数学                编程                ML/DL 基础
├─ 线性代数         ├─ Python (必须熟练)  ├─ 神经网络/反向传播
├─ 概率统计         ├─ PyTorch (主流)     ├─ Transformer 架构 (必懂)
├─ 微积分           ├─ Linux/Shell       ├─ Attention 机制
└─ 最优化           └─ Git/Docker        └─ Tokenization (BPE)
```

### 入门必读资源
- 📖 《深度学习》(花书) → 打底
- 🎬 Andrej Karpathy 的 *Neural Networks: Zero to Hero* 系列 → 手撕 GPT
- 📄 必读论文清单:
  - 《Attention Is All You Need》
  - 《GPT-3: Language Models are Few-Shot Learners》
  - 《LLaMA: Open and Efficient Foundation Language Models》
  - 《DeepSeek-V3 Technical Report》
- 🛠️ Hugging Face 官方教程 + Transformers 源码

---

## 方向一:🏗️ 基础模型研发(Pre-training / Foundation Model)

**适合**:想做底层大模型(如 Qwen、DeepSeek、Llama 的开发者)

### 知识栈

| 层级 | 内容 |
|---|---|
| **模型架构** | Transformer 变体(MoE、MLA、GQA)、位置编码(RoPE、ALiBi)、归一化(RMSNorm) |
| **训练系统** | 分布式训练(DP/TP/PP/EP)、Megatron、DeepSpeed、FSDP、ZeRO |
| **算力底层** | CUDA、Triton、FlashAttention、混合精度 (BF16/FP8) |
| **数据工程** | 数据清洗去重(MinHash)、配比、课程学习、合成数据 |
| **Scaling Law** | Chinchilla、计算/数据/参数最优配比 |

### 成长路径

1. **入门 (1-3月)**:手写一个 nanoGPT,在小数据集上跑通 → 理解每一行
2. **进阶 (3-6月)**:参与开源项目(OpenLLaMA、TinyLlama),跑通 100M~1B 参数训练
3. **深入 (6-12月)**:研究分布式训练,能调通 7B 模型多机训练;阅读 Megatron-LM 源码
4. **专家**:参与 30B+ 模型预训练;做架构创新(MoE 路由、新 attention)

**门槛**:⭐⭐⭐⭐⭐(最高,需要算力 + 团队 + 工程能力)

---

## 方向二:🎯 后训练与对齐(Post-training / Alignment)

**适合**:想做"特定领域模型"或"让模型更聪明/更听话"的人 — **目前性价比最高的方向**

### 知识栈

| 层级 | 内容 |
|---|---|
| **SFT** | 指令数据构造、Chat Template、LoRA/QLoRA、Full FT 取舍 |
| **偏好对齐** | RLHF、DPO/KTO/IPO、Reward Model 训练 |
| **强化学习** | PPO、GRPO、Reward Hacking、KL 约束 |
| **推理增强** | CoT、Self-Consistency、Process Reward Model、o1/R1 范式 |
| **评估** | MMLU/GSM8K/HumanEval、自建评测集、Judge Model |

### 成长路径

1. **入门 (1月)**:用 LLaMA-Factory / Axolotl 在开源模型上跑 LoRA SFT
2. **进阶 (2-3月)**:构造自己的 SFT 数据集(如医疗/法律/代码领域);跑通 DPO
3. **深入 (3-6月)**:用 verl / OpenRLHF / TRL 跑通 PPO / GRPO;训练自己的 Reward Model
4. **专家**:复现 R1-Zero(纯 RL 训出推理能力);研究 RLVR、Agentic RL

**典型产品**:医疗大模型、法律大模型、代码大模型、角色扮演模型

**门槛**:⭐⭐⭐(单卡/几张卡即可起步,性价比最高)

---

## 方向三:🤖 智能体与应用(Agent / Application)

**适合**:想做产品、做工具调用、做端到端解决方案的人

### 知识栈

| 层级 | 内容 |
|---|---|
| **基础能力** | Prompt Engineering、Function Calling、结构化输出 (JSON Schema) |
| **检索增强** | RAG、向量数据库 (Milvus/Qdrant)、Embedding、Reranker、GraphRAG |
| **Agent 框架** | LangGraph、AutoGen、MCP (Model Context Protocol)、CrewAI |
| **多智能体** | Planner-Executor、Reflection、Multi-agent debate |
| **记忆系统** | 短期/长期记忆、Memory Bank、知识图谱 |
| **工程化** | 流式输出、缓存、可观测性 (LangSmith)、Token 成本控制 |

### 成长路径

1. **入门 (2周)**:用 OpenAI API + LangChain 做一个 RAG 问答机器人
2. **进阶 (1-2月)**:做一个能调用多个工具的 Agent(搜索 + 计算 + 代码执行)
3. **深入 (3-6月)**:构建多智能体系统(如 Devin/Cursor/Manus 类产品);接入 MCP 生态
4. **专家**:研究 Agentic RL(让 Agent 通过 RL 自我进化);探索浏览器/操作系统级 Agent

**典型产品**:Cursor、Devin、Manus、Coze、Dify

**门槛**:⭐⭐(最低,无需 GPU 也能起步;但要做好需要工程 + 产品 + 算法综合能力)

---

## 📊 三个方向对比与选择建议

| 维度 | 方向一:基础模型 | 方向二:后训练对齐 | 方向三:智能体应用 |
|---|---|---|---|
| **算力需求** | 千卡级 | 单卡~多卡 | 几乎不需要 |
| **学习曲线** | 陡峭 | 中等 | 平缓 |
| **就业岗位** | 少而精(大厂) | 中等(领域公司) | 最多(创业公司) |
| **薪资天花板** | 极高 | 高 | 中-高 |
| **能否独立做** | 几乎不能 | 可以 | 可以 |
| **推荐人群** | PhD/系统工程师 | 算法工程师 | 全栈/产品工程师 |

---

## 🚀 通用的"从 0 到 1"路线图

```
第 1 阶段(1-3月):打地基
  └─ Karpathy 课程 + 手撕 nanoGPT + 读 3 篇核心论文

第 2 阶段(3-6月):上手实战
  └─ 用 HuggingFace + LLaMA-Factory 完成一次 SFT/LoRA
  └─ 用 OpenAI API 做一个 RAG Agent

第 3 阶段(6-12月):选定方向深耕
  └─ 选 1 个方向,复现 1 个 SOTA(如 R1-Zero / Cursor)
  └─ 在 GitHub 开源 / 写技术博客 / 发论文

第 4 阶段(12月+):建立壁垒
  └─ 在特定细分领域(如某个垂类模型/某个 Agent 形态)做到 Top
  └─ 加入头部团队,或开源造势,或创业
```

---

## 💡 几条关键建议

1. **不要试图全面掌握**:LLM 领域已经太宽,专精一个方向比泛泛了解三个方向更值钱。
2. **跟着开源走**:Hugging Face、DeepSeek、Qwen、LLaMA 的开源代码是最好的教材。
3. **保持工程能力**:纯算法的人正在贬值,**"会训模型 + 会做产品"** 的复合型人才最稀缺。
4. **关注最新动态**:订阅 [@_akhaliq](https://x.com/_akhaliq)、Hugging Face Daily Papers、Twitter ML 圈、知乎"机器之心"。
5. **动手 > 看论文**:跑通一遍 7B SFT,胜过读 50 篇论文。

---

## 🎯 一句话总结

> **基础模型卷算力,后训练卷数据和算法,Agent 卷场景和工程**。
> 选你最有资源、最有兴趣的那个方向,扎下去 2-3 年,一定能在 AI 浪潮里找到自己的位置。

---

## 📚 附录:常用术语表

| 缩写 | 全称 | 含义 |
|---|---|---|
| **LLM** | Large Language Model | 大语言模型 |
| **RL** | Reinforcement Learning | 强化学习 |
| **RLHF** | RL from Human Feedback | 基于人类反馈的强化学习 |
| **RLAIF** | RL from AI Feedback | 基于 AI 反馈的强化学习 |
| **RLVR** | RL with Verifiable Rewards | 可验证奖励的强化学习 |
| **SFT** | Supervised Fine-Tuning | 监督微调 |
| **DPO** | Direct Preference Optimization | 直接偏好优化 |
| **PPO** | Proximal Policy Optimization | 近端策略优化 |
| **GRPO** | Group Relative Policy Optimization | 组相对策略优化(DeepSeek) |
| **LoRA** | Low-Rank Adaptation | 低秩适配(高效微调) |
| **RAG** | Retrieval-Augmented Generation | 检索增强生成 |
| **CoT** | Chain-of-Thought | 思维链 |
| **MoE** | Mixture of Experts | 混合专家 |
| **MCP** | Model Context Protocol | 模型上下文协议(Anthropic) |
| **PRM** | Process Reward Model | 过程奖励模型 |

---

## 🔗 推荐资源链接

### 学习平台
- [Hugging Face](https://huggingface.co/) — 模型/数据集/教程一站式
- [Papers with Code](https://paperswithcode.com/) — 论文 + 代码
- [Andrej Karpathy YouTube](https://www.youtube.com/@AndrejKarpathy) — 最好的入门视频

### 开源训练框架
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) — SFT/LoRA/DPO 一站式
- [verl](https://github.com/volcengine/verl) — 字节开源的 RL 训练框架
- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) — RLHF 实现
- [TRL](https://github.com/huggingface/trl) — HF 的 RL 库

### Agent 框架
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [AutoGen](https://github.com/microsoft/autogen)
- [MCP](https://modelcontextprotocol.io/) — Anthropic 的 Agent 协议标准

### 中文社区
- 机器之心 / 量子位 / PaperWeekly
- 知乎"大模型"话题
- B 站李宏毅老师的机器学习课程

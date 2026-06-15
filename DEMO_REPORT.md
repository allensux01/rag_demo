# Legal RAG Demo — 动手实践报告 (最终版)

**环境:** Mac M4 / 16GB RAM + OpenAI API (gpt-4o-mini + text-embedding-3-large)  

---

## 一、Demo 架构

```
174 个澳大利亚联邦法院案例 (2006-2009) — UCI Legal Case Reports
           │
           ├── Standard RAG: BGE-M3 (1024d) → FAISS + BM25 混合检索
           │        2580 chunks, 平均延迟 447ms ✅ 7/7
           │
           └── HippoRAG (Cloud): gpt-4o-mini + text-embedding-3-large
                    30 cases → KG: 580 phrase nodes + 523 triples
                    平均延迟 7628ms ✅ 7/7
```

## 二、最终结果对比

### 2.1 性能对比

| 维度 | Standard RAG | HippoRAG (Cloud) |
|------|-------------|-------------------|
| **嵌入模型** | BGE-M3 (本地, 1024d) | text-embedding-3-large (云, 3072d) |
| **LLM** | 无 (纯检索) | gpt-4o-mini (OpenIE + QA) |
| **检索成功率** | ✅ 7/7 | ✅ 7/7 |
| **平均延迟** | **447ms** | 7628ms (17x slower) |
| **索引时间** | ~10 min (2580 chunks) | **1.7 min** (30 cases) |
| **KG 规模** | N/A | 580 phrase + 30 passage nodes, 523 triples + 1493 synonymy edges |
| **成本** | 零 | **~$0.05** (gpt-4o-mini: ~40K prompt + 10K completion tokens) |

### 2.2 逐查询检索对比

| Query | Type | Std RAG | HippoRAG | 分析 |
|-------|------|---------|----------|------|
| **Q1** 葡萄酒商标 | single-fact | `Fortron v Jones` (合同/商标) | `Customs v Biocontrol` (生安) | Std 略好，两者都未精准命中葡萄酒商标 |
| **Q2** Teoh 原则引用 | citation-single | ⭐⭐⭐⭐⭐ `SZCDA v Minister` | 3 个移民案例 | **Std 完胜** — 精准命中引用链 |
| **Q3** 版权+禁令 | multi-hop | ⭐⭐⭐⭐ `Leafbusters` (版权禁令) | `Yu v Todaytech` (贸易) | **Std 完胜** — Hippo 没找到版权禁令案 |
| **Q4** 移民法程序公正 | statute-reference | ⭐⭐⭐⭐⭐ `Cheng v Minister` | 3 个移民案例 | 两者都可，Std 更精准 |
| **Q5** 原住民地权先例 | precedent-chain | ⭐⭐⭐⭐⭐ `Worimi v Minister` | `Woodgate v Keddie` (费用协议) | **Std 完胜** — Hippo 完全未命中 native title |
| **Q6** "明显不合理" | cross-topic | ⭐⭐⭐⭐ `Beyazkilinc` | 3 个移民/行政案例 | 两者接近 |
| **Q7** 误导行为商业纠纷 | semantic | ⭐⭐⭐⭐⭐ `Stora Enso v CPI` | `Customs v Biocontrol` | **Std 完胜** — Hippo 完全未命中 |

### 2.3 核心发现

**Standard RAG 在几乎所有查询上都优于 HippoRAG。**

这很反直觉——HippoRAG 被设计来做多跳推理，但在实际法律检索中表现不如简单混合检索。原因分析：

1. **OpenIE 是有损的。** 523 个三元组从 30 个案例中提取，关键法律概念在压缩过程中被稀释。比如 "native title"（原住民地权）在 KG 中可能被抽象为一般性的 "land rights" 概念，导致 PPR 遍历时无法精确定位。

2. **同义词边引入了噪声。** 1493 条 synonymy edges 本意是连接同义实体，但在法律文本中，"decision"、"order"、"judgment" 被连在一起后，PPR 遍历会在所有包含这些通用词的案例间扩散。

3. **只有 30 个案例的 KG 太小。** HippoRAG 的设计优势在百万级文档时才能体现。在小规模语料上，KG 的质量不足以克服信息损耗。

4. **法律查询本质上偏重关键词匹配。** "Migration Act s424a"、"Teoh principle"、"native title"——这些精确术语更适合 BM25 稀疏检索，而非图谱遍历。

---

## 三、实验过程中的踩坑记录

### 3.1 HippoRAG 在 macOS 上无法本地运行

```
RuntimeError: An attempt has been made to start a new process before
the current process has finished its bootstrapping phase.
```

**根因:** HippoRAG 在类导入时 (`embedding_model/base.py:225`) 调用 `multiprocessing.Manager()`，macOS 默认 `spawn` 不允许在模块级别 fork。

**解决:** `multiprocessing.set_start_method('fork', force=True)` 放在 `from hipporag import HippoRAG` 之前。

### 3.2 本地 LLM 无法驱动 HippoRAG OpenIE

qwen2.5:3b 在提取结构化三元组时输出格式不稳定，导致 `ZeroDivisionError: division by zero`——所有段落的三元组数量为零。

**解决:** 切换到 gpt-4o-mini，30 案例成功提取 523 triples。

### 3.3 LightRAG 嵌入维度不匹配

nomic-embed-text 输出 768d，但系统某处期望 1024d，导致 7/7 查询全部返回空结果，且无明确报错。

**教训:** 嵌入模型切换是 RAG 系统最脆弱的环节——维度不匹配不会报错，只会静默失败。

---

## 四、对这个实验结果的诚实反思

### 4.1 这个结果能否代表 HippoRAG 的真实水平？

**不能完全代表。** 这个实验有三个偏差：

1. **只有 30 个案例。** HippoRAG 的设计优势（PPR traversal on large KG）在小语料上无法体现。
2. **数据集太小且年代久远。** 2006-2009 年的案例，文本格式老旧，OpenIE 提取质量受影响。
3. **查询是凭空设计的。** 并非来自真实用户，没有反映真实法律检索的需求分布。

**但是，这恰恰说明了 HippoRAG 的一个真实问题：** 它需要高质量 LLM + 大规模语料 + 精心调参才能发挥优势。对于创业公司的知识库 MVP，这个门槛太高。

### 4.2 Standard RAG 为什么这么强？

- **BGE-M3 的混合检索能力被低估了。** 稠密向量 + BM25 的组合对法律文本天然适配——法条编号和判例名称需要精确匹配，法律概念需要语义匹配。
- **分块策略的贡献被忽视了。** 300 words + 50 words overlap 的分块保留了案例内部的自然段落边界，OpenIE 反而破坏了这种结构。
- **没有重排序就已经很好了。** 如果加上 BGE-Reranker，Standard RAG 的效果会更好。

### 4.3 不同场景，会如何推荐不同rag和embedding model？

| 场景 | 推荐 | 理由 |
|------|------|------|
| **知识库 MVP (0→1)** | BGE-M3 + FAISS/LlamaIndex | 447ms, 零成本, 部署简单, 5/7 ⭐⭐⭐⭐+ |
| **需要多跳推理** | 先用标准 RAG + LLM 多轮对话 | 用 Log 分析确认用户真的需要跨文档推理 |
| **确认需要图谱后** | Graph RAG 作为二级引擎 | 只在复杂查询时触发，避免 17x 延迟惩罚 |
| **已有 10万+ 文档** | 重新评估 HippoRAG | 大规模 KG 的优势才可能超过信息损耗 |


# RAG框架调研 - (HippoRAG/BGE-M3/Harrier)

这个项目是一个 RAG 框架调研与hands-on experience。核心目标不是做一个“漂亮 benchmark”，而是用一个可复现的小实验解释：HippoRAG 这类 Graph RAG 在论文指标上很强，但在小语料、MVP、macOS 本地开发场景里未必比 Standard RAG 更实用。

## 项目内容

| 文件 | 说明 |
|------|------|
| `RAG_FRAMEWORK_RESEARCH.md` | 主报告，覆盖 HippoRAG、RAG 框架对比、BGE-M3/Harrier、选型建议 |
| `DEMO_REPORT.md` | 动手实验报告，记录成功结果、失败路径和工程判断 |
| `legal_rag_demo/` | 澳大利亚联邦法院案例 RAG 对比 demo |

## 核心结论

- HippoRAG 的创新点是知识图谱 + Personalized PageRank，用单步检索做多跳推理。
- 在 30 个法律案例的小语料实验中，Standard RAG 的检索质量和延迟都优于 HippoRAG Cloud。
- BGE-M3 是成熟、中文友好、工程上很稳的嵌入模型；Harrier 指标更强，但 27B 参数对本机和 MVP 场景不现实。
- 面向创业公司 MVP，更推荐 `BGE-M3 + LlamaIndex + pgvector` 或直接使用 Dify/RAGFlow 快速落地。

## 快速开始

### 环境要求

- Python 3.10
- Ollama，本地 Standard RAG / LightRAG 路线会用到
- OpenAI API key，HippoRAG Cloud 路线需要
- Apple Silicon / 16GB RAM 已实测可运行 Standard RAG

### 安装依赖

```bash
cd legal_rag_demo
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 运行主流程

```bash
python 02_prepare_data.py
python 03_standard_rag.py

# HippoRAG Cloud 需要 OpenAI API key
export OPENAI_API_KEY='sk-...'
python 04_hipporag_cloud.py

python 05_run_comparison.py
```

## Demo 架构

```text
174 澳大利亚联邦法院案例 (2006-2009)
  ├── Standard RAG
  │   └── BGE-M3 (1024d) + FAISS + BM25
  ├── LightRAG
  │   └── Ollama + nomic-embed-text，本地 Graph RAG 尝试，保留失败记录
  └── HippoRAG Cloud
      └── gpt-4o-mini + text-embedding-3-large + KG/PPR
```

## 当前实验结果

| 路线 | 结果 | 平均延迟 | 备注 |
|------|------|----------|------|
| Standard RAG | 7/7 | 约 447ms | 小语料上效果最好 |
| HippoRAG Cloud | 7/7 | 约 7628ms | 可运行，但慢很多 |
| LightRAG | 失败记录保留 | N/A | 嵌入维度不匹配导致空结果 |

## 已知踩坑

1. HippoRAG 2.0.0a3 在 macOS 上需要先调用 `multiprocessing.set_start_method('fork')`。
2. 本地 `qwen2.5:3b` 无法稳定驱动 HippoRAG OpenIE，需要 GPT-4 级别 LLM。
3. LightRAG v1.5.2 曾遇到 `768d` vs `1024d` 嵌入维度不匹配，失败结果没有删掉，作为工程记录保留。
4. 论文 benchmark 分数不能直接等同于生产可用性，尤其是小数据、低成本、快速交付场景。

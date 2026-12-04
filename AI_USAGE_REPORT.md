# AI 使用说明报告

**项目：FuncSeek —— 面向 Python 函数检索的语义表示与重排**
**课程：AI 3602 数据挖掘**
**日期：2026-12-02**

---

## 0. 摘要与使用边界

本项目在**开发过程**中使用了 AI 编码智能体和对话式大模型，主要用于：选题可行性分析、技术路线比较、代码脚手架、实验脚本、错误分析、文档与演讲稿撰写。

**项目运行时不调用任何 LLM API。** 最终系统只使用本地开源的 UniXcoder 与 BGE 模型做编码/重排；检索指标由确定性脚本计算，不使用 LLM-as-a-Judge，也不使用 AI 生成训练数据或测试标签。

AI 的定位是“加速器”和“第二意见”，不是结论来源。所有实验数字都来自实际运行的脚本；所有关键结论都经过 validation/test 协议、单元测试或人工核验。

---

## 1. 在本课程项目中使用了哪些 AI 工具？

### 1.1 开发期使用的 AI 工具

| 工具 | 类型 | 用途 |
| --- | --- | --- |
| Reasonix 编码智能体 | AI IDE / 编码 Agent | 读写代码、执行 shell、运行测试、下载数据与模型、浏览器验证 Demo、生成实验脚本与报告草稿 |
| 豆包（用户转述） | 对话式 LLM | 早期选题与“完整 docstring 是否提升”这一假设的讨论；未直接调用其 API，只把其说法作为待验证假设 |
| Hugging Face 开源模型 | 本地推理模型，不是 LLM API | UniXcoder、BGE reranker、MiniLM cross-encoder；均从 `hf-mirror.com` 下载后在本地/服务器加载 |

### 1.2 项目运行时是否调用 LLM API

**没有。** 运行时链路是：

```text
query → UniXcoder tokenizer → UniXcoder → mean pooling → L2 normalize
      → 与缓存的 code embedding 做余弦相似度 → top-10
```

没有 OpenAI / Anthropic / 豆包 API 调用，没有 API key，没有联网生成。最终指标由 `src/eval_protocol.py` 的 MRR@10 / Recall@10 计算。

### 1.3 AI 交互记录（工具层）

本次主要使用以下工具，未额外调用 skill：

| 工具 | 实际用途 | 例子 |
| --- | --- | --- |
| `bash` | 运行数据下载、预处理、训练、评测、pytest | `python -m src.preprocess --split test validation` |
| `read_file` / `write_file` / `edit_file` | 阅读与修改代码、报告、演讲稿 | 修改 `preprocess.py` 的 docstring 正则、新增 `adaptive_fusion.py` |
| `browser_open` / `browser_act` | 本地验证 Streamlit Demo | 输入 `Extracts video ID from URL.`，确认微调模型 top-1 |
| `todo_write` / `complete_step` | 管理多阶段任务与验收 | D0 数据验证、BM25 冒烟、微调实验 |
| `wait` / 后台任务 | 长任务（下载 2.2GB 模型、全量评测） | `bash` 后台下载四个基座模型 |

---

## 2. 使用 AI 提供选题候选方向时，如何论证价值与可行性？

### 2.1 初始提示词

我把课程提供的 11 个选题文档、课程课件页码、服务器配置和时间约束一起交给 AI，提示词原文是：

> “阅读这个文档，选择几个你可以全程自行操作或者你编写脚本我可以在服务器上操作又容易得高分的选题，我的服务器是 RTX6000 的，不需要担心性能问题，但尽量选占用空间少的，我有大概两周时间完成这个任务。”

### 2.2 AI 给出的候选与排序

AI 把 11 个选题按“课程联系、实现难度、三人分工、两周把握、Demo 吸引力、空间占用”排序，前三名是：

1. 可控多样性的电影推荐；
2. 中文重复问句发现与误合并控制；
3. 融合语义与 API 特征的 Python 代码搜索。

AI 推荐第 3 项的理由是：`learnFromCode.pdf` 第 21–41 页直接讲了 API 序列、API 的 IDF 权重、AST 提取、代码与描述联合表示和代码搜索评测；任务与课程高度贴合，且三人可以拆成“编码/融合、AST/BM25/评测、界面/案例”。

### 2.3 我们如何论证价值

不是只看 AI 的排序，而是逐项对照课程要求：

| 维度 | 论证 |
| --- | --- |
| 课程联系 | 代码搜索对应课件中的 API 序列、AST、联合表示；BM25、相似度、排序融合都在课程范围内 |
| 问题价值 | 自然语言找函数是开发者真实需求；Demo 直观，听众能立即理解 |
| 创新空间 | 不是只跑一个模型，而是可以做“词面 + 语义 + API 结构 + 两阶段重排 + 微调”的完整消融 |
| 三人分工 | 数据/评测、检索/训练、Demo/分析三条线可以并行 |
| 展示效果 | 输入一句功能描述，直接看到函数、仓库、API 和代码，适合现场演示 |

### 2.4 我们如何论证可行性

AI 给的是“建议”，可行性由我们实际验证：

| 风险 | 验证动作 | 结果 |
| --- | --- | --- |
| 数据是否可达 | `curl` 访问 CodeSearchNet 的 Hugging Face 镜像 | test 28MB、validation 30MB 可下载；train 522MB 可选 |
| 模型是否可达 | `curl` 检查 `microsoft/unixcoder-base` | 481MB，`pytorch_model.bin` 可下载 |
| 网络限制 | 测试 `huggingface.co`、`hf-mirror.com`、PyPI | 官方站不可达；`hf-mirror.com` 与 PyPI 可用 |
| 空间 | 只保留 test + validation + 基座模型 | 首版约 600MB，远小于 1–2GB 的初版方案 |
| 算力 | RTX PRO 6000 97GB，8 卡；本地 CPU 做小实验 | 全量 BM25 分钟级，语义编码 GPU 几十秒 |
| 两周工期 | D0 只做数据 + BM25；第一周完成 RRF/特征；第二周做重排/微调/Demo | 实际按此节奏推进 |

**结论**：AI 的排序帮助我们快速缩小范围，但最终选题是小组根据“课程贴合度 + 数据可达性 + 两周可交付”共同决定的。

---

## 3. 如何和 AI 交互提出创新点？

### 3.1 交互方式：先给错误分析，再要求“只做能验证的改进”

我们没有问“有什么创新点”这种泛问题，而是把错误分析结果作为输入，要求 AI 把改进拆成可运行实验。典型提示词原文：

> “你按照之前的结果做完你在错误分析里写的长 query 的关键词/API 条件抽取、按 query 类型自适应融合权重、函数签名特征或 cross-encoder 重排；继续加大 embedding 模型不是第一优先级这一系列任务，如果可以本地跑完代码你就自己跑完，如果要在服务器上跑完给我完整的步骤。”

这个提示词包含四个约束：

1. 只做错误分析里已经指出的方向，不重新发散；
2. 明确优先级：先做条件/自适应/签名/cross-encoder，不先换更大模型；
3. 本地能跑的就本地跑，不能跑的给服务器步骤；
4. 要求可执行，而不是只给想法。

### 3.2 AI 返回与我们的筛选

AI 把创新点拆成四条可验证路线：

| 创新点 | AI 实现/实验 | 结果 | 是否采用 |
| --- | --- | --- | --- |
| 长 query 条件抽取 | `src/query_conditions.py`，提取关键词/标识符/API，压缩长 query | condition 重排 0.4441/0.6829 | 作为消融保留 |
| 按 query 类型自适应融合 | `src/adaptive_fusion.py`，按短/中/长/API 分类调 RRF 权重与 k | 0.4304/0.6741 | 不采用（Recall 下降） |
| 函数签名特征 | `src/signature_features.py`，AST 解析函数名、参数、装饰器 | signature 0.4810/0.7155；both 0.4974/0.7152 | 作为 training-free 分支保留 |
| cross-encoder 两阶段 | `src/cross_encoder_rerank.py` + `combined_rerank.py` | 冻结 v2-m3 0.5825/0.7507 | 保留为对照，不作为最终 |

### 3.3 进一步交互：把“微调”拆成三条可证伪路线

后来的提示词原文：

> “用 train split 对 UniXcoder 做对比学习微调；用 hard negative 训练 cross-encoder；或微调 BGE reranker。你把这三项做一下。”

AI 把三条路线都实现并实际跑完：

| 路线 | 结果 | 结论 |
| --- | --- | --- |
| UniXcoder 对比学习微调 | test 0.7245/0.9013，validation 0.7121/0.8889 | **采用** |
| BGE base hard-negative 微调 | 两阶段 0.5325/0.7469 | 不采用，低于微调 UniXcoder |
| BGE v2-m3 hard-negative 微调 | 两阶段 0.5403/0.7550；完整 docstring 0.6169/0.8508 | 不采用，MRR 下降 |

这里的关键不是“AI 想到了微调”，而是**AI 把三个假设都变成可跑的对照实验，并接受负结果**。最终创新点是“检索器领域微调”，而不是“继续堆 reranker”。

---

## 4. 使用 AI 辅助技术路线设计（代码库/框架）

### 4.1 让 AI 比较“最小可用栈”

我们给 AI 的约束是：本地 Python 3.12、CPU 可跑小实验、服务器 RTX PRO 6000、网络只能走 `hf-mirror`、项目空间尽量小。AI 给出的技术栈与理由：

| 环节 | 选择 | 理由 |
| --- | --- | --- |
| 词面检索 | `rank_bm25` 的 `BM25Okapi` | 轻量、无需训练、可解释；代码分词可控 |
| 语义编码 | `transformers` + `microsoft/unixcoder-base` | 代码预训练模型，支持 code/query 共享编码 |
| 重排 | `sentence-transformers` 的 `CrossEncoder` + BGE reranker | 直接加载 cross-encoder，适合 top-20 小候选集 |
| Demo | Streamlit | 单文件、适合现场演示，不需要前端框架 |
| 数据 | `pandas` + `pyarrow` | parquet 读取与预处理 |
| 测试 | `pytest` | 预处理、分词、指标、API 特征的单元测试 |

### 4.2 没有采用的框架及原因

| 框架 | 是否采用 | 原因 |
| --- | --- | --- |
| LangChain / LlamaIndex | 否 | 本项目是检索与排序，不是 RAG 生成；引入框架会增加不可控层 |
| FAISS | 否 | 19,785 个向量，NumPy 矩阵乘法足够；避免额外依赖 |
| 前端 React/Vue | 否 | Streamlit 已满足现场 Demo；两周工期优先 |
| LLM API | 否 | 任务有 gold 标签，不需要生成；避免成本、延迟和评测污染 |

### 4.3 AI 辅助的具体工程决策

- **RRF 而不是加权分数**：AI 建议先做 rank fusion，避免 BM25 与余弦分数尺度不一致；后续实验验证 `k=10` 优于 `k=60`。
- **两阶段而不是全量 cross-encoder**：AI 先算成本，指出 19,785 × 19,785 不可行，先做 top-100 → top-20。
- **先做 test/validation 小规模再全量**：AI 生成 2k / 500 query 的冒烟脚本，避免一上来全量跑错。
- **模型下载走 `hf-mirror`**：AI 给出 `curl` 逐文件下载命令，解决 `huggingface.co` 不可达。

---

## 5. 使用 AI 辅助代码编程时，如何进行调试与验证？

### 5.1 验证流程

我们采用“AI 生成 → 人工运行 → 单测 → 小样本 → validation → test 只评一次”的流程：

```text
AI 生成代码
  → python -m pytest tests -q
  → 小样本 smoke（500–2,000 query）
  → validation 全量调参
  → test 全量只评一次
  → 对比基线 / 检查泄漏 / 记录负结果
```

最终测试：

```text
16 passed
```

### 5.2 典型调试记录

| 问题 | AI 如何定位 | 修复 | 验证 |
| --- | --- | --- | --- |
| `preprocess` 在 train 第 38,098 行卡死数小时 | 先看 CPU/IO，再用本地逐行 profile；定位到 `DOCSTRING_RE` 灾难性回溯 | 把 `(?:.\|\n)*?` 改为 `[\s\S]*?`，并限定行首空白 | train 从数小时降到约 2 分钟；test/validation 正常 |
| `pd.read_parquet(..., nrows=)` 报 `TypeError` | AI 读 traceback，确认 pandas 不支持 `nrows` | 改为 `pyarrow.parquet.read_table(...).slice(0, n).to_pandas()` | `make_train_sample` 正常生成样本 |
| `first_sentence("Parameters\n----------\nvalue: int")` 返回整段 | AI 用单测复现，发现章节标题未跳过 | 识别 `SECTION_HEADS` 后取下一段首行并直接返回 | `pytest` 通过 |
| `api_features` 把 `file_path`、`user_id`、`i.e` 误判为 API | AI 统计高频误判 token，收紧 API 规则 | 变量后缀 token 仅在 `value(` 调用或已知库前缀下才算 API | 显式 API 比例从 9.8% 降到 4.1%；解释 808 vs 780 差异 |
| `semantic_search.py` 没有 `--cache-suffix`，微调模型复用旧 embedding | AI 对比缓存文件名，发现缓存键未包含模型 | 增加 `--cache-suffix`，微调使用 `_unixcoder_ft` | 微调 embedding 与冻结 embedding 分开 |
| `cross_encoder_rerank.py` 出现 `max_length` 弃用警告 | AI 读 warning，确认新版属性名 | 改用 `max_seq_length` | 训练/重排正常 |
| `combined_rerank`、`adaptive_fusion`、`feature_rerank` 默认路径是本地 `results_full`，服务器报文件不存在 | AI 对比本机与服务器路径 | 默认目录统一改为 `Path("results")` | 服务器命令可直接运行 |
| `huggingface-cli` 已弃用，下载报 `httpx2` 兼容错误 | AI 读报错，改走 `hf download` 或 `curl` | 用 `hf-mirror.com` 逐文件下载 | 四个基座模型完整下载 |

### 5.3 AI 代码的“不可信点”如何处理

- **不直接相信 AI 的结论**：例如 AI 早期在 2k 子集上判断“语义明显强于 BM25”，全量 19,785 上结论反转；我们以全量为准。
- **不直接相信 AI 的指标**：所有指标由脚本输出 JSON，再人工核对 `queries`、`candidates`、`k` 和配置。
- **不直接相信 AI 的数据处理**：用单元测试覆盖 docstring 删除、分词、指标、API 特征；用泄漏检查覆盖 query/code 重叠。
- **不直接相信 AI 的路径**：服务器与本地路径不同，统一用 `Path` 和 CLI 参数，跑前 `ls` 验证。

---

## 6. 哪些步骤没有使用 AI，为什么？

| 步骤 | 是否使用 AI | 原因 |
| --- | --- | --- |
| 最终选题与是否采用某方案 | 否（AI 只给候选和排序） | 涉及课程要求、小组分工和时间判断，必须由小组负责 |
| 25 条人工 API 压力集 | 否（AI 只生成候选池脚本） | 需要人工判断 query 是否真的包含 API 条件，避免“看起来像 API”的误判 |
| 服务器环境配置、conda、GPU 分配 | 否 | 环境是共享的，GPU 6 被他人占用；需要人确认资源 |
| 数据泄漏的最终判断 | 部分使用 AI 脚本，人工确认 | 泄漏是评测有效性的底线，必须人工检查 query/code 重叠和 docstring 残留 |
| 最终报告结论与答辩表述 | AI 起草，人工修改 | 结论责任在作者；AI 可能把“相关性”写成“因果性” |
| 现场 Demo 讲解 | 否 | 需要根据听众反应临场调整 |
| LLM-as-a-Judge | 否 | 本任务有 gold 标签，LLM 评判会增加成本、方差和泄漏风险 |

---

## 7. 其他使用 AI 的地方

### 7.1 数据集收集、筛选与生成

- **收集**：AI 生成 `download_data.py` / `curl` 命令，从 `hf-mirror.com` 下载 CodeSearchNet Python 的 test/validation/train。
- **筛选**：AI 生成 `preprocess.py`，做 AST 去 docstring、query 长度过滤、代码长度过滤、去重、泄漏检查；规则是确定性的，不是 LLM 生成。
- **生成**：**没有使用 AI 生成训练数据或测试数据**。train 的 query-code 对来自原始数据集；hard negative 由 BM25 挖掘，不是 LLM 编造。
- **为什么**：合成数据会引入不可控噪声，且课程要求可复现；使用原始数据 + 确定性过滤更安全。

### 7.2 结果分析与评估

AI 生成并运行了：

- `error_analysis.py`：RRF 成功/仅 BM25/仅语义/两路失败分类；
- `coverage_analysis.py`：top-10 / top-20 / top-100 的 gold 覆盖率；
- `make_figures.py`：指标对比图；
- `finalize_results.py`：统一汇总表，避免 2k 旧数字混入全量；
- `adaptive_fusion.py` / `feature_rerank.py`：消融实验。

这些脚本输出 JSON/Markdown 表格，AI 再用这些**实际数字**写报告，而不是凭记忆编数字。

### 7.3 LLM-as-a-Judge

**没有使用。** 原因：

1. 检索任务有唯一 gold，MRR/Recall 是确定性指标；
2. LLM 评判会引入 API 成本、随机性和位置偏差；
3. 用 LLM 评判可能把“代码看起来合理”误当成“与 query 匹配”，反而偏离 gold；
4. 课程要求可复现，确定性指标更适合提交。

### 7.4 文档、海报与演讲稿

AI 辅助生成了：

- `README.md`：运行说明与主结果表；
- `REPORT.md`：实验报告；

---

## 8. 高光时刻：用 AI 解决的关键问题

### 高光 1：从 11 个选题中快速排除“不可行”的方向

- **问题**：两周时间、三人小组、服务器网络受限，选错题会直接崩盘。
- **AI 技术**：让 AI 按课程联系、数据可达性、实现难度、分工、空间、Demo 效果排序；再用 `curl` 实际验证数据/模型可达性。
- **结果**：选择 Python 代码搜索；确认 `hf-mirror` 可下载 CodeSearchNet 与 UniXcoder；把首版空间压到约 600MB。
- **为什么算高光**：不是 AI 直接给答案，而是 AI 把“选题”变成可验证的可行性清单，两天内排除了不可达的数据源。

### 高光 2：发现“2k 子集结论在全量上反转”

- **问题**：2,000 候选上语义模型看起来明显强于 BM25；如果直接写报告，会得出错误结论。
- **AI 介入**：AI 建议把候选库扩到完整 test 19,785，并保持同一协议。
- **结果**：全量上冻结 UniXcoder 0.3536/0.5528，反而略低于 BM25 0.3593/0.5573；这促使我们做 RRF、特征重排和两阶段，而不是盲目相信小样本。
- **为什么算高光**：AI 帮我们避免了一个“看起来漂亮但不可推广”的结论。

### 高光 3：定位 `DOCSTRING_RE` 灾难性回溯

- **问题**：服务器 `preprocess` 在 train 第 30k 后卡住 1 小时，CPU 100%，输出不再前进。
- **AI 介入**：先看 `/proc` 的 CPU/IO，排除死锁；再用本地逐行 profile，定位到某一行 docstring 正则回溯；把 `(?:.\|\n)*?` 改为 `[\s\S]*?`。
- **结果**：train 预处理从数小时降到约 2 分钟；test/validation 正常完成。
- **为什么算高光**：这是一个“AI 生成代码里的性能 bug”，AI 通过 profiling 和最小复现把它修掉，而不是重启碰运气。

### 高光 4：UniXcoder 对比学习把 MRR 从 0.35 提到 0.72

- **问题**：training-free 分支最好只有 0.5825/0.7507；错误分析显示 13.9% 的 query 根本没进 top-100，瓶颈在上游召回。
- **AI 介入**：AI 实现 350,149 对、batch 64、1 epoch、in-batch negatives、τ=0.05 的对比学习训练；并先做无泄漏检查，再做全量 test。
- **结果**：test **0.7245/0.9013**，validation 0.7121/0.8889；train/test repository 重叠 0、exact code 重叠 0。
- **为什么算高光**：AI 没有停在“加 reranker”，而是把错误分析转化为“检索器领域微调”，并用负结果（BGE 微调更差、BM25 融合更差）守住最终方案。

### 高光 5：Demo 接入微调模型并现场验证

- **问题**：Demo 原来只用冻结基座，无法展示最终 0.7245 的效果。
- **AI 介入**：修改 `app.py`，增加“基座/微调”切换，默认微调；复用全量微调 embedding 的前 2,000 条；启动 Streamlit，用浏览器输入真实 query 验证。
- **结果**：`Extracts video ID from URL.` 的 top-1 为 `get_video_url_from_video_id`，页面标题显示“UniXcoder 微调（最终）”。
- **为什么算高光**：AI 不只写代码，还完成了“运行—浏览器验证—结果确认”的闭环。

---

## 9. 总结与反思

### 9.1 AI 带来的最大帮助

1. **把模糊问题变成实验**：从“代码搜索怎么做”拆成 BM25/语义/RRF/API/特征/两阶段/微调七组可比较实验。
2. **工程脚手架**：数据下载、预处理、评测、图表、Demo、服务器脚本，节省了大量重复劳动。
3. **调试效率**：正则回溯、pandas `nrows`、路径默认值、缓存键等问题，AI 能快速读 traceback 并给出最小修复。
4. **负结果纪律**：AI 不只报好消息；自适应 RRF、字段 BM25、top-50、BGE 微调都被记录为负结果，避免了“只挑好看的数字”。

### 9.2 AI 的主要风险与本项目的应对

| 风险 | 本项目的应对 |
| --- | --- |
| 小样本结论误导 | 2k 只做冒烟，主表统一全量 19,785 |
| 数据泄漏 | AST 去 docstring、query 逐字检查、train/test 仓库与代码重叠检查 |
| AI 编造指标 | 所有指标来自 JSON，`finalize_results.py` 统一汇总，禁止 2k/全量混表 |
| AI 生成代码有 bug | 16 个 pytest、单测覆盖关键函数、每次改动后重跑 |
| AI 过度自信 | 关键结论要求 validation 选择、test 只评一次；负结果如实记录 |
| 依赖不可达 | 模型/数据一律先 `curl` 验证，走 `hf-mirror` |

### 9.3 对 AI 使用的反思

- **提示词要给约束，不要只给愿望**：本项目最有效的提示词都包含“数据规模、服务器、空间、两周、本地/服务器分工、保留旧结果”等约束。
- **要求 AI 给可执行步骤和验证方式**：例如“本地能跑就跑完，不能跑给服务器步骤”“跑完返回哪些文件”，比“帮我做一下”有效得多。
- **AI 适合做“第二意见”，不适合做“最终裁判”**：选题、是否采用某方案、数据泄漏判断、最终结论必须由人确认。
- **负结果同样有价值**：BGE 微调下降、top-50 下降、自适应 RRF Recall 下降，这些结论让最终方案更可信。
- **披露要具体**：本报告保留了提示词、工具、命令、报错和验证结果；这比只写“使用了 ChatGPT”更符合课程要求。

### 9.4 一句话总结

> AI 在本项目中最有价值的角色不是“生成代码”，而是把一个问题拆成可验证的实验、快速排除错误路线，并在每次改动后坚持跑测试和全量评测。  
> 最终结果 **0.7245/0.9013** 来自确定的实验流程，而不是 AI 的“判断”。

---

## 附录：主要交互记录索引

| 阶段 | 用户提示/指令（摘要或原文） | AI 动作/工具 | 产物/验证 |
| --- | --- | --- | --- |
| 选题 | “阅读这个文档，选择几个……容易得高分的选题……RTX6000……两周” | 阅读 11 个选题，按课程/可行性排序；`curl` 验证数据与模型 | 选定 Python 代码搜索；确认 CodeSearchNet、UniXcoder 可达 |
| D0 | “先跑通一个最小基线和评测” | 写 `preprocess.py`、`eval_protocol.py`、`bm25_baseline.py`；`bash` 运行 | test 19,785 / validation 19,454；BM25 冒烟 |
| 数据处理 | 服务器 preprocess 卡住 | 读 `/proc`、逐行 profile、改 `DOCSTRING_RE` | train 约 2 分钟完成；16 个测试通过 |
| 方法 | “你按照错误分析……长 query 条件抽取、自适应融合、签名、cross-encoder” | 新增 `query_conditions.py`、`signature_features.py`、`adaptive_fusion.py`、`cross_encoder_rerank.py` | condition 0.4441；signature 0.4810；both 0.4974；v2-m3 0.5825 |
| 微调 | “用 train split 对 UniXcoder 做对比学习微调；用 hard negative 训练 cross-encoder；或微调 BGE reranker” | 写 `train_unixcoder.py`、`train_cross_encoder.py`、`mine_hard_negatives.py`；服务器训练 | UniXcoder 0.7245/0.9013；BGE 微调不采用 |
| 分析 | “这个覆盖率只有 75% 是正常的吗” | 写 `coverage_analysis.py`，拆 top-10/top-20/top-100/stage1 | 定位 13.9% 未召回、8.4% 截断、2.6% reranker 错 |
| 评估 | “top-100 召回你可以在本地跑的话就在本地跑完” | 写 `recall_boost.py`，本地跑字段 BM25 与并集 | 字段 BM25 79.7% < RRF 86.1%，负结果 |
| Demo | “Demo 要加上微调模型” | 改 `app.py`，加基座/微调切换；`browser_open` 验证 | 默认微调；`Extracts video ID...` top-1 正确 |
| 文档 | “你先写一个讲这个项目的演讲稿”“根据海报再写一个演讲稿” | 生成 `PRESENTATION.md`、`PRESENTATION_POSTER.md` | 8 分钟 / 6 分钟稿，数字与报告一致 |
| 本报告 | “写一份 AI 使用说明报告……” | 读取项目文件与历史记录，按 8 个问题组织 | 本文件 |

---

**说明**：本报告中的“AI 返回”均为对实际工具输出、脚本结果或文档内容的摘要；没有把未发生的交互写成已发生。涉及用户转述的豆包建议，已标注为“用户转述、待验证假设”。

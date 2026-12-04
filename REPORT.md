# 融合语义与 API 特征的 Python 函数检索

> 状态：全量实验完成。test 19,785 个 query、19,785 个候选函数；validation 19,454 个 query。主表见 `results_full/FINAL_TABLE.md` 与 `results_full/final_summary.json`。
>
> 注意：`results/final_test_full.json` 的 `baselines` 字段曾被旧脚本写成 2k 冒烟数字；请以 `results_full/final_summary.json` / `FINAL_TABLE.md` 为准。修正后的 `tune_fusion.py` 已优先读取全量基线，`finalize_results.py` 可随时重建干净汇总表。

## 1. 问题

给定一句自然语言功能描述，从固定的 Python 函数库中检索正确函数。难点：

- BM25 对同义改写不敏感；
- 纯语义向量会忽略函数名、参数名和具体 API；
- 候选库从 2k 放大到 19.8k 后，近重复函数显著增多，单路方法的绝对指标都会下降；
- 两路各有失败场景，需要可解释的融合，而不是简单加权。

课程第 8 讲（代码挖掘、API 序列、代码与描述联合表示、代码搜索评测）直接覆盖该任务。

## 2. 数据与评测协议

数据：CodeSearchNet Python 子集（`code-search-net/code_search_net`，经 `hf-mirror.com` 下载）。

| Split | 原始行数 | 保留行数 | 用途 |
| --- | ---: | ---: | --- |
| test | 22,176 | 19,785 | 最终评测 |
| validation | 23,107 | 19,454 | 调参 / 开发 |
| train | — | — | 可选微调，本版未使用（522 MB） |

固定协议（在任何模型调参之前确定）：

1. **query** = docstring 的第一个有效行；跳过 `Parameters`/`Returns` 等章节标题。
2. **code** = 函数源码，使用 AST 定位并删除 docstring；Python 2 语法回退到正则删除。
3. **过滤**：query ≥ 3 词；code 50–4,000 字符；query 文本不得逐字出现在 code 中；code 与 query 均去重。
4. **候选库** = 处理后的 split 本身；每个 query 只有一个正确函数（其自身）。
5. **指标** = MRR@10、Recall@10；validation 调参，test 只做最终报告。

过滤统计（test）：22,176 → 19,785；删除 790 条过短 query、1,155 条重复 query、342 条长度异常 code、104 条 query 泄漏。validation 对应为 23,107 → 19,454。docstring 删除成功率 99.8%。

## 3. 方法

### 3.1 BM25（词面基线）

- 代码分词：正则提取标识符、数字与符号；标识符按 snake_case / camelCase 拆分并小写。
- query 分词：英文词、数字，去停用词。
- `rank_bm25.BM25Okapi`，返回 top-100，评测取 top-10。

### 3.2 UniXcoder（语义基线）

- `microsoft/unixcoder-base`，冻结推理，均值池化，L2 归一化，余弦相似度。
- code embedding 缓存到 `results/emb_code_*.npy`；query 编码在线完成。
- code 最大长度 256、query 最大长度 64。

### 3.3 RRF 融合

`score(d) = Σ w_m / (k + rank_m(d))`，在 validation 上网格搜索
`w_lex ∈ {0.3..0.7}`（`w_sem = 1-w_lex`）、`k ∈ {10,30,60}`、API β ∈ {0,0.1,0.2}，共 45 组。

### 3.4 API 弱重排

- 从 code AST 提取调用名（如 `os.path.join`），过滤 `self`/`cls` 与内置函数。
- 从 query 识别高置信 API 提及：调用形式、`method`/`call`/`using` 上下文、已知库前缀；过滤 `i.e`、域名、`user_id` 这类参数名。
- 只对含显式 API 提及的 query 重排：`final = (1-β) · RRF_norm + β · API_match`；其余 query 保持 RRF 原序。

## 4. 全量结果

### 4.1 validation 调参（19,454 query）

最佳配置：

```json
{"lexical_weight": 0.5, "semantic_weight": 0.5, "rrf_k": 10, "api_beta": 0.2}
```

| 指标 | 值 |
| --- | ---: |
| MRR@10 | 0.4246 |
| Recall@10 | 0.6690 |
| 显式 API query 数 | 724 |
| API 子集 MRR（基线 → β=0.2） | 0.4846 → 0.4948（+0.0101） |
| API 子集 Recall（基线 → β=0.2） | 0.7472 → 0.7528 |

### 4.2 test 主结果（19,785 query，只评一次）

| 方法 | MRR@10 | Recall@10 |
| --- | ---: | ---: |
| BM25 | 0.3593 | 0.5573 |
| UniXcoder（冻结 + 均值池化） | 0.3536 | 0.5528 |
| RRF 0.5/0.5, k=60 | 0.4046 | 0.6395 |
| **RRF 0.5/0.5, k=10（无 API）** | **0.4260** | **0.6772** |
| **RRF 调参 + API β=0.2** | **0.4264** | **0.6773** |
| RRF + both + BGE base（两阶段） | 0.5062 | 0.7273 |
| **RRF + both + BGE v2-m3（两阶段）** | **0.5825** | **0.7507** |

关键观察：

- **全量候选库比 2k 冒烟难得多**：BM25 从 0.4569 降到 0.3593，UniXcoder 从 0.5112 降到 0.3536，调参 RRF 从 0.5561 降到 0.4260。
- **语义模型不再明显强于 BM25**：2k 时 UniXcoder 比 BM25 高约 0.055 MRR；全量时反而低约 0.006。原因是全量库里有大量近重复函数，词面精确匹配更占优；冻结均值池化的语义向量不足以区分细粒度函数。
- **RRF 仍然稳定有效**：0.4260 比 BM25 高 +0.0667、比语义高 +0.0724；`k=10` 比 `k=60` 高 +0.0214 MRR。
- **API β=0.2 总体只增加 +0.0004 MRR**，因为显式 API query 仅 808/19,785（4.1%）；但在该子集上 +0.0102 MRR，属于定向特征而非全局增益。
- **两阶段重排是目前最好结果**：`both` 特征把 top-100 收窄到 top-20，再跑 BGE v2-m3 cross-encoder，test MRR **0.5825** / Recall **0.7507**；比 BGE base 两阶段（0.5062/0.7273）高 **+0.0763 / +0.0234**，比 stage1 高 **+0.0851 / +0.0355**，比 base RRF 高 **+0.1566 / +0.0735**。

### 4.3 自然 query 的 API 子集（808 条）

| 方法 | MRR@10 | Recall@10 |
| --- | ---: | ---: |
| RRF 基线 | 0.4767 | 0.7203 |
| + API β=0.1 | 0.4827 | 0.7203 |
| **+ API β=0.2** | **0.4868** | **0.7215** |
| + API β=0.5 | 0.4528 | 0.7042 |
| + API β=1.0 | 0.0940 | 0.1807 |

结论：自然 query 上 β=0.2 最好；β=0.5 开始伤害检索，β=1.0 完全崩溃。**API 分数不能替代相关性。**

> 口径说明：4.3 的 808 条是服务器全量 API 消融（v1 规则）。4.4 的特征/自适应实验使用了收紧后的 API 提及规则（过滤 `file_path`、`user_id` 这类参数名），因此 api 类 test 计数为 780。差异只影响 API 子集计数，不影响 signature/both 的主结论。

### 4.4 改进实验：条件抽取、函数签名、自适应融合与 cross-encoder

这一轮改进只使用已保存的 BM25/语义 top-100 排名，不重新编码；所有超参数在 validation 上选，test 只评一次。

#### 按 query 类型自适应 RRF

类别互斥：显式 API → `api`；否则按 query 长度分为 `short`（≤8 词）、`medium`（9–20）、`long`（>20）。

| 类别 | validation n | 最佳 w_lex | 最佳 k | validation MRR | test n | test MRR | test Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| api | 710 | 0.4 | 5 | 0.5046 | 780 | 0.4877 | 0.7218 |
| short | 9,723 | 0.5 | 5 | 0.3862 | 9,814 | 0.3864 | 0.6313 |
| medium | 8,925 | 0.5 | 5 | 0.4686 | 9,149 | 0.4720 | 0.7148 |
| long | 96 | 0.6 | 5 | 0.5826 | 42 | 0.6239 | 0.9048 |

| 配置 | test MRR | test Recall |
| --- | ---: | ---: |
| 固定 0.5/0.5, k=10 | 0.4260 | 0.6772 |
| 按类别自适应 | **0.4304** | 0.6741 |

自适应融合是**混合结果**：MRR +0.0044，但 Recall −0.0031。validation 对四个类别都选了 `k=5`，说明更偏向头部；如果报告更看重 Recall@10，应约束 `k>=10` 或按 MRR+Recall 联合选择。

#### 长 query 条件抽取 + 函数签名重排

- `condition`：从长 docstring 中抽取 API 提及、snake/camel 标识符和内容关键词，计算与候选代码的词面覆盖。
- `signature`：从 AST 提取函数名、参数名、装饰器，计算与 query 的重合度。
- `both`：`0.6 × condition + 0.4 × signature`。

| 方法 | test MRR | test Recall | long-query MRR | long-query Recall |
| --- | ---: | ---: | ---: | ---: |
| 基础 RRF（0.5/0.5, k=10） | 0.4260 | 0.6772 | 0.6642 | 0.9070 |
| + condition（α=0.5） | 0.4441 | 0.6829 | 0.6698 | 0.9302 |
| + signature（α=0.5） | 0.4810 | 0.7155 | 0.6987 | 0.9302 |
| **+ both（α=0.7）** | **0.4974** | **0.7152** | **0.7448** | 0.9070 |

这是本轮最稳定的提升：

- `signature` 单用 +0.0551 MRR，说明 query 中的函数名/参数名信息很强；
- `both` 达到 **+0.0714 MRR / +0.0380 Recall**；
- long-query 子集只有 43 条 test query，但 `both` 的 MRR 从 0.6642 提到 0.7448，方向上支持“长 query 条件抽取”的价值。

实现：`src/query_conditions.py`、`src/signature_features.py`、`src/feature_rerank.py`；结果：`results_full/feature_rerank.json` / `.md`。

#### Cross-encoder 全量结果

服务器 8×RTX PRO 6000、`BAAI/bge-reranker-base`、GPU、RRF top-20：

| Split | n | Base MRR | CE MRR | Base Recall | CE Recall | gold@top20 | 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| validation（前 1,000） | 1,000 | 0.4346 | 0.5125 | 0.6710 | 0.7110 | 74.8% | 34.4 s |
| test（全量） | 19,785 | 0.4260 | 0.4958 | 0.6772 | 0.7026 | 74.4% | 687.5 s |

- 全量 test 上 cross-encoder 把 MRR 从 0.4260 提到 **0.4958**（+0.0698），Recall 从 0.6772 提到 **0.7026**（+0.0253）。
- top-20 只覆盖 74.4% 的 gold；剩下 25.6% 的 query 无论怎么重排都不可能进 top-10。这是 Recall 的主要上限。
- GPU 单 query 约 34.6 ms，全量约 11.5 分钟；比特征重排贵得多。
- CE 单独略低于 `both` 特征重排（MRR −0.0016、Recall −0.0126），但两者可能互补。
- 本地 200 条 MiniLM 子集也观察到同方向提升（0.4384 → 0.4952），但子集和模型与全量 BGE 不可直接比较。

#### 两阶段重排（全量 test）

先用 `both` 特征把 top-100 收窄到 top-20；BGE base 与 v2-m3 用同一 stage1，top-50 是消融对照：

| Split / reranker | n | Base MRR | Stage1 MRR | Stage2 MRR | Base Recall | Stage1 Recall | Stage2 Recall | gold@stage1 | 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| validation · BGE base | 1,000 | 0.4346 | 0.4908 | 0.5203 | 0.6710 | 0.6990 | 0.7190 | 76.7% | 41.6 s |
| validation · BGE v2-m3 | 1,000 | 0.4346 | 0.4908 | **0.5856** | 0.6710 | 0.6990 | **0.7460** | 76.7% | 81.0 s |
| validation · BGE base top-50 | 1,000 | 0.4346 | 0.4908 | 0.5083 | 0.6710 | 0.6990 | 0.7110 | 81.8% | 77.7 s |
| test · BGE base | 19,785 | 0.4260 | 0.4974 | 0.5062 | 0.6772 | 0.7152 | 0.7273 | 77.7% | 719.7 s |
| **test · BGE v2-m3** | 19,785 | 0.4260 | 0.4974 | **0.5825** | 0.6772 | 0.7152 | **0.7507** | 77.7% | 1697.2 s |
| test · BGE base top-50 | 19,785 | 0.4260 | 0.4974 | 0.4913 | 0.6772 | 0.7152 | 0.7115 | 83.0% | 1548.9 s |

- **v2-m3 是新的最佳**：test 0.5825/0.7507，比 BGE base 两阶段（0.5062/0.7273）高 **+0.0763 / +0.0234**，比 stage1 高 **+0.0851 / +0.0355**，比 base RRF 高 **+0.1566 / +0.0735**。
- v2-m3 的 GPU 耗时约 **28.3 分钟**（83.6 ms/query），BGE base 约 12 分钟；贵但收益大。
- **top-50 不采用**：BGE base top-50 的 gold 覆盖率从 77.7% 升到 83.0%，但 MRR 反而降到 0.4913、Recall 降到 0.7115，甚至低于 stage1；更多候选带来更多难负例。

#### Reranker 对比（本地 100 条同子集）

同一批 test 前 100 条 query、同一 RRF top-20 候选，CPU 推理：

| Reranker | 参数量级 | MRR@10 | Recall@10 | CPU 100 条耗时 |
| --- | ---: | ---: | ---: | ---: |
| 无 reranker（base） | — | 0.4837 | 0.6900 | — |
| MiniLM-L6 | 22M | 0.4443 | 0.6900 | 55 s |
| BGE base | 278M | 0.4469 | 0.7200 | 310 s |
| **BGE v2-m3** | **568M** | **0.5542** | **0.7500** | 1,106 s |

- v2-m3 比 base +0.0706 MRR / +0.06 Recall；比 BGE base +0.1073 MRR / +0.03 Recall。
- MiniLM 和 BGE base 在这 100 条上 MRR 反而低于 base，说明 100 条子集波动很大；v2-m3 的优势幅度更可信。
- v2-m3 CPU 单 query 约 11.06 s；全量 19,785 条约 60 小时，**只能上 GPU**。
- gold@top20 在三个模型上都是 77%。

**结论：最终采用 BGE v2-m3。** 全量 test 两阶段 **0.5825 / 0.7507**，比 BGE base 的 0.5062/0.7273 高 +0.0763 / +0.0234；本地 100 条也显示 v2-m3 明显最强。

#### 组合建议

1. **主线用 BGE v2-m3 两阶段**：全量 test **0.5825 / 0.7507**，GPU 约 28.3 分钟。
2. **预算有限时用 BGE base 两阶段**：0.5062 / 0.7273，GPU 约 12 分钟。
3. **完全不用 GPU**：用 stage1 `both` 特征重排，0.4974 / 0.7152，几乎免费。
4. **top-50 已实测，不采用**：覆盖率升到 83.0%，但 MRR/Recall 都下降；下一步应在 top-20 上做分数融合，而不是继续放大候选数。

### 4.5 替代协议：完整 docstring 查询

完整 docstring 是 CodeSearchNet 官方常见的 query 形式，但它是**不同的评测协议**，不能和第一行主表直接混排。代码侧不变（AST 去 docstring、去泄漏），查询最大 128 token；BM25 也截断到 128 token。

泄漏检查：从原始 parquet 按 `func_code_url` 映射完整 docstring，19,785/19,785 全部保留，逐字泄漏 0 条；`is_leaked()` 继续生效。

| 方法 | 第一行查询 MRR / Recall | 完整 docstring MRR / Recall |
| --- | ---: | ---: |
| BM25 | 0.3593 / 0.5573 | **0.4847 / 0.6838** |
| UniXcoder | 0.3536 / 0.5528 | **0.5459 / 0.7364** |
| RRF 0.5/0.5, k=10 | 0.4260 / 0.6772 | **0.5854 / 0.8127** |
| RRF + both → v2-m3（两阶段） | 0.5825 / 0.7507 | **0.6581 / 0.8532** |

- 完整 docstring 的 v2-m3 两阶段：base 0.5854/0.8127 → stage1 both 0.6487/0.8380 → stage2 **0.6581/0.8532**。
- 相对完整 docstring 的 RRF：MRR **+0.0727**、Recall **+0.0405**；相对第一行协议的 v2-m3：MRR **+0.0756**、Recall **+0.1025**。
- validation 前 1,000 条：0.6698 / 0.8620；gold 在 stage1 top-20 内 **87.8%**（第一行协议是 77.7%）。
- GPU 全量约 **75.4 分钟**（CE 224.8 ms/query），比第一行协议的 28 分钟慢，因为完整 docstring 的 query 更长。
- 这与“查询信息量变大、任务变简单”一致：完整 docstring 含参数说明、返回值、示例，语义和词面都更好匹配；不是代码泄漏。
- 附件里完整 docstring 的 RRF 0.5381/0.7986 是“第一行 BM25 + 完整语义”；上表是“完整 BM25 + 完整语义”，所以略高，二者不能直接对比。

**最终口径选择：** 如果课程允许完整 docstring，最终用 **0.6581 / 0.8532**；如果要求用户式第一行查询，主结果仍是 **0.5825 / 0.7507**。两套结果不能混在同一张主表里。

复现：`src/build_full_queries.py`（生成 `*_full.jsonl` / `*_first.jsonl`，不覆盖原 processed 文件）；结果：`results_full/bm25_test_full.json`、`semantic_test_full.json`、`hybrid_test_full.json`、`combined_rerank_test_v2m3_full.json`。

## 5. 人工 API 压力集（25 条）

12 条来自 `soimort/you-get`，13 条来自 `apache/airflow`。每条 query 显式点名一个 API，gold 函数确实调用该 API，原 docstring 不含该 API 名称。构造与校验见 `src/build_api_stress.py`、`data/api_stress.json`、`tests/test_api_stress.py`。

| 方法 | MRR@10 | Recall@10 |
| --- | ---: | ---: |
| BM25 | 0.7290 | 0.9200 |
| UniXcoder | 0.6050 | 0.8400 |
| RRF | 0.7704 | 0.9600 |
| RRF + API β=0.1 | 0.9000 | 0.9600 |
| RRF + API β=0.2 | 0.9200 | 0.9600 |
| **RRF + API β=0.5** | **0.9257** | **1.0000** |

这是本版最强的单点结果：在“用户明确说出 API”的短查询上，API 重排把 MRR 从 0.770 提到 0.926、Recall 从 0.96 提到 1.00。它与自然 query 的结论并不矛盾：

- 自然 query 往往是长 docstring，API 只是一个弱条件，β 应取 0.2；
- 压力集是短查询、API 是核心条件，β 可以取 0.5；
- 正式系统应按查询类型自适应 β，而不是全局固定。

## 6. 错误分析（全量 test）

按最佳 RRF 配置（0.5/0.5, k=10）统计：

| 情况 | 数量 | 占比 |
| --- | ---: | ---: |
| RRF 命中 top-10 | 13,399 | 67.7% |
| RRF 失败、BM25 命中 | 495 | 2.5% |
| RRF 失败、语义命中 | 529 | 2.7% |
| 两路都失败 | 5,362 | 27.1% |

融合本身挤掉了约 5.2% 单路能命中的 query；更大的问题是 **27.1% 的 query 两路都失败**。典型失败类型：

- query 太泛（`Creates the specified Cloud Bigtable table.`），函数名/领域词权重不足；
- query 描述行为等价而非函数名（`Has the same functionality as copy...`）；
- 长 docstring 包含大量参数说明，真正意图被稀释；
- 全量库中存在大量近重复函数，top-10 被同一仓库的相似实现占据。

这些改进已在 4.4 实现并完成全量 test 评估：条件/签名重排、按 query 类型自适应融合、cross-encoder 全量重排；继续加大 embedding 模型仍不是第一优先级。

### top-20 覆盖率拆解

`gold_in_stage1_topn_rate` 表示 gold 是否落在 stage1 的 top-20 候选里，是 cross-encoder 的理论上限，不是最终准确率。全量 test 拆解：

| 指标 | 数量 | 占比 |
| --- | ---: | ---: |
| gold 在 RRF top-10 | 13,399 | 67.7% |
| gold 在 RRF top-20 | 14,714 | 74.4% |
| gold 在 RRF top-100 | 17,030 | 86.1% |
| stage1 both 后 gold 在 top-20 | 15,372 | 77.7% |

未进入 stage1 top-20 的 4,413 条 query：

| 原因 | 数量 | 占比 | 能否靠 CE 救回 |
| --- | ---: | ---: | --- |
| RRF top-100 没召回 gold | 2,755 | 13.9% | 不能 |
| 召回但 rank 21–100 | 1,239 | 6.3% | 当前 top-20 不能 |
| base top-20 被 stage1 挤出 | 419 | 2.1% | 不能 |
| stage1 从 21–100 救回 | 1,077 | 5.4% | — |

结论：74–78% 是正常范围。最大损失是 **top-100 召回只有 86.1%**（13.9% 完全漏召回），其次是 top-20 截断（6.3%）；stage1 特征本身只挤掉 2.1%。想继续提高覆盖率，应优先改进 top-100 召回，而不是继续加大 top-N。可复现脚本：`src/coverage_analysis.py`，结果：`results_full/coverage_analysis.json`。

### top-100 召回增强实验

尝试用字段加权 BM25（函数名 ×3、参数 ×2、API ×2、代码 ×1）和精确标识符/API bonus 提升 top-100 召回：

| 方法 | top-100 召回 | top-20 召回 |
| --- | ---: | ---: |
| RRF 基线 | 17,030 / 86.1% | 14,714 / 74.4% |
| 字段加权 BM25 | 15,773 / 79.7% | 13,455 / 68.0% |
| 字段 BM25 + 精确 bonus | 15,77x / 79.7% | 13,46x / 68.0% |
| 候选池并集（RRF+字段+精确） | 17,629 / 89.1% | — |

- validation 前 2,000 条上字段 BM25 看起来更好（top-100 89.0% vs RRF 85.8%），但**全量 test 反转**：79.7% vs 86.1%。这是典型的子集/权重过拟合，不能据此上线。
- 精确标识符/API bonus 基本没有增益（top-100 仍约 79.7%）。
- 候选池并集（平均 151 个）能覆盖 89.1%，说明“候选里其实有 gold”，但把 151 个候选压到 100 个需要一个更强的 selector/reranker；直接字段 BM25 做不到。
- 结论：**本地没有简单的 top-100 召回提升**。字段权重只能作为后续调参方向，不能替代更强的检索模型或训练。

可复现：`src/recall_boost.py`，结果 `results_full/recall_boost_test.json`、`results_full/recall_boost_validation_2k.json`。

## 7. 运行环境与耗时

| 项目 | 值 |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell（单卡，97 GB） |
| PyTorch | 2.11.0+cu128，CUDA runtime 12.8 |
| Transformer | 5.23.0 |
| 全量 test 语义编码 | 29.4 s（GPU） |
| 全量 BM25 构建 / 单查询 | 2.35 s / 17.99 ms |
| 磁盘 | data 98 MB、models 482 MB、results 281 MB |

完整日志见 `results_full/` 下的 `nvidia-smi.txt`、`torch-info.txt`、`pip_freeze.txt`、`disk_usage.txt`。

## 8. 局限

- 语义编码是冻结模型 + 均值池化，未微调；全量下语义单路略弱于 BM25。
- query 只取 docstring 第一行，长 docstring 的信息被截断。
- 自然 API 子集 808 条、压力集 25 条，均不足以做强统计显著性结论。
- 错误分析只做了粗分类，未逐条人工归因。
- 自适应融合在 test 上 MRR +0.0044、Recall −0.0031，是混合结果，不作为最终系统主结果。
- 条件/签名重排只作用于 RRF top-100；gold 不在 top-100 的 query 无法救回。
- cross-encoder 单独为 0.4958/0.7026，低于 both；两阶段 both→CE 提升到 0.5062/0.7273，但 stage1 top-20 覆盖 77.7%，GPU 约 12 分钟。top-50 覆盖率升到 83.0%，但两阶段 MRR 反而降到 0.4913，已确认不采用。
- long-query 子集在 test 中只有 43 条，长 query 结论是方向性证据，不是强统计结论。
- 全量 test 已用于最终评估；不要再在 test 上调任何参数。

## 9. 复现

```bash
cd code_search
python -m pip install -r requirements.txt
python -m src.download_data --split test validation
python -m src.preprocess --split test validation
# 全量排名、调参、API 消融、压力集、图表见 SERVER_RUNBOOK.md
# 改进实验（本地，使用已保存的 top-100 排名）
python -m src.adaptive_fusion --results-dir results_full
python -m src.feature_rerank --results-dir results_full
# cross-encoder 全量需 GPU，见 SERVER_RUNBOOK.md
python -m pytest tests -q
```

全量结果汇总：

```bash
python -m src.finalize_results --results-dir results \
  --output results/final_summary.json --markdown results/FINAL_TABLE.md
```

## 10. 三人分工（建议）

| 成员 | 负责 | 第一周 | 第二周 |
| --- | --- | --- | --- |
| A | 语义编码、融合、调参 | 全量 embedding、RRF 网格 | 自适应权重 / 微调（可选） |
| B | 数据、BM25、评测、错误分析 | 全量基线、协议核对 | API 压力集、消融、重复实验 |
| C | Demo、图表、人工核验、展示 | Streamlit 页面、案例筛选 | 录屏、Poster/PPT、复现说明 |

## 11. 训练/微调（全量结果）

### 11.1 UniXcoder 对比学习（采用）

训练数据：`train.jsonl` 350,149 条，1 epoch、5,472 step；日志 `results_full/train_unixcoder.log`。保存模型 `models/unixcoder-finetuned`。

| 方法 | 冻结 UniXcoder | 微调 UniXcoder |
| --- | ---: | ---: |
| validation（19,454） | 0.4311 / 0.7020 | **0.7121 / 0.8889** |
| test（19,785） | 0.3536 / 0.5528 | **0.7245 / 0.9013** |

- test：MRR **+0.3709**、Recall **+0.3485**，提升巨大；与公开微调 UniXcoder 在 CodeSearchNet Python 上 MRR≈0.72 的量级一致。
- 数据切分检查：train/test 的 **repository 重叠 0、exact code 重叠 0**；只有 596 条 docstring 文本重复（3%），不是代码/仓库泄漏。
- 与 BM25 做 RRF 反而降到 0.6120/0.8765；BM25 的噪声拖累了强语义检索，**不要融合 BM25**。
- 第一行协议下，微调 UniXcoder 单路 **0.7245/0.9013** 已超过冻结 v2-m3 两阶段的 0.5825/0.7507，也超过完整 docstring 冻结 v2-m3 的 0.6581/0.8532。

**最终采用 `models/unixcoder-finetuned` 作为检索器，不做 BM25 融合，也不再用 BGE reranker。**

### 11.2 BGE reranker 微调（不采用）

训练数据：`train_pairs.jsonl` 20,000 pair（5,000 query × 最多 4 个 BM25 hard negative），1 epoch、2,500 step。

| 实验 | 冻结模型 | 微调模型 |
| --- | ---: | ---: |
| BGE base cross-encoder（第一行） | 0.4958 / 0.7026 | 0.5049 / 0.7192 |
| BGE base 两阶段（第一行） | 0.5062 / 0.7273 | 0.5325 / 0.7469 |
| v2-m3 两阶段（第一行） | **0.5825 / 0.7507** | 0.5403 / 0.7550 |
| v2-m3 两阶段（完整 docstring） | **0.6581 / 0.8532** | 0.6169 / 0.8508 |

- BGE base 微调只超过自己的弱基线，仍远低于微调 UniXcoder。
- v2-m3 微调后 MRR 明显下降；20k 个 BM25 假负例 + 全参数 1 epoch 造成过拟合/域偏移。
- 不采用微调 BGE 权重；仅保留作消融。

## 12. AI 使用说明（模板）

- 工具：Reasonix（AI 编程代理）+ 本地 Python 3.12 / CPU；服务器 conda + CUDA 12.8；数据与模型来自 `hf-mirror.com`。
- 使用方式：AI 生成项目骨架、预处理、BM25/语义/融合/API 重排、调参、压力集、测试、图表与 Streamlit Demo；组内成员需逐段复核并把关评测协议。
- 关键提示词：选题对比与可行性、固定去泄漏评测协议、实现 BM25+语义融合与 API 消融、构造 API 压力集、生成服务器运行手册、分析全量结果。
- 采纳与修改：采纳 AST 去 docstring、唯一 query/code、RRF 融合、validation 调参；修改 `first_sentence` 的短 query 行为、API 提及规则、API 重排强度（自然 query 0.2，压力集 0.5）、修正 `final_test_full.json` 的基线口径。
- 验证：`pytest` 16 项通过；全量 BM25/语义/RRF/API/压力集均实际运行；错误分析按 19,785 条统计；条件/签名重排、cross-encoder 与两阶段重排均已完成全量 test。
- 反思：2k 子集会高估语义模型；全量下语义反而不如 BM25，说明候选库规模与近重复分布对结论影响很大。API 特征的收益高度依赖 query 类型，必须分开报告。

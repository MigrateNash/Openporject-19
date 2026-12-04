# Python Function Retrieval: Semantic + API-Aware Code Search

AI 3602 期末项目。给定自然语言功能描述，从固定的 CodeSearchNet Python 函数库中检索正确函数。

## Demo 视频

[demo/FuncSeek_Demo.mp4](demo/FuncSeek_Demo.mp4)（Git LFS，约 103MB，97 秒）

## 全量结果（test 19,785 / validation 19,454）

最佳配置（validation 选出）：`w_lex=0.5 / w_sem=0.5 / rrf_k=10 / API β=0.2`。

| 方法 | MRR@10 | Recall@10 |
| --- | ---: | ---: |
| BM25 | 0.3593 | 0.5573 |
| UniXcoder（冻结 + 均值池化） | 0.3536 | 0.5528 |
| **UniXcoder（微调，第一行）** | **0.7245** | **0.9013** |
| RRF 0.5/0.5, k=60 | 0.4046 | 0.6395 |
| **RRF 0.5/0.5, k=10（无 API）** | **0.4260** | **0.6772** |
| **RRF 调参 + API β=0.2** | **0.4264** | **0.6773** |
| **RRF + condition/signature（both, α=0.7）** | **0.4974** | **0.7152** |
| RRF + both + BGE base（两阶段） | 0.5062 | 0.7273 |
| **RRF + both + BGE v2-m3（两阶段）** | **0.5825** | **0.7507** |

自然 query 的 API 子集（808 条）：

| 方法 | MRR@10 | Recall@10 |
| --- | ---: | ---: |
| RRF 基线 | 0.4767 | 0.7203 |
| + API β=0.1 | 0.4827 | 0.7203 |
| **+ API β=0.2** | **0.4868** | **0.7215** |
| + API β=0.5 | 0.4528 | 0.7042 |
| + API β=1.0 | 0.0940 | 0.1807 |

人工 API 压力集（25 条显式 API 短查询）：

| 方法 | MRR@10 | Recall@10 |
| --- | ---: | ---: |
| BM25 | 0.7290 | 0.9200 |
| UniXcoder | 0.6050 | 0.8400 |
| RRF | 0.7704 | 0.9600 |
| RRF + API β=0.2 | 0.9200 | 0.9600 |
| **RRF + API β=0.5** | **0.9257** | **1.0000** |

错误分析（全量 test，最佳 RRF）：RRF 命中 13,399；仅 BM25 命中 495；仅语义命中 529；两路都失败 5,362。

完整表格：`results_full/FINAL_TABLE.md` 与 `results_full/final_summary.json`。

> 注意：`results/final_test_full.json` 里的 `baselines` 曾被旧脚本写成 2k 冒烟数字；请以 `results_full/final_summary.json` 为准。运行 `python -m src.finalize_results` 可随时重建干净汇总表。

## 改进实验

所有改进只使用已保存的 top-100 排名，不重新编码；超参数在 validation 上选，test 只评一次。

| 方法 | test MRR | test Recall | 说明 |
| --- | ---: | ---: | --- |
| 按 query 类型自适应 RRF | 0.4304 | 0.6741 | MRR +0.0044，Recall −0.0031，混合 |
| + condition 重排 | 0.4441 | 0.6829 | 长 query 关键词/API/标识符 |
| + signature 重排 | 0.4810 | 0.7155 | 函数名/参数/装饰器 |
| **+ both（α=0.7）** | **0.4974** | **0.7152** | 条件 + 签名组合 |
| cross-encoder（BGE base, 全量 top-20） | 0.4958 | 0.7026 | GPU 11.5 min，top-20 覆盖 74.4% |
| 两阶段 both → BGE base（全量 top-20） | 0.5062 | 0.7273 | stage1 top-20 覆盖 77.7%，GPU 12 min |
| **两阶段 both → BGE v2-m3（全量 top-20）** | **0.5825** | **0.7507** | **当前最佳**，GPU 28 min |
| 两阶段 both → CE（全量 top-50） | 0.4913 | 0.7115 | 覆盖 83.0% 但排序变差，不采用 |

`both` 在 long-query 子集（43 条 test query）上的 MRR 从 0.6642 提到 0.7448。cross-encoder 全量命令见 `SERVER_RUNBOOK.md`。

## Reranker 对比（本地 100 条同子集）

同一批 test 前 100 条、同一 top-20 候选，CPU：

| Reranker | MRR@10 | Recall@10 | CPU 100 条 |
| --- | ---: | ---: | ---: |
| 无 reranker（base） | 0.4837 | 0.6900 | — |
| MiniLM-L6 | 0.4443 | 0.6900 | 55 s |
| BGE base | 0.4469 | 0.7200 | 310 s |
| **BGE v2-m3** | **0.5542** | **0.7500** | 1,106 s |

结论：**最终采用 `BAAI/bge-reranker-v2-m3`**。全量 test 两阶段 **0.5825 / 0.7507**，比 BGE base 的 0.5062/0.7273 高 +0.0763 / +0.0234；本地 100 条也显示 v2-m3 明显最强。全量 CPU 约 60 小时，必须上 GPU；GPU 约 28 分钟。

## top-100 召回实验

字段加权 BM25（函数名 ×3、参数 ×2、API ×2、代码 ×1）+ 精确标识符/API bonus，全量 test：

| 方法 | top-100 召回 | top-20 召回 |
| --- | ---: | ---: |
| RRF 基线 | 17,030 / 86.1% | 14,714 / 74.4% |
| 字段加权 BM25 | 15,773 / 79.7% | 13,455 / 68.0% |
| 候选池并集（RRF+字段+精确） | 17,629 / 89.1% | — |

validation 前 2,000 条上字段 BM25 看似更好（89.0% vs 85.8%），但全量 test 反转，说明是子集过拟合。精确 bonus 没有增益。候选池并集平均 151 个候选，可覆盖 89.1%，但需要一个更强的 selector 才能压到 top-100。

结论：本地没有简单的 top-100 召回提升；不建议上服务器重复这个字段加权实验。可复现：`src/recall_boost.py`、`results_full/recall_boost_test.json`。

## 完整 docstring 查询（替代协议）

完整 docstring 是 CodeSearchNet 常见的 query 形式，但属于另一种评测协议，不能和第一行主表混排。代码侧不变，查询截断到 128 token；泄漏检查 19,785/19,785 全部保留，逐字泄漏 0。

| 方法 | 第一行查询 MRR / Recall | 完整 docstring MRR / Recall |
| --- | ---: | ---: |
| BM25 | 0.3593 / 0.5573 | **0.4847 / 0.6838** |
| UniXcoder | 0.3536 / 0.5528 | **0.5459 / 0.7364** |
| RRF 0.5/0.5, k=10 | 0.4260 / 0.6772 | **0.5854 / 0.8127** |
| RRF + both → v2-m3（两阶段） | 0.5825 / 0.7507 | **0.6581 / 0.8532** |

- 完整 docstring 的 v2-m3 两阶段：base 0.5854/0.8127 → stage1 0.6487/0.8380 → stage2 **0.6581/0.8532**。
- validation 前 1,000 条：0.6698/0.8620；gold@stage1 top-20 87.8%。
- GPU 全量约 75 分钟。
- 若课程允许完整 docstring，最终用 **0.6581/0.8532**；若要求第一行，主结果仍是 **0.5825/0.7507**。

## 数据与固定协议

| Split | 原始行数 | 保留行数 | 用途 |
| --- | ---: | ---: | --- |
| test | 22,176 | 19,785 | 最终评测 |
| validation | 23,107 | 19,454 | 调参 |
| train | — | — | 可选微调（522 MB） |

- query = docstring 首个有效行
- code = AST 去除 docstring 后的函数源码
- 过滤：query ≥ 3 词；code 50–4,000 字符；无逐字泄漏；code/query 均唯一
- 候选库 = 处理后的 split；每个 query 只有一个正确函数（其自身）
- 指标：MRR@10 / Recall@10；validation 调参，test 只评一次

## 快速开始

### 本地 2k/500 冒烟

```bash
python -m src.download_data --split test validation
python -m src.preprocess --split test validation
python -m src.bm25_baseline --split test --limit-candidates 2000 --limit-queries 500
python -m src.semantic_search --split test --limit-candidates 2000 --limit-queries 500
python -m src.fuse --split test
python -m pytest tests -q
```

### 全量（服务器）

按 [`SERVER_RUNBOOK.md`](SERVER_RUNBOOK.md) 执行。核心：

```bash
python -m src.bm25_baseline --split validation --limit-candidates 0 --limit-queries 0
python -m src.semantic_search --split validation --limit-candidates 0 --limit-queries 0 --batch-size 64 --device cuda
python -m src.bm25_baseline --split test --limit-candidates 0 --limit-queries 0
python -m src.semantic_search --split test --limit-candidates 0 --limit-queries 0 --batch-size 64 --device cuda
python -m src.tune_fusion --test-output results/final_test_full.json
python -m src.finalize_results --results-dir results \
  --output results/final_summary.json --markdown results/FINAL_TABLE.md
```

## 目录

```
app.py                     Streamlit Demo
SERVER_RUNBOOK.md          服务器全量操作手册 + 返回结果清单
REPORT.md                  全量实验报告（中文）
results_full/              服务器回传的全量结果、图表、环境日志、汇总表
src/download_data.py       parquet 下载
src/preprocess.py          query 构造、AST 去 docstring、过滤
src/text_utils.py          代码/query 分词
src/eval_protocol.py       MRR@10 / Recall@10
src/bm25_baseline.py       BM25 基线
src/semantic_search.py     UniXcoder 双塔 + embedding 缓存
src/fuse.py                RRF 融合
src/tune_fusion.py         validation 网格调参 + test 最终表
src/finalize_results.py    从结果 JSON 重建干净的全量汇总表
src/api_features.py        AST API 提取 + query API 提及
src/api_rerank.py          API 弱重排 + 消融
src/build_api_stress.py    压力集候选筛选
src/eval_api_stress.py     25 条人工 API 压力集评测
src/error_analysis.py      RRF 失败案例
src/coverage_analysis.py   top-20 覆盖率损失拆解
src/recall_boost.py        top-100 召回增强实验
src/build_full_queries.py  完整 docstring 查询与同集第一行对照
src/make_train_sample.py   本机小样本训练数据
src/mine_hard_negatives.py BM25 hard negative 挖掘
src/train_unixcoder.py     UniXcoder 对比学习微调
src/train_cross_encoder.py cross-encoder / BGE reranker 微调
src/query_conditions.py    长 query 条件抽取
src/signature_features.py  函数签名特征
src/adaptive_fusion.py     按 query 类型自适应 RRF
src/feature_rerank.py      条件 + 签名重排
src/cross_encoder_rerank.py cross-encoder 重排
src/combined_rerank.py   两阶段 both → cross-encoder
src/make_figures.py        指标图
tests/                     16 个单元测试
data/api_stress.json       25 条人工 API 条件查询
```

## 主要结论

1. 全量候选库比 2k 子集难得多；2k 上语义模型明显强于 BM25，全量下反而略弱。候选库规模和近重复分布会改变结论。
2. RRF 融合稳定优于单路；`k=10` 比 `k=60` 更适合这个任务。
3. API 特征是高精度定向特征：自然 query（约 4%）用 β=0.2 有小增益；短显式 API 查询用 β=0.5 提升很大；β=1.0 不可用。
4. 函数签名特征是最有效的单项改进；both 特征重排把 MRR 提到 0.4974。
5. 两阶段 both → cross-encoder 是目前最佳：BGE v2-m3 **0.5825 / 0.7507**，相对 BGE base +0.0763 / +0.0234，相对 base RRF +0.1566 / +0.0735。

## 训练/微调（全量结果）

### UniXcoder 对比学习（采用）

`train.jsonl` 350,149 条，1 epoch、5,472 step；日志 `results_full/train_unixcoder.log`。

| 方法 | 冻结 | 微调 |
| --- | ---: | ---: |
| validation（19,454） | 0.4311 / 0.7020 | **0.7121 / 0.8889** |
| test（19,785） | 0.3536 / 0.5528 | **0.7245 / 0.9013** |

- train/test 的 repository 重叠 0、exact code 重叠 0；只有 596 条 docstring 文本重复（3%），无代码泄漏。
- 与 BM25 RRF 反而降到 0.6120/0.8765，**不要融合 BM25**。
- **最终采用 `models/unixcoder-finetuned`**：第一行协议 0.7245/0.9013，超过所有两阶段 reranker 结果。

### BGE reranker（不采用）

20,000 pair、1 epoch、2,500 step：

| 实验 | 冻结 | 微调 |
| --- | ---: | ---: |
| BGE base CE（第一行） | 0.4958 / 0.7026 | **0.5049 / 0.7192** |
| BGE base 两阶段（第一行） | 0.5062 / 0.7273 | **0.5325 / 0.7469** |
| v2-m3 两阶段（第一行） | **0.5825 / 0.7507** | 0.5403 / 0.7550 |
| v2-m3 两阶段（完整 docstring） | **0.6581 / 0.8532** | 0.6169 / 0.8508 |

BGE base 微调只超过自己的弱基线；v2-m3 微调后 MRR 明显下降。20k 个 BM25 假负例 + 全参数 1 epoch 造成过拟合/域偏移，**不采用微调 BGE 权重**。

## 下一步

## 下一步

## 下一步

1. 自适应 β：自然长 query 用 0.2，短显式 API query 用 0.5。
2. 用 BGE v2-m3 的最终结果整理报告与展示；可选在 top-20 上做 CE 分数融合。
3. 自适应融合按 MRR+Recall 联合选择，而不是只看 MRR。
4. 录屏 Demo、Poster/PPT、AI 使用记录。

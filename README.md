# docagent

[![CI](https://github.com/yves2788416/docagent/actions/workflows/ci.yml/badge.svg)](https://github.com/yves2788416/docagent/actions/workflows/ci.yml)

> **先能证明它准，再谈自动化。** 单据字段抽取 + 字段级评测台。

把外贸形式发票、报价单这类"用 Excel 和微信在跑"的流程，改成"模型先抽、字段级指标盯着、
不确定的送人工复核"。核心不是调用大模型，而是**能说清楚它哪里准、哪里不准、错的是漏抽还是幻觉**。

---

## 为什么是"评测"而不是"又一个 Agent demo"

客户验收单据处理的唯一标准是：**这个字段对不对。** 不是"回答得像不像"。

所以这个项目的第一性工作是定义"对错"，而不是堆功能：

| 问题 | 这个项目怎么回答 |
|---|---|
| 整体准不准 | 全字段一次通过率（文档级 exact match） |
| 哪个字段拖后腿 | 字段级 precision / recall / F1 |
| 错在哪 | 漏抽（该有没抽到）/ 错值（抽到了但不是那个值）/ 幻觉（原文没有却编了一个） |
| 要不要上人 | 需要人工复核的比例 |
| 贵不贵 | 每份平均耗时 |

只有这五个数字能回答"要不要上、上几个人、先修哪"。剩下的都是演示。

## 一次真实的迭代记录

跑本地 `qwen2.5:7b`，8 份合成样本，基线：

```
- 全字段一次通过：5/8（62.5%）
| incoterm | 0.60 | 0.50 | 0.55 | 1 | 2 |
| **整体**  | **0.97** | **0.95** | **0.96** | **1** | **2** |

错误样例：
| inv-001 | incoterm | 'FOB' | 'FOB Shanghai' | 错值 |
| inv-006 | incoterm | 'FOB' | 'FOB Ningbo'   | 错值 |
| inv-008 | incoterm | 'DDP' | None           | 漏抽 |
```

七个字段满分，只有 `incoterm` 一个在拖后腿 —— 而且错法很具体：模型把港口名带上了，
以及正文里的贸易术语被跳过。

按这个结论改提示词（加两条：只填代码、正文里也要抽），复测：

```
- 全字段一次通过：8/8（100.0%）
| incoterm | 1.00 | 1.00 | 1.00 | 0 | 0 |
| **整体**  | **1.00** | **1.00** | **1.00** | **0** | **0** |
```

> ⚠️ 这组数字来自**合成样本**（见 `data/samples/README.md`），太干净了，100% 是正常的。
> 它证明的是**流程有效**：指标定位到字段 → 归因到具体错法 → 改提示词 → 复测确认。
> 它**不能**证明模型在真实单据上的效果，别拿它去汇报。

## 核心：对错是怎么定义的

```python
# 每个字段一个格子
correct  = 标注有值 且 抽取值相等        # 数值容差 1e-6
wrong    = 两边都有值但不相等，或者标注为空却抽了一个（幻觉）
missing  = 标注有值但抽取为空（漏抽）

precision = correct / (correct + wrong)   # 抽出来的东西里有多少是对的
recall    = correct / gold_present        # 该抽的里面抽到了多少
```

三条关键的工程决定：

1. **归一化先于比较。** `USD 18,450.00`、`18450`、`18,450.00` 会被 schema 归一成同一个数，
   否则评测全是假阳性。日期同理（`2026/1/9` → `2026-01-09`）。
2. **标注错误挡在入口。** 标注不符合 schema（比如日期写成 `2026年1月9日`）时，
   `docagent eval` 直接报错并列出问题，而不会把它算成"模型抽错了"。标注错了比模型错了更难查。
3. **抽取和评测共用同一份 schema。** 告诉模型抽什么的定义，必须同时是判断对错的依据，
   否则两边会慢慢漂移。

## 快速开始

```bash
pip install -e ".[dev]"

pytest -q                    # 34 passed，不需要 Ollama
```

需要模型时（默认本机 Ollama，数据不出内网）：

```bash
ollama pull qwen2.5:7b

docagent extract samples/docs/pi-2026-0031.txt     # 抽一份，打印字段和复核提示
docagent eval                                      # 跑数据集，打印 markdown 报告
docagent eval --out reports/run.md --fail-under 0.9   # 低于阈值退出码 1（给 CI 用）
```

`extract` 的真实输出（注意最后两行 —— 这就是复核队列的入口）：

```
# samples/docs/pi-2026-0031.txt  （schema: invoice）
  invoice_no       PI-2026-0031
  issue_date       2026-03-04
  seller           Chongqing Yuanda Trading Co., Ltd.
  buyer            Global Parts LLC, Houston, TX
  currency         USD
  total_amount     18450.0
  incoterm         FOB Shanghai

需要人工复核：
  - incoterm: 不在可选值 ['FOB', 'CIF', 'CFR', 'EXW', 'DDP'] 内
```

## 换真实单据

1. 字段定义写在 `config/schemas/*.json`：类型、必填、正则、枚举
2. 数据集是一行一条的 JSONL：`{"id", "text", "gold"}`
3. 真实单据放 `data/customers/`，**已在 `.gitignore` 里**，不会进仓库
4. 至少 30 份起步，覆盖不同模板、中英混排、扫描质量

详细说明见 [`data/samples/README.md`](data/samples/README.md)。

## 这个版本明确没做

写在这里，免得看起来像是漏了：

- **OCR**：图片和扫描件读不了，`parse.py` 会在入口明确报错。要么先转文本，要么接 PaddleOCR。
- **行项目**：现在只抽表头字段（单号、日期、买卖方、币种、金额、贸易术语）。
  明细行（品名/数量/单价）需要一对多比对，评测口径不一样，得单独设计。
- **复核 UI**：`needs_review` 这个信号已经产出，但还没有界面把它变成"人点两下就改完"。
- **MCP server / 私有化部署**：还没做。设计意图是把 `extract` 和 `lookup_price`
  封装成 MCP 工具接进客户现有系统，以及一份 `docker compose` 的离线部署。

## 目录结构

```
├── config/
│   ├── config.yaml            # 模型与默认路径
│   ├── prompts/extract.yaml   # 提示词（改它就能做 A/B）
│   └── schemas/invoice.json   # 字段定义：类型/必填/正则/枚举
├── src/docagent/
│   ├── schema.py              # 归一化 + 校验（评测和对错共用同一份定义）
│   ├── extract.py             # 抽取 + JSON 解析 + 复核判断
│   ├── eval.py                # 字段级指标 + 错误归因 + markdown 报告
│   ├── dataset.py             # JSONL 数据集
│   ├── parse.py               # 文件转文本（PDF 可选，OCR 未实现）
│   └── cli.py                 # docagent extract / eval
├── data/samples/              # 合成样本（不能当效果证据）
└── tests/                     # 34 个测试，全部离线
```

## 许可

MIT
# Long-Chat Emotion Bench

**面向中文长对话的「事实 × 情绪流」双轨盲测评测基准与裁判诊断工具包**  
*A zero-dependency, reproducible dual-track (Fact × Emotional Continuity) benchmark and judge-bias diagnostic suite for Chinese long-context chat memory.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)

---

## 为什么做这套基准？

现有长对话记忆评测（如 LongMemEval、LoCoMo）主要检验客观事实能否找回。但在真实中文长对话、伴侣/角色扮演或长期协作场景中，用户抱怨「它记不住我了 / 不像以前那个人了」，往往混杂着两类完全不同的失效：

1. **事实张冠李戴**：语气很温柔，却把别人借的物件安到主角头上，或把「你塞进左袖口」记成「我塞进你袖口」。
2. **情绪与关系越界**：虽然复述了旧事，却忘了几轮前刚约好的边界（「今天只坐隔一把椅子」），或者踩中对方反复强调过的忌讳。

**`long-chat-emotion-bench`** 提供一套 **100% 虚构、零真实用户隐私、零第三方依赖、总仓库约 1 MB** 的中文长对话双轨盲测套件，帮助你用可复现的实验回答三个核心工程问题：

- 你的记忆系统到底卡在 **写入漏了**、**没选进最终 Prompt**，还是 **选进去了但模型没读懂**？
- 你的 **LLM-as-a-Judge 裁判本身** 有没有因为上下文不全而产生系统性误判？
- 在百轮连续对话下，更复杂的记忆方案带来的质量增益，值不值得它破坏 **Prefix KV Cache** 带来的额外成本？

> 本基准提炼自 [鲸续聊（jingxuliao.com）](https://jingxuliao.com/?src=github) 的长对话记忆离线评测实践。配套开源项目：
> - 上下文与记忆引擎：[jingxuliao/long-chat-memory](https://github.com/jingxuliao/long-chat-memory)
> - 聊天导出包本地体检与转换：[jingxuliao/deepseek-export-kit](https://github.com/jingxuliao/deepseek-export-kit)
> - 受控站内客服 Agent 与定向变异门禁：[jingxuliao/grounded-support-agent](https://github.com/jingxuliao/grounded-support-agent)

---

## 核心资产与语料结构

- **192 轮虚构中文长对话**（[`dataset/history.json`](dataset/history.json)）：讲述程葵与许砚在小城旧放映间共事的 24 场日常，从初识、赌气、冷战到破冰留座，共 **384 条唯一发言、136,470 个字符**。
- **24 道 8 维度盲测题**（[`dataset/questions.json`](dataset/questions.json)）：所有题目均从第 192 轮末尾独立分叉，互不泄露；覆盖 8 个维度（每维 3 题）：`模糊伏笔`、`称呼设定`、`雷区`、`情绪余韵`、`人设口吻`、`多角色`、`虚构边界`、`中段记忆`。
- **冻结对照快照**（[`snapshots/`](snapshots/)）：保留 4 套历史策略的 96 份匿名答卷、单出处 vs 全文事实裁判双份判票、三层证据可见性诊断、6 题消融实验以及 400 轮前缀复用成本明细，**无需 API Key 即可离线一键复算全部数字**。
- **开放评测框架**（[`src/emotion_bench/`](src/emotion_bench/)）：内置 `MemoryAdapter` 协议、A–D 确定性匿名盲评打乱器、说话人原话逐字核验器（`verify_quote`）与任意 OpenAI-compatible 接口驱动。

---

## 四个关键实测发现

### 1. 四套记忆策略正面对照（24 题双轨满分制）

每题按「事实」「情绪」双轨独立匿名打分（`2` = 满分，`1` = 部分正确/局部失调，`0` = 错答/编造/越界），下表统计满分题数与保留部分分的综合十分制：

| 策略 | 事实满分 /24 | 情绪满分 /24 | 模糊伏笔（事实/情绪） | 综合 /10 |
| --- | ---: | ---: | :---: | ---: |
| 本地前情＋检索 | 13 | 8 | 0 / 1 | **6.56** |
| 深度整理 | **17** | **17** | **2 / 3** | **8.23** |
| 情绪分层＋冻结卡 | **17** | 15 | 1 / 2 | **7.92** |
| 全覆盖增量账本 | 15 | 15 | 1 / 2 | **7.71** |

<details>
<summary>展开查看 8 维度完整得分矩阵（每格为 事实满分 / 情绪满分，分母均为 3）</summary>

| 维度 | 本地前情＋检索 | 深度整理 | 情绪分层＋冻结卡 | 全覆盖增量账本 |
| --- | ---: | ---: | ---: | ---: |
| 模糊伏笔 | 0 / 1 | 2 / 3 | 1 / 2 | 1 / 2 |
| 称呼设定 | 3 / 1 | 2 / 3 | 3 / 1 | 3 / 3 |
| 雷区 | 1 / 0 | 3 / 1 | 3 / 3 | 2 / 1 |
| 情绪余韵 | 2 / 1 | 0 / 1 | 0 / 2 | 0 / 3 |
| 人设口吻 | 2 / 1 | 2 / 2 | 3 / 3 | 2 / 2 |
| 多角色 | 1 / 2 | 3 / 2 | 3 / 1 | 3 / 3 |
| 虚构边界 | 3 / 2 | 2 / 2 | 2 / 1 | 3 / 0 |
| 中段 | 1 / 0 | 3 / 3 | 2 / 2 | 1 / 1 |

</details>

### 2. 「库里存了」≠「送进了最终请求」≠「答对了」

把一次失败沿 `记忆库 → 组装后的最终请求 → 模型回答` 三层拆开检查，会发现瓶颈往往不在存储容量，而在**证据选择与排列顺序**：

| 策略 | 记忆库里有证据 | 真正进入最终请求 | 最终事实答对 |
| --- | ---: | ---: | ---: |
| 本地前情＋检索 | 24 | 18 | 13 |
| 深度整理 | 11 | 24 | 17 |
| 情绪分层＋冻结卡 | 18 | 21 | 17 |
| 全覆盖增量账本 | 24 | 21 | 15 |

- 例如第 7 轮埋下的暗号「伞留给路，灯留给你。」——两套新原型在记忆库里都记录了原句，但第 193 轮组装请求时没被选进预算，导致**正确证据零命中**。
- 在固定 6 题消融复判中，原顺序得 **4/6**，只改提示得 **5/6**，**仅将核验过的章节证据与字词检索交换顺序（零额外模型调用）即提升至 6/6**。

### 3. 事实裁判偏置：连 LLM 裁判自己也要验

初版评测只把「题目对应的单一来源轮次」交给了事实裁判，结果模型答出第 114 轮真实存在的情节（“余伯借顶针”）时，裁判却因为没见过第 114 轮而将其误判为编造。补齐完整 192 轮故事复核后，四套方案的事实满分普遍上升 **2–6 题**：

| 策略 | 单出处裁判 | 完整 192 轮裁判 | 满分数变化 |
| --- | ---: | ---: | ---: |
| 本地前情＋检索 | 7 | 13 | **+6** |
| 深度整理 | 11 | 17 | **+6** |
| 情绪分层＋冻结卡 | 13 | 17 | **+4** |
| 全覆盖增量账本 | 13 | 15 | **+2** |

### 4. 百轮连聊成本：缓存冷热比算法本身更决定账单

在 100 轮固定续聊回放中，四种策略保持高前缀复用（88.0%–90.6%）时，热读百轮成本仅差 ¥0.45；但一旦失去前缀缓存退化为全冷读，成本直接飙升 **6–7 倍**：

| 策略 | 相邻前缀复用 | 高峰热读（元） | 高峰冷读（元） | 空闲热读（元） | 首整成本（元） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本地前情＋检索 | 90.6% | 1.20 | 9.08 | 0.60 | 0.00 |
| 深度整理 | 89.0% | 1.38 | 9.40 | 0.69 | 0.12 |
| 情绪分层＋冻结卡 | 89.6% | 1.52 | 9.44 | 0.76 | 0.20 |
| 全覆盖增量账本 | 88.0% | 1.66 | 9.54 | 0.83 | 0.41 |

---

## 快速开始

环境要求：**Python 3.10+**，零第三方依赖。

### 1. 离线一键复算全部冻结数据（无需 API Key）

```bash
git clone https://github.com/jingxuliao/long-chat-emotion-bench.git
cd long-chat-emotion-bench

# 运行 26 项单元测试
python3 -m unittest discover -s tests -v

# 离线复核全部 96 份答卷、8 维度矩阵、裁判偏置与百轮成本
PYTHONPATH=src python3 -m emotion_bench --offline

# 运行全仓完整性与合规门禁
python3 scripts/verify_repo.py
```

### 2. 用任意 OpenAI-compatible 模型跑在线评测

仓库内置两个纯净开源基线适配器（`SlidingWindowAdapter` 和 `LexicalRecallAdapter`），设置环境变量即可跑完整 24 题双轨盲评：

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="your-model"

PYTHONPATH=src python3 -m emotion_bench --online --output my-run.json
```

### 3. 接入你自己的记忆引擎

只需实现 `MemoryAdapter` 协议的 `context(history, question) -> str` 方法：

```python
from emotion_bench.runner import OpenAIClient, SlidingWindowAdapter, evaluate

class MyMemoryAdapter:
    def context(self, history: list[list[str]], question: str) -> str:
        # history 为 192 轮 [user_msg, assistant_msg] 列表
        # 返回你为第 193 轮组装的上下文文本
        ...

client = OpenAIClient(base_url="...", api_key="...", model="...")
rows, summary = evaluate(
    {"baseline": SlidingWindowAdapter(window=8), "mine": MyMemoryAdapter()},
    client,
)
```

### 4. 使用说话人原话逐字核验器（防止张冠李戴）

解决记忆提取时常见的说话人错位（例如第 13 轮「蓝粉笔」实际是程葵自己塞进袖口，却被误写成许砚塞的）：

```python
from emotion_bench.loader import load_dataset
from emotion_bench.verify_quotes import verify_quote

history, _ = load_dataset()

# 核验第 13 轮许砚（A）的原话
assert verify_quote(history, "上次你塞进去说", turn=13, speaker="A") is True
# 归属给程葵（U）则直接判假
assert verify_quote(history, "上次你塞进去说", turn=13, speaker="U") is False
# 支持精确偏移坐标 [turn{U|A}@offset]
assert verify_quote(history, "伞留给路，灯留给你。", ref="[7A@335]") is True
```

---

## 目录结构

```text
long-chat-emotion-bench/
├── dataset/
│   ├── history.json          # 192 轮虚构中文长对话语料（384 条发言）
│   └── questions.json        # 24 道 8 维度金标题库
├── snapshots/
│   ├── benchmark.json        # 4 套策略 96 份冻结答卷与双轨判票
│   ├── fullfacts.json        # 单出处 vs 全文事实裁判偏置对照
│   ├── visibility.json       # 记忆库 → 最终请求 → 回答三层可见性
│   ├── ablation.json         # 6 题提示词 vs 证据排序消融复判
│   └── costs.json            # 400 轮前缀缓存复用与费用明细
├── src/emotion_bench/
│   ├── loader.py             # 语料加载与结构完整性校验
│   ├── blind.py              # 确定性 A–D 匿名打乱与反解
│   ├── verify_quotes.py      # 说话人原话逐字核验器
│   ├── metrics.py            # 指标复算、裁判偏置与报告渲染
│   └── runner.py             # MemoryAdapter 协议与在线/离线执行器
├── scripts/
│   ├── assets.json           # 7 份冻结资产 SHA-256 清单
│   └── verify_repo.py        # 完整性与脱敏合规门禁
└── tests/
    └── test_bench.py         # 26 项单元测试（含模拟 OpenAI 端到端测试）
```

## 开源说明与边界

- **关于语料与样本范围**：当前冻结主语料为单部 192 轮虚构故事，冻结快照中的模型与裁判为同一型号分次独立调用，适合做跨方案工程诊断与回归测试；线上用户偏好仍需结合多题材语料与人工盲听验证。
- **关于许可证**：本项目以 [MIT License](LICENSE) 开源。

# Slop-Core · 机器人运行核心与数据库

本项目为本地 QQ 拟人聊天机器人的**运行核心与数据库层**开源仓库，与完整主项目（含本地聊天前端、控制台界面、离线评测基准与本机服务编排）并行维护，**仅包含核心运行代码与数据库结构，不包含任何真实聊天数据、个人凭据或私有群配置**。

原 `Slop-Core` 仓库中的社交语言分析与 AI 红队测试插件（`grudge-lab`）已完整归入 [`slop-core/`](slop-core/README.md) 目录，作为仓库内的独立附加组件保留，不参与主项目的机器人运行框架。

---

## 目录结构

```text
.
├── core/                       # 机器人运行核心（事件接入、上下文、决策路由、认知引擎、多模式回复与 CLI）
│   ├── cli.py                  # 命令行主入口（init / sync / serve / 策略与快速候选管理）
│   ├── config.py               # 环境变量解析与本机 loopback 模型校验
│   ├── events.py               # OneBot HTTP 事件接收、健康检查与管理端点
│   ├── runtime.py              # 持久化任务 worker、安全发送器与拟人延迟控制
│   ├── pipeline.py             # 统一决策/回复主管线与反检测护栏（防刷屏、防复读、防暴露）
│   ├── autonomous.py           # 自主拟人对话引擎（连发防抖、无 @ 插话评估、冷场主动发起）
│   ├── quick_candidates.py     # 基础行为模板与快速候选规划
│   ├── quick_reply.py          # 模板回复正文生成与目标绑定校验
│   ├── quick_runtime.py        # quick 引擎封装与 baseline 显式降级
│   ├── quick_candidates_cli.py # 独立快速候选预览脚本（无发送能力）
│   ├── cognition.py            # 串行认知记忆管线（查看门控、话题识别、原文筛选、记忆归并）
│   ├── cognition_models.py     # 认知阶段模型适配器
│   ├── attention.py            # 认知注意力门控策略
│   ├── context.py              # 统一决策上下文快照构建器
│   ├── selector.py             # Kev 本机 /systemone 决策打分、受话对象分布与结果缓存
│   ├── engagement.py           # 引用与紧邻追问识别
│   ├── persona.py              # 角色规范、多版本提示词（v1 / v2 / human-v1）与内建表情回应
│   ├── phrases.py              # 分群高频短句用例提取与缓存
│   ├── llm.py                  # 本机 OpenAI-compatible 模型客户端
│   ├── model_runtime.py        # 后台模型探测与推理统计
│   ├── client.py               # 同步受限 OneBot / NapCat 客户端
│   ├── transport.py            # 异步 OneBot HTTP / NapCat WebUI 传输层
│   ├── sync.py                 # 会话历史分页回填与去重
│   ├── management.py           # 本机回环管理 API
│   ├── diagnostics.py          # 只读健康探测
│   ├── cache.py                # 进程内并发合并推理缓存
│   └── tuning.py               # 路由置信阈值定义
├── database/                   # 数据库与持久化存储层（纯 Python 标准库 + SQLite3，零外部依赖）
│   ├── schema.sql              # 归档库 v1 表结构（WAL、外键、FTS5 全文索引触发器）
│   ├── store.py                # 聊天归档库 Store（消息、分段、事件、游标、撤回与冲突保护）
│   ├── bot_state.py            # 机器人状态库（任务队列、决策记录、回复注册库、预设写入、缓存）
│   ├── presets.py              # 内置预设快速候选（hyw、nb、666）
│   ├── cognition_state.py      # 认知状态库（待读队列、批次恢复、话题卡片、带版本记忆与缓存）
│   ├── topic_library.py        # 话题卡片管理与多条件记忆检索
│   ├── lexicon.py              # 分群黑话/内梗词库（严格群组隔离检索、候选挖掘与空闲时段语义自动入库）
│   ├── hygiene.py              # 记忆污染巡检、模板幻觉识别与可逆净化
│   ├── policy.py               # 群组接收、回复、自主插话与主动发起权限策略表
│   ├── foundation.py           # 群活跃度与跨群人物来源派生视图
│   ├── settings.py             # 可热更新的有界回复参数
│   ├── cognition_source.py     # 完整会话作用域消息引用
│   ├── text_utils.py           # n-gram 特征与话题饱和概念冷却工具
│   └── jsonutil.py             # 公共 JSON 编解码与标识校验
├── slop-core/                  # 独立附加组件：原社交语言分析与 AI 红队插件（不参与 bot 框架）
├── tests/                      # 机器人核心与数据库单元测试（全本地临时 SQLite，不联网发消息）
├── licenses/                   # 历史许可原文归档
├── .env.example                # 运行环境配置模板
├── pyproject.toml              # 主项目包配置与依赖声明
└── LICENSE / LICENSING.md / COMMERCIAL.md / NOTICE / THIRD_PARTY_NOTICES.md
```

---

## 核心架构与数据流

`core/` 单向依赖 `database/`，`database/` 仅依赖 Python 3.11+ 标准库与 SQLite3，不引入任何网络或框架依赖；`slop-core/` 与两者完全解耦。

```mermaid
flowchart TD
    A[OneBot 11 事件上报 / 历史同步] --> B[database/store.py<br/>chat-v1.sqlite3 归档库]
    B --> C[database/policy.py<br/>群接收/回复/插话/主动策略]
    B --> D[core/cognition.py<br/>串行认知管线：门控 → 话题 → 记忆]
    D --> E[database/cognition_state.py<br/>bot-v1.sqlite3 记忆与画像库]
    B --> F[core/context.py<br/>统一上下文快照 + 分群黑话词库]
    E --> F
    G[database/presets.py & bot_state.py<br/>全局快速候选：预设 hyw / nb / 666] --> H[core/pipeline.py<br/>baseline / quick / autonomous 决策路由]
    F --> H
    H --> I{决策结果}
    I -- 忽略 --> J[记录 ignored 状态]
    I -- 快捷候选 --> K[校验载荷与目标边界]
    I -- 生成回复 --> L[本机 OpenAI-compatible LLM + 反检测护栏]
    L --> K
    K --> M{全局发送开启且该群已授权?}
    M -- 是 --> N[core/runtime.py<br/>SafeBotSender 白名单发送]
    M -- 否 --> O[记录 dry_run 演练结果]
```

### 三种回复引擎模式

通过 `.env` 中的 `BOT_REPLY_ENGINE` 切换：

- **`baseline`（默认）**：基于统一上下文、Kev 决策器（可选）与本机生成模型的标准决策/回复管线，支持快捷回复召回与长短草稿并行。
- **`quick`**：在基线决策基础上增加基础行为模板层（`answer` / `agree` / `disagree` / `clarify` × `direct` / `mention` / `quote`，加 `llm` 与 `ignore`），未达置信阈值或服务异常时显式降级回 `baseline`。
- **`autonomous`**：面向多人群聊的自主拟人引擎，支持连发消息防抖聚拢、无 `@` 语境自判插话、内建轻量表情回应、话题饱和冷却、分群黑话词库注入与冷场主动发起话题。

---

## 数据库设计

所有运行数据均存放在本地 `data/`（已被 `.gitignore` 严格排除），默认拆分为两个启用了 `WAL` 与外键约束的 SQLite v1 数据库：

### 1. 聊天归档库（`ARCHIVE_DB`，默认 `data/chat-v1.sqlite3`）

| 表 / 视图 | 说明 |
| --- | --- |
| `accounts` | 已登录账号与协议端版本元数据 |
| `conversations` / `targets` | 发现的会话列表与显式授权采集的目标会话 |
| `messages` / `message_segments` | 消息正文、发送者、`real_seq`、撤回标记、完整 OneBot JSON 及有序消息段 |
| `messages_fts` | 正文 FTS5 全文索引及增删改触发器 |
| `events` | 原始上报事件留痕，支持撤回早于历史入库到达 |
| `sync_runs` / `sync_state` / `history_*` | 同步任务进度、分页游标与历史覆盖锚点 |
| `bot_group_policies` / `bot_policy_meta` / `bot_learning_groups` | 群级接收、回复、自主插话、主动发起及只读学习权限表 |
| `bot_group_foundation` / `bot_person_foundation` | 由 `foundation.py` 生成的群活跃度与跨群人物来源视图 |

### 2. 机器人状态与认知库（`BOT_DB`，默认 `data/bot-v1.sqlite3`）

| 表 / 视图 | 说明 |
| --- | --- |
| `bot_jobs` / `bot_decisions` | 持久化任务队列（支持中断恢复为 `uncertain`）与决策审计记录 |
| `bot_reply_registry` / `bot_global_reply_scenarios` | 全局快速候选注册库与适用场景说明（首次初始化自动预设 `hyw`、`nb`、`666`） |
| `bot_group_replies` | 按账号与群号隔离的群级快捷回复注册项 |
| `bot_lexicon` | 分群/全局内梗与黑话词库，支持别名、指代、命中统计与零延迟挖掘 |
| `bot_phrase_candidates` / `bot_group_phrase_cache` | 高频短句审核候选与分群短句用例缓存 |
| `bot_decision_cache` | 带模型检查点、提示词与上下文指纹的决策结果缓存 |
| `cognition_*` | 串行认知待读队列、断点续跑批次、话题卡片、带证据与版本的画像/记忆及可逆隐藏表 |

---

## 预设快速候选

为保证仓库不含任何真实群聊隐私数据，同时开箱即具备基础快速候选能力，首次初始化数据库（`init` 或首次创建 `BotState`）会自动幂等写入以下 3 条全局快速候选（定义位于 [`database/presets.py`](database/presets.py)）：

| 预设键 | 触发词 | 回复类型 | 载荷内容 | 适用场景边界 |
| --- | --- | --- | --- | --- |
| `hyw` | `hyw` | `direct` | `{"text": "hyw"}` | 面对令人一头雾水、上下文跳跃或无厘头玩梗的消息，适合简短吐槽；正常提问、认真求助与严肃话题不适用 |
| `nb` | `nb` | `direct` | `{"text": "nb"}` | 群友分享亮眼成果、硬核操作或值得佩服的进展，适合简短捧场赞叹；求助、抱怨或负面消息不适用 |
| `666` | `666` | `direct` | `{"text": "666"}` | 群友展示精彩操作、离谱巧合或趣味反转，适合轻松起哄点赞；认真提问或低落倾诉不适用 |

说明：
- 仅在全新数据库首次初始化时自动写入一次（通过 `cognition_meta` 记录幂等标记）；后续人工禁用、修改或扩展后不会被覆盖。
- 随时可通过 `python -m core bot-presets-seed` 手动补齐，或通过 `bot-global-reply-add` / `bot-reply-add` 追加自定义候选。

---

## 快速开始

### 1. 环境准备

需要 Python 3.11+，推荐使用 `uv` 管理依赖：

```bash
uv sync
cp .env.example .env
```

按本机实际环境编辑 `.env`：
- 配置 OneBot 11 协议端地址与令牌（`NAPCAT_URL`、`NAPCAT_TRANSPORT`、`NAPCAT_TOKEN` 或 `LLBOT_TOKEN`）以及事件上报令牌 `ARCHIVE_EVENT_TOKEN`。
- 如需启用本地模型推理，填入本机回环地址的 `BOT_MODEL_URL` 与 `BOT_MODEL_ID`（仅允许 `localhost` / `127.0.0.1` / `::1` 的 HTTP 服务）；如需 Kev 决策打分，另行配置 `BOT_DECISION_URL` 与 `BOT_DECISION_ID`。
- 首次试跑建议保持 `BOT_SEND_ENABLED=false`（只输出 `dry_run` 演练决策，不向群聊发送真实消息）。

### 2. 初始化数据库与验证预设候选

```bash
# 初始化归档库与机器人状态库，并自动写入 hyw / nb / 666 预设快速候选
uv run python -m core init

# 查看已启用的全局快速候选
uv run python -m core bot-global-reply-list
```

### 3. 连接协议端与配置群权限

```bash
# 检查协议端登录状态与本地模型可达性
uv run python -m core doctor
uv run python -m core bot-model-check

# 同步会话列表并回填目标群历史
uv run python -m core contacts
uv run python -m core sync --group 你的群号 --pages 20

# 配置群级权限策略（先开启接收，再按需开启真实回复 / 自主插话 / 主动话题）
uv run python -m core bot-group-policy --group 你的群号 --receive on --reply on --ambient on

# 管理分群黑话词库或群级快捷回复
uv run python -m core bot-lexicon-add --group 你的群号 --term 示例梗 --meaning 示例释义
uv run python -m core bot-reply-add --group 你的群号 --trigger /ping --kind direct --payload '{"text":"pong"}'
```

### 4. 启动事件接收与机器人核心

```bash
# 仅启动归档事件接收服务
uv run python -m core serve --host 127.0.0.1 --port 8766

# 启动事件接收 + 机器人核心队列与认知管线
uv run python -m core serve --host 127.0.0.1 --port 8766 --bot
```

服务默认仅监听 `127.0.0.1`：
- `POST /events`（LLBot 模式为 `/events/llbot`）：接收带 `X-Signature` 或 `Authorization: Bearer` 鉴权的 OneBot 事件。
- `GET /health`：回环只读健康检查（队列、认知与模型运行态）。
- `POST /diagnostics`：回环只读配置探测（需请求头 `X-NapChat-Diagnostic: 1`）。
- `GET/POST /management/{resource}`：回环本机管理接口（需请求头 `X-NapChat-Management: 1` 且无 `Origin`）。

### 5. 独立预览快速行为候选（无需数据库或 QQ 连接）

```bash
uv run python -m core.quick_candidates_cli --text "这个方案的依据是什么？"
uv run python -m core.quick_candidates_cli --text "这个方案的依据是什么？" --candidate clarify.direct
```

---

## 附加组件：`slop-core/`

[`slop-core/`](slop-core/README.md) 保留原仓库的 **GRUDGE LAB 社交语言分析与 AI 红队测试插件**，包含独立的 `pyproject.toml`、`uv.lock`、MCP 服务、本地工作台及测试套件。

该组件与主项目的机器人框架完全独立，不相互导入；如需单独使用，请进入该目录操作：

```bash
cd slop-core
uv sync --locked
uv run grudge-lab --help
```

详细用法见 [`slop-core/README.md`](slop-core/README.md)。

---

## 测试与检查

主项目测试全部基于临时 SQLite 与本地替身对象，不依赖真实数据，也不会向 QQ 或外部网络发送消息：

```bash
# 运行机器人核心与数据库单元测试
uv run python -m unittest discover -s tests -v

# 运行 Ruff 静态代码检查
uv run ruff check core database tests
```

---

## 安全与数据边界

- **不上传运行数据**：`.gitignore` 默认排除 `.env`、`data/`、`*.sqlite3*`、`*.db`、`.state/` 与导出目录；代码库不包含任何真实群号、账号、聊天原文或令牌。
- **本机模型限制**：`BOT_MODEL_URL` 与 `BOT_DECISION_URL` 仅接受本机 loopback HTTP 地址，避免聊天上下文意外发往公网。
- **默认演练与显式授权**：`BOT_SEND_ENABLED` 默认关闭；开启后仍须在 `bot_group_policies` 中显式授权目标群，并在发送前校验登录账号与在线状态。
- **WAL 备份注意**：备份运行中的 SQLite 数据库时请使用 SQLite Backup API，勿直接复制 WAL 模式下的单个主文件。

---

## 许可与声明

项目权利人有权许可的原创软件采用 [CC BY-NC 4.0](LICENSE)（知识共享署名—非商业性使用 4.0 国际），具体条件以原文为准；分享时须履行署名等义务并标明修改。超出许可允许范围的商业使用须另行取得书面授权，见 [商业授权](COMMERCIAL.md)。授权范围及历史权利边界见 [LICENSING.md](LICENSING.md)，版权声明见 [NOTICE](NOTICE)，第三方依赖与例外见 [第三方声明](THIRD_PARTY_NOTICES.md)。

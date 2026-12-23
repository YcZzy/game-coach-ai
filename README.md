# Game Coach AI · 《梦三国 2》实时战术教练与陪玩助手

面向 **《梦三国 2》（娱乐模式优先）** 的**外置纯视觉战术教练 + AI 陪玩助手**。

> **核心原则**：不读内存、不注入 DLL、不抓包、不代操、不在游戏画面上画敌方透视框。  
> **决策交给确定性规则引擎（稳、准、0 成本），表达交给大模型（懂梗、有人味）。**

## 当前已实现功能

- **核心调度层 (`core/`)**
  - 统一事件协议 (`events.py`)、轻量事件总线 (`event_bus.py`)
  - P0–P3 优先级冷却队列 (`priority_queue.py`，支持冷却去重、P0 打断与激战静默窗口)
  - 对局生命周期状态机 (`state_machine.py`：`idle_desktop -> pre_game -> in_game -> post_game`)
  - 轻量配置加载器 (`config.py` + `yaml_loader.py`，无 PyYAML 时也可零依赖运行)
  - 语音控制指令 (`voice_commands.py`：静音/播报密度/重播/切换伙伴/记录已购装备/偏好记忆)
  - 动态语音记时 (`dynamic_timers.py`：炎魔/熊王/神符/对面大招随时记时与独立去重提醒)
  - 性能与低内存调度 (`perf.py`：低进程优先级、自适应采样率、最小化休眠、内存回收)
- **《梦三国 2》适配器 (`adapters/m3guo/`)**
  - 分辨率自适应 ROI 配置 (`roi_profiles.json`) 与双速抓屏框架 (`capture.py`)
  - 小地图敌方头像追踪与防 Gank 消失计时器 (`minimap_tracker.py`, `minimap_enemy.py`)：红色圆环卷积匹配识别敌方英雄、白色视野框定位玩家，残差图拆分重叠红环，输出贴近告警 / 消失计时 / 阵亡估计
  - 英雄头像模板匹配 (`hero_matcher.py` + `hero_icons/`)：135 张官网英雄头像，按头像识别敌方英雄名（播报"对面赵统"而非"对面1号"），遮挡或低分时自动回退
  - 轻量 OCR 解析封装 (`ocr_reader.py`：时钟 `MM:SS`、KDA、金钱)
  - 外置可配置娱乐模式 BOSS 时间轴 (`boss_schedule.json`：默认第一波 BOSS `12:30`、炎魔 `17:30`)
  - 确定性战术规则引擎 (`rules.py`：防抓 / 残血 / BOSS / 炎魔 / 推塔 / 刷钱 / 对线抢 2 / 游走黄金期 / 击杀死亡)
- **大脑、人设与记忆层 (`brain/`)**
  - 内置 3 套人设 (`personas/`：`bro` 开黑老哥 `Dylan` / `coach` 冷静教练 `Ethan` / `companion` 元气陪玩 `Cherry`)
  - 纯标准库 HTTP 直连快 LLM 客户端 (`llm_client.py`，阿里云百炼 `qwen-flash`，支持事件润色与自由问答；无 API Key 自动模板 + 本地攻略库兜底)
  - SQLite 攻略知识库 (`rag_sqlite.py`，预置娱乐模式 9 类通用攻略 + 18 名高频热门英雄要点 `heroes_knowledge.json`，并自动同步官方 AI 资料库 145 名英雄资料与热度榜，支持自然语言打分检索 `search_query`)
  - SQLite 长期记忆 (`memory_store.py`) 与赛后复盘生成器 (`match_summary.py`)
- **语音链路层 (`voice/`)**
  - 纯标准库 HTTP 直连 `qwen3-tts-flash` (`tts_client.py`：P0 本地预录语音缓存优先、支持 `console` / `dashscope_http` / 音频打断终止)
  - 免提 VAD / ASR 接口骨架 (`vad_asr.py`)
- **Live2D 桌宠桥接层 (`ui_bridge/`)**
  - 面向 `Open-LLM-VTuber` 的 WebSocket 消息桥接 (`vtuber_client.py`)：非对局 `desktop_companion`、对局中自动切换 `in_game_minimal`（贴边缩放 + 鼠标穿透）
- **调试工具 (`tools/`)**
  - 可视化拖拽框选 ROI 标定工具 (`roi_calibrator.py`)
  - 离线录屏回放测试器 (`replay_tester.py`)
  - P0 紧急预警预录语音批量生成工具 (`build_emergency_cache.py`)
  - 官网全量英雄头像下载工具 (`fetch_hero_icons.py`，生成 `hero_icons/` 模板库与 `hero_icons.json`)
  - **官方 AI 智能资料库接入**（`https://game.m3guo.com/` 梦三百科·AI智能资料库公开数据）：
    - `tools/fetch_m3_ai_kb.py` 批量抓取 145 英雄定位/技能/加点、各分路官方推荐出装、每日热度榜、DT26 装备价格 → `adapters/m3guo/ai_kb/m3_ai_kb.json`（约 1.6MB，离线可用）
    - `adapters/m3guo/ai_kb.py` 数据查询层：按英雄定位/伤害类型选分路推荐套装、版本热度、我方缺位与敌方阵容打分选人（只从亮着头像的可选池里挑）
    - 出装建议 (`item_advisor.py`) 改为**官方推荐套装优先**：金币够直接出最贵完整装、临近更贵装差 ≤1200 攒钱、金币少出过渡小件；敌方法系/物理/肉盾多或顺逆风时把对应的克制装提前
    - 同步 145 英雄资料（定位/加点/技能/推荐出装）+ 热度榜进 `data/kb.db`，供 F8 语音问答检索

## 快速开始（零第三方依赖即可体验）

### 0. 启用云端能力

```bash
cp config.example.yaml config.yaml
export DASHSCOPE_API_KEY="sk-xxx"   # 或直接填入 config.yaml 的 llm.api_key
```

`config.yaml` 已默认开启 `qwen-flash` LLM、`qwen3-tts-flash` 语音合成与 `qwen3-asr-flash` 语音识别；未设置 Key 时会自动降级为本地模板 / 纯文字输出。长期记忆与攻略库默认持久化到 `data/memory.db`、`data/kb.db`（`demo` 模式使用内存库，不污染真实战绩）。

### 1. 运行全链路模拟 Demo

```bash
python3 main.py --mode demo --persona bro
python3 main.py --mode demo --persona coach
python3 main.py --mode demo --persona companion
```

演示完整流程：`桌面待机 -> 选人 -> 对局低调模式 -> 开局对线抢 2 -> P0 防抓打断 -> 冷却去重 -> 游走期 -> 刷钱阈值 -> 12:30 第一波 BOSS -> 击杀/推塔 -> 17:30 炎魔 -> 连死安慰 -> 赛后复盘 -> 写入长期记忆`。

### 2. 交互式问答演练（模拟免提喊话与人设切换）

```bash
python3 main.py --mode chat --persona bro
```

可直接输入：`炎魔怎么抢`、`出跳石还是红甲`、`切换教练`、`切换陪玩`。

### 3. 运行单元测试与离线评测闸门

```bash
python3 -m unittest discover -s tests -v
python3 evals/run_all.py      # 英雄归一化 / DT26 价格一致性 / RAG Top-2 / 出装黄金用例
```

CI（`.github/workflows/ci.yml`）会在 Ubuntu（纯标准库 / headless vision）与 Windows（Python 3.13）上自动执行以上命令。

### 4. 安装可选视觉依赖（仅实机抓屏 / 录屏回放需要）

核心调度 + 云端 `qwen-flash` LLM + 云端 `qwen3-tts-flash` TTS 全部使用 **Python 标准库**，无需安装任何第三方 SDK。

```bash
pip3 install -e ".[vision]"
```

### 5. 批量生成 P0 预录语音缓存

```bash
python3 tools/build_emergency_cache.py
```

### 6. 实机标定与离线录屏测试（后续接入截图/录屏时使用）

```bash
# 推荐：首帧 VLM 自动识别 UI 模式（革新/怀旧）+ 区域比例并缓存
python3 tools/auto_calibrate.py --image path/to/m3guo_frame.png --resolution 1920x1080

# 手动备选：可视化拖拽框选
python3 tools/roi_calibrator.py --image path/to/m3guo_frame.png --profile 1920x1080
python3 tools/replay_tester.py --video path/to/m3guo_match.mp4 --persona coach
```

## 目录结构

```text
game-coach-ai/
├── core/                      # 统一事件协议、总线、优先级队列、状态机、配置加载
├── adapters/
│   ├── base.py                # GameAdapter 抽象基类
│   └── m3guo/                 # 《梦三国 2》娱乐模式适配器、ROI、BOSS 时间轴、规则引擎
├── brain/
│   ├── personas/              # bro / coach / companion 三套人设
│   ├── persona_manager.py     # 人设切换与本地模板/情感映射
│   ├── llm_client.py          # 云端快 LLM (OpenAI 兼容，含自由问答兜底)
│   ├── rag_sqlite.py          # SQLite 攻略知识库与自然语言打分检索
│   ├── memory_store.py        # SQLite 长期记忆与玩家画像
│   └── match_summary.py       # 赛后复盘生成器
├── voice/                     # TTS（P0 缓存优先 + 打断）与 VAD/ASR 骨架
├── ui_bridge/                 # Open-LLM-VTuber / Live2D 桌宠桥接
├── tools/                     # ROI 标定器、离线回放测试器、P0 语音缓存生成工具
├── evals/                     # 离线评测闸门（归一化 / 价格 / RAG / 出装黄金用例）
├── .github/workflows/ci.yml   # CI：Ubuntu 纯标准库 + headless vision + Windows 3.13
├── tests/                     # 单元测试（纯标准库 unittest）
├── config.example.yaml        # 运行配置模板
├── AGENTS.md                  # AI 协作与工程规范
└── main.py                    # 主程序入口（demo / chat / live）
```

## 路线图

- **已完成**：零素材依赖的核心调度、娱乐模式固定规则与 BOSS 时间轴配置、SQLite 攻略库与长期记忆、3 套人设、自由问答、赛后复盘、P0 语音缓存工具、Live2D 桌宠桥接协议、小地图敌方红圈检测（含重叠双环拆分）与英雄名识别。
- **已实机标定**：`roi_profiles.json` 内置 `firstperson_2560x1440` 第一视角配置（时钟 / KDA / 金币 / 血条 / 英雄名 / 团队击杀 / 小地图）；
- **已知限制**：官网 144 位英雄头像已全部入库（`adapters/m3guo/hero_icons/`，运行 `python tools/fetch_hero_icons.py` 可刷新）；重叠站位时被压在下面的英雄头像被遮挡，仍以"对面N号"播报；敌方阵亡按"团队击杀 + 最近消失轨迹"近似估计，复活时间取 25 秒可配置。
- **待联调**：接入真实 `Open-LLM-VTuber` WebSocket 服务（未启动时桥接自动跳过并按 10 秒节流重连）。

# Game Coach AI · 《梦三国 2》实时战术教练与陪玩助手

面向 **《梦三国 2》（娱乐模式优先）** 的**外置纯视觉战术教练 + AI 陪玩助手**。

> **核心原则**：不读内存、不注入 DLL、不抓包、不代操、不在游戏画面上画敌方透视框。  
> **决策交给确定性规则引擎（稳、准、0 成本），表达交给大模型（懂梗、有人味）。**

## 当前已实现功能

- **核心调度层 (`core/`)**
  - 统一事件协议 (`events.py`)、轻量事件总线 (`event_bus.py`)
  - P0–P3 优先级冷却队列 (`priority_queue.py`，支持冷却去重与 P0 打断)
  - 对局生命周期状态机 (`state_machine.py`：`idle_desktop -> pre_game -> in_game -> post_game`)
  - 轻量配置加载器 (`config.py` + `yaml_loader.py`，无 PyYAML 时也可零依赖运行)
- **《梦三国 2》适配器 (`adapters/m3guo/`)**
  - 分辨率自适应 ROI 配置 (`roi_profiles.json`) 与双速抓屏框架 (`capture.py`)
  - 小地图敌方头像追踪与防 Gank 消失计时器 (`minimap_tracker.py`)
  - 轻量 OCR 解析封装 (`ocr_reader.py`：时钟 `MM:SS`、KDA、金钱)
  - 外置可配置娱乐模式 BOSS 时间轴 (`boss_schedule.json`：默认第一波 BOSS `12:30`、炎魔 `17:30`)
  - 确定性战术规则引擎 (`rules.py`：防抓 / 残血 / BOSS / 炎魔 / 推塔 / 刷钱 / 对线抢 2 / 游走黄金期 / 击杀死亡)
- **大脑、人设与记忆层 (`brain/`)**
  - 内置 3 套人设 (`personas/`：`bro` 开黑老哥 `Dylan` / `coach` 冷静教练 `Ethan` / `companion` 元气陪玩 `Cherry`)
  - 纯标准库 HTTP 直连快 LLM 客户端 (`llm_client.py`，阿里云百炼 `qwen-flash`，支持事件润色与自由问答；无 API Key 自动模板 + 本地攻略库兜底)
  - SQLite 攻略知识库 (`rag_sqlite.py`，预置娱乐模式 9 类通用攻略 + 18 名高频热门英雄要点 `heroes_knowledge.json`，支持自然语言打分检索 `search_query`)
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

## 快速开始（零第三方依赖即可体验）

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

### 3. 运行单元测试

```bash
python3 -m unittest discover -s tests -v
```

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
├── tests/                     # 单元测试（纯标准库 unittest）
├── config.example.yaml        # 运行配置模板
├── AGENTS.md                  # AI 协作与工程规范
└── main.py                    # 主程序入口（demo / chat / live）
```

## 路线图

- **已完成**：零素材依赖的核心调度、娱乐模式固定规则与 BOSS 时间轴配置、SQLite 攻略库与长期记忆、3 套人设、自由问答、赛后复盘、P0 语音缓存工具、Live2D 桌宠桥接协议。
- **待截图/录屏素材**：ROI 实机标定、OCR 准确率调优、小地图敌方头像模板匹配（必要时微调轻量 YOLO）。
- **待联调**：接入真实 `Open-LLM-VTuber` WebSocket 服务、`Silero VAD + SenseVoice` 免提打断、云端拟人 TTS 与快 LLM API。

# AGENTS.md

本文件面向参与本仓库开发的 AI Agent 与协作者，约定项目边界、架构原则、开发流程与验证命令。

## 项目定位与硬性约束

- **唯一目标游戏**：当前仅支持 **《梦三国 2》（娱乐模式优先）**。不要重新引入 LOL 或其他游戏的适配器代码。
- **合规红线**：全程仅做外置屏幕捕获、麦克风交互与语音播报。**严禁**内存读取、DLL 注入、封包抓包、代操自动化，以及在游戏画面上绘制敌方透视框。
- **核心设计原则**：
  - 战术判断（何时报警、报什么）交给 **本地确定性规则引擎 + 配置化时间轴**（低延迟、零成本、不瞎说）。
  - 表达润色与情绪价值交给 **人设模板 / 云端快 LLM**（懂黑话、有人味）。
  - P0 紧急预警（防 Gank、极残血）优先走本地预录语音缓存秒播，并支持打断低优先级播报。
- **版本敏感参数外置**：BOSS / 炎魔刷新时间等可能随版本微调的数值一律放在 `adapters/m3guo/boss_schedule.json` 等配置文件中，不要写死在逻辑代码里。

## 零重依赖底线

- 核心链路以及云端 LLM / TTS 调用（`core/`、`adapters/m3guo/minimap_tracker.py`、`adapters/m3guo/rules.py`、`brain/`、`voice/tts_client.py`、`ui_bridge/`、`tests/`）全部使用 **Python 3.10+ 标准库**（HTTPS 请求直接走 `urllib`），不要重新引入 `openai`、`dashscope`、`edge-tts` 等重型 SDK。
- 可选视觉依赖（`opencv-python`、`mss`、`rapidocr-onnxruntime`）必须在函数内部懒加载并做好优雅降级。

## 关键模块职责

- `core/`：统一事件协议 (`events.py`)、事件总线 (`event_bus.py`)、P0–P3 优先级冷却队列 (`priority_queue.py`)、生命周期状态机 (`state_machine.py`)、配置与最小 YAML 解析 (`config.py`, `yaml_loader.py`)、语音控制指令 (`voice_commands.py`)、动态语音记时 (`dynamic_timers.py`)、轻量性能与内存调度 (`perf.py`)。
- `adapters/m3guo/`：分辨率自适应 ROI 比例 (`roi_profiles.json`)、小地图消失计时追踪 (`minimap_tracker.py`)、BOSS 时间轴 (`boss_schedule.json`)、规则引擎 (`rules.py`)、抓屏与 OCR 封装 (`capture.py`, `ocr_reader.py`)、选人识别与推荐 (`hero_select.py`)、出装建议 (`item_advisor.py`)、官方 AI 资料库查询层 (`ai_kb.py` + `ai_kb/m3_ai_kb.json`)。
- 官方资料库数据（梦三百科·AI智能资料库，`https://game.m3guo.com/` 公开静态接口，合规：不读内存/不抓包）：`tools/fetch_m3_ai_kb.py` 批量刷新 `ai_kb/m3_ai_kb.json`；版本更新后重跑即可同步 145 英雄出装/热度/装备价格，`rag_sqlite.py` 启动时同步进 `data/kb.db`。
- `brain/`：3 套人设 (`personas/{bro,coach,companion}.yaml`)、人设管理 (`persona_manager.py`)、快 LLM 客户端与自由问答 (`llm_client.py`)、SQLite 攻略库 (`rag_sqlite.py`)、SQLite 长期记忆 (`memory_store.py`)、赛后复盘 (`match_summary.py`)。
- `voice/`：TTS 与 P0 缓存优先 (`tts_client.py`)、VAD/ASR 打断接口骨架 (`vad_asr.py`)、Windows 麦克风采音与 PTT/VAD 门控 (`win_mic.py`, `speech_gate.py`, `echo_guard.py`, `asr_client.py`)。
- `ui_bridge/`：`Open-LLM-VTuber` / Live2D 桌宠桥接协议 (`vtuber_client.py`)、内置轻量桌面宠物 (`local_pet.py`)。
- `tools/`：ROI 标定器 (`roi_calibrator.py`)、离线视频回放测试器 (`replay_tester.py`)、P0 语音缓存生成 (`build_emergency_cache.py`)、官网英雄头像抓取 (`fetch_hero_icons.py`)、官方 AI 资料库抓取 (`fetch_m3_ai_kb.py`)。
- Windows 管理员启动脚本：`run_live_admin.py` / `run_live_admin.cmd` / `restart_live_admin.cmd`（解决游戏以管理员权限运行时 UIPI 拦截 F8 按住说话按键的问题；可用环境变量 `GAME_COACH_PYTHON` 指定 Python 解释器）。

## 修改前后的必跑验证

```bash
python3 -m unittest discover -s tests -v
python3 main.py --mode demo --persona bro   # 默认离线零费用；加 --live-api 才调真实云端接口
printf "炎魔怎么抢\n切换陪玩\n出跳石还是红甲\nquit\n" | python3 main.py --mode chat --persona bro
```

新增或修改规则、人设模板、RAG 词条、记忆或桥接协议时，必须同步补充 `tests/test_core_pipeline.py` 中的单元测试。

## 当前开发优先级

1. 优先完善**不依赖截图/录屏**的固定规则、配置、交互、RAG、语音与桥接能力。
2. 涉及实机 ROI 标定、OCR 精度、小地图头像识别的工作，等用户提供《梦三国 2》娱乐模式截图/录屏后再集中调优。

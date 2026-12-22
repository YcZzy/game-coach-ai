# Game Coach AI · 《梦三国 2》实时战术教练与陪玩助手

面向 **《梦三国 2》（娱乐模式优先）** 的**外置纯视觉战术教练 + AI 陪玩助手**。

> **核心原则**：不读内存、不注入 DLL、不抓包、不代操、不在游戏画面上画敌方透视框。  
> **决策交给确定性规则引擎（稳、准、0 成本），表达交给大模型（懂梗、有人味）。**

## 当前进度（Phase 1 · 最小闭环骨架）

- **核心调度层 (`core/`)**：统一事件协议、事件总线、P0–P3 优先级冷却队列（支持 P0 打断）、对局生命周期状态机
- **梦三国 2 适配器 (`adapters/m3guo/`)**：分辨率自适应 ROI 配置、小地图敌方头像消失计时（防 Gank）、双速抓屏框架、OCR 封装、娱乐模式可配置 BOSS 时间轴（`boss_schedule.json`）、战术规则引擎（防抓 / BOSS / 炎魔 / 推塔 / 刷钱 / 对线 / 游走 / 击杀死亡）
- **大脑与人设层 (`brain/`)**：内置 3 套人设（`bro` 开黑老哥 / `coach` 专业教练 / `companion` 二次元陪玩）、OpenAI 兼容快 LLM 客户端（含自由问答 + 无 Key 本地攻略库兜底）、SQLite 攻略知识库
- **语音链路层 (`voice/`)**：P0 本地预录语音缓存优先、`edge-tts` 与控制台模拟输出、VAD/ASR 打断接口骨架
- **内测调试工具 (`tools/`)**：可视化拖拽框选 ROI 标定工具、离线录屏回放测试器、P0 预录语音批量生成工具

## 快速开始

### 1. 运行纯模拟演示（零重依赖，直接跑通全链路）

```bash
python3 main.py --mode demo --persona bro
```

也可以切换其他两套人设体验同一波战术事件的不同语气：

```bash
python3 main.py --mode demo --persona coach
python3 main.py --mode demo --persona companion
```

### 1.1 交互式问答演练（直接打字模拟对局喊话 + 人设切换）

```bash
python3 main.py --mode chat --persona bro
```

输入例如：`炎魔怎么抢`、`出跳石还是红甲`、`切换教练`、`切换陪玩`。

### 2. 安装可选依赖（视觉 / 语音 / 云端 LLM）

```bash
pip install -e ".[vision,voice,llm]"
```

### 3. 标定梦三国 ROI（推荐先录一段游戏截图/视频）

```bash
python3 tools/roi_calibrator.py --image path/to/m3guo_frame.png --profile 1920x1080
```

按提示框选小地图、时钟、KDA、经济、血条等区域，工具会自动以**窗口百分比**写入 `adapters/m3guo/roi_profiles.json`，适配不同分辨率。

### 4. 用录屏离线回放测试规则与预警

```bash
python3 tools/replay_tester.py --video path/to/m3guo_match.mp4 --persona coach
```

### 5. 运行单元测试

```bash
pytest -q
# 或无 pytest 环境：
python3 -m unittest discover -s tests -v
```

## 目录结构

```text
game-coach-ai/
├── core/                      # 统一事件协议、总线、优先级队列、状态机
├── adapters/
│   ├── base.py                # GameAdapter 抽象基类
│   └── m3guo/                 # 《梦三国 2》纯视觉适配器与战术规则引擎
├── brain/
│   ├── personas/              # bro / coach / companion 三套人设
│   ├── persona_manager.py     # 人设管理与模板兜底
│   ├── llm_client.py          # 云端快 LLM (OpenAI 兼容)
│   └── rag_sqlite.py          # 本地 SQLite 攻略知识库
├── voice/                     # TTS（含 P0 缓存优先）与 VAD/ASR 骨架
├── tools/                     # ROI 标定器与离线视频回放测试器
├── tests/                     # 单元测试
├── config.example.yaml        # 配置模板
└── main.py                    # 主程序入口
```

## 后续路线

- **Phase 1（当前）**：跑通 `roi_calibrator` + `replay_tester` + 小地图防抓预警 + BOSS 计时 + 语音播报
- **Phase 2**：补全梦三国英雄头像模板库、SQLite 攻略库、接入云端拟人 TTS 与 `SenseVoice + Silero VAD` 免提打断
- **Phase 3**：通过 WebSocket 桥接 `Open-LLM-VTuber`，实现 Live2D 桌宠与对局贴边穿透模式

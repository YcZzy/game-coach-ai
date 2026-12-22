# Windows 实机联调指南

本项目唯一目标运行平台为 **Windows**（《梦三国 2》PC 端游）。

## 1. 拉取代码并准备配置

```powershell
git clone https://github.com/YcZzy/game-coach-ai.git
cd game-coach-ai
copy config.example.yaml config.yaml
```

编辑 `config.yaml`：
- 填入你的阿里云百炼新 API Key 到 `llm.api_key`（`tts` 与 `asr` 留空会自动共用该 Key）
- 设置 `llm.enabled: true`、`tts.backend: "dashscope_http"`、`tts.play_audio: true`
- 如需免提麦克风语音对话，设置 `asr.enabled: true`
- 如需联动 `Open-LLM-VTuber`，设置 `ui_bridge.enabled: true` 并核对 `ui_bridge.ws_url`

## 2. 安装 Windows 可选依赖

- **仅文字 + 云端 LLM + 云端 TTS（`winsound` 播 `.wav`）**：**无需安装任何第三方包**，直接运行即可。
- **开启麦克风免提对话 & WebSocket 桌宠桥接**：
  ```powershell
  pip install -e ".[windows]"
  ```
- **后续做截图/录屏视觉识别**：
  ```powershell
  pip install -e ".[vision]"
  ```

## 3. 生成 P0 紧急预警本地语音缓存

```powershell
python tools\build_emergency_cache.py
```

## 4. 验证模式

```powershell
# 全链路模拟 Demo
python main.py --mode demo --persona bro

# 命令行交互问答 + 语音播报 + 桌宠同步
python main.py --mode chat --persona bro

# Windows 麦克风免提语音对话与打断
python main.py --mode mic --persona bro
```

## 5. 联调 `Open-LLM-VTuber`

1. 在 Windows 本机启动 `Open-LLM-VTuber` 服务并确认 WebSocket 地址（默认 `ws://127.0.0.1:12393/client-ws`）；
2. 将 `config.yaml` 中 `ui_bridge.enabled` 设为 `true`；
3. 运行 `python main.py --mode chat` 或 `--mode mic`，切人设/播报/打断消息会自动推送到桌宠外壳。

"""纯标准库本地设置向导（绑定 127.0.0.1，零外部依赖）。

提供给普通玩家的图形化配置入口：
- 选择人设、ROI 配置、P0 预警模式、麦克风触发方式与按住说话按键；
- API Key 仅支持写入/留空保留，绝不在页面或 JSON 响应中回显明文；
- 一键查看就绪体检报告（--doctor）与最近战报/趋势看板链接。
"""

from __future__ import annotations

import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any

from adapters.m3guo.capture import list_roi_profiles
from core.config import load_config, save_config_updates
from core.setup_check import run_readiness_check


def render_settings_page(cfg_path: str | Path = "config.yaml") -> str:
    cfg = load_config(cfg_path if Path(cfg_path).exists() else None)
    profiles = list_roi_profiles() or ["default"]
    cur_profile = str(cfg.vision.get("roi_profile", "default"))
    if cur_profile not in profiles:
        profiles.append(cur_profile)
    profile_opts = "".join(
        f'<option value="{html.escape(p)}" {"selected" if p == cur_profile else ""}>{html.escape(p)}</option>'
        for p in profiles
    )
    persona_opts = "".join(
        f'<option value="{pid}" {"selected" if cfg.persona == pid else ""}>{label}</option>'
        for pid, label in (("bro", "开黑老哥 (bro)"), ("coach", "冷静教练 (coach)"), ("companion", "元气陪玩 (companion)"))
    )
    p0_mode = str(cfg.tts.get("p0_mode", "cache_first"))
    trigger_mode = str(cfg.asr.get("trigger_mode", "ptt"))
    ptt_key = html.escape(str(cfg.asr.get("ptt_key", "F8")))
    auto_cal = bool(cfg.vision.get("auto_calibrate", False))
    local_pet = bool(cfg.ui_bridge.get("local_pet", True))
    has_key = bool(os.environ.get("DASHSCOPE_API_KEY", "").strip() or str(cfg.llm.get("api_key") or "").strip())
    key_hint = "已配置（留空保持不变）" if has_key else "未配置（填入可启用 LLM/TTS/ASR）"

    checks = run_readiness_check(cfg=cfg)
    check_rows = "".join(
        f'<div class="chk chk-{html.escape(c.status)}"><b>{html.escape(c.name)}</b>：{html.escape(c.detail)}'
        + (f'<div class="fix">建议：{html.escape(c.fix)}</div>' if c.fix and c.status != "ok" else "")
        + "</div>"
        for c in checks
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Game Coach AI 设置向导</title>
<style>
  body {{ margin:0; padding:28px 16px; background:#0b1120; color:#e2e8f0; font-family:"Microsoft YaHei UI",system-ui,sans-serif; }}
  .wrap {{ max-width:720px; margin:0 auto; }}
  h1 {{ font-size:22px; margin:0 0 6px; }}
  .sub {{ font-size:12px; color:#94a3b8; margin-bottom:20px; }}
  .card {{ background:#111827; border:1px solid rgba(148,163,184,.2); border-radius:16px; padding:20px; margin-bottom:16px; }}
  label {{ display:block; font-size:13px; color:#cbd5e1; margin:12px 0 6px; }}
  select, input[type=text], input[type=password] {{
    width:100%; box-sizing:border-box; padding:9px 11px; border-radius:10px;
    border:1px solid #334155; background:#0f172a; color:#f8fafc; font-size:14px;
  }}
  .row {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  .inline {{ display:flex; align-items:center; gap:8px; margin-top:12px; font-size:13px; }}
  button {{ margin-top:16px; padding:10px 18px; border-radius:10px; border:0; background:#2563eb; color:#fff; font-weight:700; cursor:pointer; }}
  .links a {{ color:#38bdf8; margin-right:16px; font-size:13px; text-decoration:none; }}
  .chk {{ padding:8px 10px; border-radius:10px; margin-bottom:8px; font-size:12px; background:#0f172a; }}
  .chk-ok {{ border-left:3px solid #22c55e; }} .chk-warn {{ border-left:3px solid #f59e0b; }} .chk-missing {{ border-left:3px solid #ef4444; }}
  .fix {{ color:#94a3b8; margin-top:3px; }}
  #msg {{ margin-left:12px; font-size:13px; color:#4ade80; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Game Coach AI · 本地设置向导</h1>
  <div class="sub">仅监听 127.0.0.1（本机访问），API Key 脱敏只写不读。</div>
  <div class="card">
    <form id="cfgForm">
      <div class="row">
        <div><label>默认陪玩人设</label><select name="persona">{persona_opts}</select></div>
        <div><label>画面标定配置 (ROI)</label><select name="roi_profile">{profile_opts}</select></div>
      </div>
      <div class="row">
        <div><label>P0 紧急预警模式</label>
          <select name="p0_mode">
            <option value="hybrid" {"selected" if p0_mode == "hybrid" else ""}>hybrid（提示音秒响 + 报具体英雄名）</option>
            <option value="cache_first" {"selected" if p0_mode == "cache_first" else ""}>cache_first（纯预录通用短句）</option>
          </select>
        </div>
        <div><label>麦克风触发方式</label>
          <select name="trigger_mode">
            <option value="ptt" {"selected" if trigger_mode == "ptt" else ""}>ptt（按住说话，防误触推荐）</option>
            <option value="vad" {"selected" if trigger_mode == "vad" else ""}>vad（免提人声门控）</option>
          </select>
        </div>
      </div>
      <div class="row">
        <div><label>按住说话按键 (PTT)</label><input type="text" name="ptt_key" value="{ptt_key}" /></div>
        <div><label>百炼 API Key</label><input type="password" name="api_key" placeholder="{html.escape(key_hint)}" autocomplete="off" /></div>
      </div>
      <label class="inline"><input type="checkbox" name="auto_calibrate" {"checked" if auto_cal else ""} /> 启用首帧分辨率不匹配自动标定（需配置 API Key）</label>
      <label class="inline"><input type="checkbox" name="local_pet" {"checked" if local_pet else ""} /> 启动内置桌面宠物窗口</label>
      <button type="submit">保存并自动补齐配置</button><span id="msg"></span>
    </form>
  </div>
  <div class="card links">
    <a href="/dashboard" target="_blank">打开多局趋势看板</a>
    <a href="/recap" target="_blank">打开上局战报卡片</a>
  </div>
  <div class="card"><h3 style="margin:0 0 10px;font-size:15px;">环境就绪体检</h3>{check_rows}</div>
</div>
<script>
document.getElementById('cfgForm').addEventListener('submit', async (e) => {{
  e.preventDefault();
  const fd = new FormData(e.target);
  const body = {{
    persona: fd.get('persona'),
    roi_profile: fd.get('roi_profile'),
    p0_mode: fd.get('p0_mode'),
    trigger_mode: fd.get('trigger_mode'),
    ptt_key: fd.get('ptt_key'),
    api_key: fd.get('api_key') || '',
    auto_calibrate: e.target.auto_calibrate.checked,
    local_pet: e.target.local_pet.checked,
  }};
  const res = await fetch('/api/save', {{ method: 'POST', headers: {{'Content-Type':'application/json'}}, body: JSON.stringify(body) }});
  const data = await res.json();
  document.getElementById('msg').textContent = data.ok ? '已保存！重启助手后生效。' : ('保存失败：' + (data.error || '未知错误'));
}});
</script>
</body>
</html>
"""


def build_updates_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    persona = str(payload.get("persona") or "bro")
    if persona not in {"bro", "coach", "companion"}:
        persona = "bro"
    p0_mode = "hybrid" if str(payload.get("p0_mode")) == "hybrid" else "cache_first"
    trigger_mode = "vad" if str(payload.get("trigger_mode")) == "vad" else "ptt"
    updates: dict[str, Any] = {
        "persona": persona,
        "vision": {
            "roi_profile": str(payload.get("roi_profile") or "default").strip() or "default",
            "auto_calibrate": bool(payload.get("auto_calibrate", False)),
        },
        "tts": {"p0_mode": p0_mode},
        "asr": {
            "trigger_mode": trigger_mode,
            "ptt_key": str(payload.get("ptt_key") or "F8").strip().upper() or "F8",
        },
        "ui_bridge": {"local_pet": bool(payload.get("local_pet", True))},
    }
    api_key = str(payload.get("api_key") or "").strip()
    if api_key:
        updates["llm"] = {"api_key": api_key, "enabled": True}
    return updates


def run_settings_server(
    host: str = "127.0.0.1",
    port: int = 18765,
    cfg_path: str | Path = "config.yaml",
    open_browser: bool = True,
) -> None:
    target_cfg = Path(cfg_path)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: Any) -> None:
            return

        def _send(self, code: int, body: str, content_type: str = "text/html; charset=utf-8") -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                self._send(200, render_settings_page(target_cfg))
            elif self.path == "/dashboard":
                p = Path("data/recaps/dashboard.html")
                self._send(200, p.read_text(encoding="utf-8") if p.exists() else "<p>暂无多局趋势看板，打完一局后自动生成。</p>")
            elif self.path == "/recap":
                p = Path("data/recaps/latest_recap.html")
                self._send(200, p.read_text(encoding="utf-8") if p.exists() else "<p>暂无上局战报卡片，打完一局后自动生成。</p>")
            else:
                self._send(404, "Not Found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/save":
                self._send(404, json.dumps({"ok": False, "error": "not_found"}), "application/json")
                return
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                updates = build_updates_from_payload(payload)
                save_config_updates(target_cfg, updates)
                self._send(200, json.dumps({"ok": True}), "application/json")
            except Exception as exc:
                self._send(400, json.dumps({"ok": False, "error": str(exc)}), "application/json")

    server = ThreadingHTTPServer((host, port), _Handler)
    url = f"http://{host}:{server.server_port}/"
    print(f"[SETUP] 本地设置向导已启动：{url} （按 Ctrl+C 关闭）")
    if open_browser:
        try:
            import webbrowser

            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SETUP] 已关闭设置向导。")
    finally:
        server.server_close()

"""轻量 YAML 加载器：优先使用 PyYAML，未安装时使用内置最小子集解析器。

这样可以让项目核心逻辑与 `--mode demo` 在零第三方依赖环境下直接运行。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val == "":
        return ""
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    if (val.startswith("[") and val.endswith("]")):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def _strip_comment(line: str) -> str:
    in_quote: str | None = None
    for i, ch in enumerate(line):
        if ch in ('"', "'"):
            if in_quote == ch:
                in_quote = None
            elif in_quote is None:
                in_quote = ch
        elif ch == "#" and in_quote is None:
            return line[:i].rstrip()
    return line.rstrip()


def _fallback_parse(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        raw_line = lines[i]
        cleaned = _strip_comment(raw_line)
        if not cleaned.strip():
            i += 1
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        content = cleaned.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]

        if content.startswith("- "):
            # 正常列表项已在上一级 rest == "" 的预看分支中被消费，跳过孤立项
            i += 1
            continue

        if ":" not in content:
            i += 1
            continue
        key, rest = content.split(":", 1)
        key = key.strip()
        rest = rest.strip()

        if rest == "|":
            block_lines: list[str] = []
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if not nxt.strip():
                    block_lines.append("")
                    i += 1
                    continue
                nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                if nxt_indent <= indent:
                    break
                block_lines.append(nxt.strip())
                i += 1
            current[key] = "\n".join(block_lines).strip()
            continue
        if rest == "":
            # 预看下一条非空行判断是列表还是嵌套映射
            j = i + 1
            is_list = False
            while j < len(lines):
                nxt_clean = _strip_comment(lines[j])
                if not nxt_clean.strip():
                    j += 1
                    continue
                nxt_indent = len(lines[j]) - len(lines[j].lstrip(" "))
                if nxt_indent > indent and nxt_clean.strip().startswith("- "):
                    is_list = True
                break
            if is_list:
                items: list[Any] = []
                current[key] = items
                list_indent = indent
                i += 1
                while i < len(lines):
                    nxt_raw = lines[i]
                    nxt_clean = _strip_comment(nxt_raw)
                    if not nxt_clean.strip():
                        i += 1
                        continue
                    nxt_indent = len(nxt_raw) - len(nxt_raw.lstrip(" "))
                    nxt_content = nxt_clean.strip()
                    if nxt_indent <= list_indent or not nxt_content.startswith("- "):
                        break
                    items.append(_parse_scalar(nxt_content[2:]))
                    i += 1
                continue
            child: dict[str, Any] = {}
            current[key] = child
            stack.append((indent, child))
        else:
            current[key] = _parse_scalar(rest)
        i += 1
    return root


def load_yaml_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        loaded = yaml.safe_load(text) or {}
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        return _fallback_parse(text)

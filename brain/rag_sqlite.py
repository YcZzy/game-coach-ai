"""本地轻量 SQLite 攻略知识库（RAG 雏形）。

前期直接用 SQLite 关键词检索，零向量模型内存开销；
后续数据量变大时可无缝替换为 BGE-small-zh + ChromaDB。
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

HEROES_KNOWLEDGE_PATH = Path(__file__).resolve().parent.parent / "adapters" / "m3guo" / "heroes_knowledge.json"


DEFAULT_TIPS = [
    ("m3guo", "BOSS与炎魔", "BOSS 炎魔 精魄 号角 防抢", "娱乐模式 BOSS 刷新前 30 秒优先清兵线占视野；炎魔掉落精魄/号角敌我皆可争夺，切忌无视野盲目偷打。"),
    ("m3guo", "对线", "抢2 补刀 消耗 仇恨", "开局第一波兵加第二波首兵可升 2 级，抢 2 打技能差；对拼时注意拉掉小兵仇恨避免白掉血。"),
    ("m3guo", "防抓", "消失 压线 视野 河道", "对面中单或游走位消失超过 6-8 秒，压线过深必须先回撤到安全距离，卡好河道与树林视野阴影。"),
    ("m3guo", "推塔", "减员 推塔 推进 上高", "敌方减员 2 人以上且我方血量健康时，优先拿外塔扩大地图控制，少无意义追残血。"),
    ("m3guo", "发育", "刷钱 掠夺 TP 远线 核心装", "娱乐局奉行掠夺式刷钱：清本路线→顺手收己野→有机会掠夺敌野并用 TP 收无人远线；够核心装尽快安全回家更新。"),
    ("m3guo", "出装", "跳石 御魔 BKB 红甲 专属", "娱乐局技能 CD 短控制多，跳石决定先手与逃生上限；面对多控阵容输出位务必补御魔/红甲再打团。"),
    ("m3guo", "节奏", "游走 支援 抱团 葫芦娃", "4-11 级是游走黄金期，推完线多看小地图打以多打少；常备 TP 及时支援，切忌逆风单带一个一个送。"),
]


class StrategyKnowledgeBase:
    """基于 SQLite 的轻量攻略检索库。"""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path)
        self._init_schema()
        self._seed_defaults()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS strategy_tips (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game TEXT NOT NULL,
                category TEXT NOT NULL,
                keywords TEXT NOT NULL,
                content TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def _seed_defaults(self) -> None:
        cur = self._conn.execute("SELECT COUNT(*) FROM strategy_tips")
        if cur.fetchone()[0] == 0:
            rows = list(DEFAULT_TIPS)
            if HEROES_KNOWLEDGE_PATH.exists():
                with HEROES_KNOWLEDGE_PATH.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                for hero in data.get("heroes") or []:
                    name = str(hero.get("name", "")).strip()
                    tip = str(hero.get("tip", "")).strip()
                    kw = str(hero.get("keywords", name)).strip()
                    if name and tip:
                        rows.append(("m3guo", f"英雄:{name}", kw, tip))
            self._conn.executemany(
                "INSERT INTO strategy_tips (game, category, keywords, content) VALUES (?, ?, ?, ?)",
                rows,
            )
            self._conn.commit()

    def search(self, game: str, keyword: str, limit: int = 2) -> list[str]:
        pattern = f"%{keyword}%"
        cur = self._conn.execute(
            """
            SELECT content FROM strategy_tips
            WHERE game = ? AND (keywords LIKE ? OR category LIKE ? OR content LIKE ?)
            LIMIT ?
            """,
            (game, pattern, pattern, pattern, limit),
        )
        return [row[0] for row in cur.fetchall()]

    def search_query(self, game: str, question: str, limit: int = 2) -> list[str]:
        """面向自然语言提问的轻量关键词打分检索。"""
        cur = self._conn.execute(
            "SELECT category, keywords, content FROM strategy_tips WHERE game = ?",
            (game,),
        )
        q_low = question.lower()
        scored: list[tuple[int, str]] = []
        for category, keywords, content in cur.fetchall():
            score = 0
            if category.lower() in q_low:
                score += 3
            for kw in str(keywords).split():
                if kw.lower() in q_low:
                    score += 4
            if score > 0:
                scored.append((score, content))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [content for _, content in scored[:limit]]

    def close(self) -> None:
        self._conn.close()

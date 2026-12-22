"""本地轻量 SQLite 攻略知识库（RAG 雏形）。

前期直接用 SQLite 关键词检索，零向量模型内存开销；
后续数据量变大时可无缝替换为 BGE-small-zh + ChromaDB。
"""

from __future__ import annotations

from pathlib import Path
import sqlite3


DEFAULT_TIPS = [
    ("m3guo", "通用节奏", "BOSS 刷钱 节奏", "BOSS 刷新前 30 秒优先清兵线占视野，避免被对面先手抢资源。"),
    ("m3guo", "对线", "补刀 防抓 压线", "对线期对面中单/游走位消失超过 6-8 秒，压线过深必须先回撤到安全距离。"),
    ("m3guo", "推塔", "减员 推塔 推进", "敌方减员 2 人以上且我方血量健康时，优先拿外塔扩大地图控制，少无意义追人。"),
    ("m3guo", "发育", "刷钱 核心装 回家", "经济达到核心装阈值时尽快在安全兵线后回城更新装备，不要带着几千块打架。"),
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
            self._conn.executemany(
                "INSERT INTO strategy_tips (game, category, keywords, content) VALUES (?, ?, ?, ?)",
                DEFAULT_TIPS,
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

    def close(self) -> None:
        self._conn.close()

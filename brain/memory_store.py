"""轻量长期记忆存储（纯标准库 SQLite，零额外依赖）。

记录玩家历史战绩、常用英雄、防抓预警次数和连胜/连败状态，
后续可无缝升级为 ChromaDB 向量记忆。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
import threading
import time


@dataclass(slots=True)
class MatchRecord:
    hero: str
    kills: int
    deaths: int
    assists: int
    result: str  # win | loss | unknown
    gank_warnings: int
    summary: str
    created_at: float = 0.0


class MemoryStore:
    """管理《梦三国 2》玩家长期记忆。"""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        # 语音回调线程也会读取玩家画像，连接允许跨线程并用锁串行化
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS match_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hero TEXT NOT NULL,
                kills INTEGER NOT NULL,
                deaths INTEGER NOT NULL,
                assists INTEGER NOT NULL,
                result TEXT NOT NULL,
                gank_warnings INTEGER NOT NULL,
                summary TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def save_match(self, record: MatchRecord) -> None:
        ts = record.created_at or time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO match_history
                    (hero, kills, deaths, assists, result, gank_warnings, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.hero,
                    record.kills,
                    record.deaths,
                    record.assists,
                    record.result,
                    record.gank_warnings,
                    record.summary,
                    ts,
                ),
            )
            self._conn.commit()

    def recent_matches(self, limit: int = 5) -> list[MatchRecord]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT hero, kills, deaths, assists, result, gank_warnings, summary, created_at
                FROM match_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cur.fetchall()
        return [MatchRecord(*row) for row in rows]

    def build_player_context(self) -> str:
        """生成简洁的玩家画像上下文，供 LLM 对话/复盘参考。"""
        recent = self.recent_matches(limit=5)
        if not recent:
            return "暂无历史对局记录。"
        wins = sum(1 for r in recent if r.result == "win")
        losses = sum(1 for r in recent if r.result == "loss")
        heroes = [r.hero for r in recent if r.hero]
        fav_hero = max(set(heroes), key=heroes.count) if heroes else "未知"
        avg_gank = round(sum(r.gank_warnings for r in recent) / len(recent), 1)
        return f"近 {len(recent)} 局战绩 {wins} 胜 {losses} 负，常用英雄 {fav_hero}，平均每局防抓预警 {avg_gank} 次。"

    def close(self) -> None:
        with self._lock:
            self._conn.close()

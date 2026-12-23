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
    boss_alerts: int = 0
    deaths_after_warning: int = 0
    key_items: str = ""
    boss_timers_used: int = 0


@dataclass(slots=True)
class HighlightMoment:
    """鹅次元风格“时刻 / 高光卡片”本地记录。"""

    persona_id: str
    hero: str
    event_type: str
    text: str
    kda: str = ""
    created_at: float = 0.0


class MemoryStore:
    """管理《梦三国 2》玩家长期记忆（含按人设独立的陪伴记忆与高光时刻）。"""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        # 语音回调线程也会读取玩家画像，连接允许跨线程并用锁串行化
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._apply_pragmas()
        self._init_schema()

    def _apply_pragmas(self) -> None:
        try:
            self._conn.execute("PRAGMA cache_size=-1024")
            self._conn.execute("PRAGMA temp_store=MEMORY")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.Error:
            pass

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
                created_at REAL NOT NULL,
                boss_alerts INTEGER NOT NULL DEFAULT 0,
                deaths_after_warning INTEGER NOT NULL DEFAULT 0,
                key_items TEXT NOT NULL DEFAULT '',
                boss_timers_used INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        # 按人设独立的偏好与记忆（对标鹅次元“每个角色独立记忆库”）
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS persona_notes (
                persona_id TEXT NOT NULL,
                note_key TEXT NOT NULL,
                note_value TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (persona_id, note_key)
            )
            """
        )
        # 按人设独立的陪伴统计与默契度
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS persona_affinity (
                persona_id TEXT PRIMARY KEY,
                matches_together INTEGER NOT NULL DEFAULT 0,
                chats_count INTEGER NOT NULL DEFAULT 0,
                highlights_count INTEGER NOT NULL DEFAULT 0,
                win_streak INTEGER NOT NULL DEFAULT 0,
                lose_streak INTEGER NOT NULL DEFAULT 0,
                last_seen_at REAL NOT NULL DEFAULT 0
            )
            """
        )
        # 鹅次元风格“时刻 / 高光卡片”（仅保留最近 50 条，内存/磁盘占用极小）
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS highlight_moments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                persona_id TEXT NOT NULL,
                hero TEXT NOT NULL,
                event_type TEXT NOT NULL,
                text TEXT NOT NULL,
                kda TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            )
            """
        )
        # 本局关键转折点故事线（用于故事化赛后复盘）
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS match_story_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                persona_id TEXT NOT NULL,
                hero TEXT NOT NULL,
                event_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                emotion TEXT NOT NULL DEFAULT 'calm',
                created_at REAL NOT NULL
            )
            """
        )
        # 兼容旧库平滑加列
        existing = {row[1] for row in self._conn.execute("PRAGMA table_info(match_history)").fetchall()}
        migrations = (
            ("boss_alerts", "INTEGER NOT NULL DEFAULT 0"),
            ("deaths_after_warning", "INTEGER NOT NULL DEFAULT 0"),
            ("key_items", "TEXT NOT NULL DEFAULT ''"),
            ("boss_timers_used", "INTEGER NOT NULL DEFAULT 0"),
        )
        for col, ddl in migrations:
            if col not in existing:
                self._conn.execute(f"ALTER TABLE match_history ADD COLUMN {col} {ddl}")
        self._conn.commit()

    def save_match(self, record: MatchRecord) -> None:
        ts = record.created_at or time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO match_history
                    (hero, kills, deaths, assists, result, gank_warnings, summary, created_at,
                     boss_alerts, deaths_after_warning, key_items, boss_timers_used)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    record.boss_alerts,
                    record.deaths_after_warning,
                    record.key_items,
                    record.boss_timers_used,
                ),
            )
            self._conn.commit()

    def update_latest_match_result(self, result: str, persona_id: str | None = None) -> bool:
        """回填最近一局记录的胜负结果（解决结算横幅晚于 HUD 消失出现的问题）。"""
        res = str(result or "").strip().lower()
        if res not in {"win", "loss", "draw"}:
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT id, result FROM match_history ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row or str(row[1]) != "unknown":
                return False
            match_id = int(row[0])
            self._conn.execute(
                "UPDATE match_history SET result = ? WHERE id = ?",
                (res, match_id),
            )
            if persona_id:
                pid = str(persona_id).strip() or "bro"
                aff = self._conn.execute(
                    "SELECT win_streak, lose_streak FROM persona_affinity WHERE persona_id = ?",
                    (pid,),
                ).fetchone()
                if aff is not None:
                    win_s, lose_s = int(aff[0]), int(aff[1])
                    if res == "win":
                        win_s += 1
                        lose_s = 0
                    elif res == "loss":
                        lose_s += 1
                        win_s = 0
                    self._conn.execute(
                        "UPDATE persona_affinity SET win_streak = ?, lose_streak = ? WHERE persona_id = ?",
                        (win_s, lose_s, pid),
                    )
            self._conn.commit()
            return True

    def recent_matches(self, limit: int = 5) -> list[MatchRecord]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT hero, kills, deaths, assists, result, gank_warnings, summary, created_at,
                       boss_alerts, deaths_after_warning, key_items, boss_timers_used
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
        total_warn_deaths = sum(r.deaths_after_warning for r in recent)
        extra = f"，预警后阵亡共 {total_warn_deaths} 次" if total_warn_deaths > 0 else ""
        return f"近 {len(recent)} 局战绩 {wins} 胜 {losses} 负，常用英雄 {fav_hero}，平均每局防抓预警 {avg_gank} 次{extra}。"

    # ---- 鹅次元风格：按人设独立记忆、默契度与高光时刻 ----

    def set_persona_note(self, persona_id: str, key: str, value: str, now: float | None = None) -> None:
        pid = str(persona_id or "bro").strip() or "bro"
        k = str(key or "").strip()[:32]
        v = str(value or "").strip()[:120]
        if not k or not v:
            return
        ts = time.time() if now is None else now
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO persona_notes (persona_id, note_key, note_value, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(persona_id, note_key) DO UPDATE SET
                    note_value = excluded.note_value,
                    updated_at = excluded.updated_at
                """,
                (pid, k, v, ts),
            )
            self._conn.commit()

    def get_persona_notes(self, persona_id: str) -> dict[str, str]:
        pid = str(persona_id or "bro").strip() or "bro"
        with self._lock:
            rows = self._conn.execute(
                "SELECT note_key, note_value FROM persona_notes WHERE persona_id = ? ORDER BY updated_at DESC",
                (pid,),
            ).fetchall()
        return {str(k): str(v) for k, v in rows}

    def record_interaction(
        self,
        persona_id: str,
        *,
        kind: str = "chat",
        result: str = "",
        now: float | None = None,
    ) -> None:
        """记录与指定人设的陪伴互动（chat / match / highlight）。"""
        pid = str(persona_id or "bro").strip() or "bro"
        ts = time.time() if now is None else now
        with self._lock:
            row = self._conn.execute(
                "SELECT matches_together, chats_count, highlights_count, win_streak, lose_streak FROM persona_affinity WHERE persona_id = ?",
                (pid,),
            ).fetchone()
            matches, chats, highlights, win_s, lose_s = row if row else (0, 0, 0, 0, 0)
            if kind == "match":
                matches += 1
                if result == "win":
                    win_s += 1
                    lose_s = 0
                elif result == "loss":
                    lose_s += 1
                    win_s = 0
            elif kind == "highlight":
                highlights += 1
            else:
                chats += 1
            self._conn.execute(
                """
                INSERT INTO persona_affinity
                    (persona_id, matches_together, chats_count, highlights_count, win_streak, lose_streak, last_seen_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(persona_id) DO UPDATE SET
                    matches_together = excluded.matches_together,
                    chats_count = excluded.chats_count,
                    highlights_count = excluded.highlights_count,
                    win_streak = excluded.win_streak,
                    lose_streak = excluded.lose_streak,
                    last_seen_at = excluded.last_seen_at
                """,
                (pid, matches, chats, highlights, win_s, lose_s, ts),
            )
            self._conn.commit()

    def get_persona_affinity(self, persona_id: str) -> dict[str, int]:
        pid = str(persona_id or "bro").strip() or "bro"
        with self._lock:
            row = self._conn.execute(
                "SELECT matches_together, chats_count, highlights_count, win_streak, lose_streak FROM persona_affinity WHERE persona_id = ?",
                (pid,),
            ).fetchone()
        if not row:
            return {"matches": 0, "chats": 0, "highlights": 0, "win_streak": 0, "lose_streak": 0}
        return {
            "matches": int(row[0]),
            "chats": int(row[1]),
            "highlights": int(row[2]),
            "win_streak": int(row[3]),
            "lose_streak": int(row[4]),
        }

    def record_highlight(
        self,
        persona_id: str,
        hero: str,
        event_type: str,
        text: str,
        kda: str = "",
        *,
        max_keep: int = 50,
        now: float | None = None,
    ) -> None:
        ts = time.time() if now is None else now
        pid = str(persona_id or "bro").strip() or "bro"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO highlight_moments (persona_id, hero, event_type, text, kda, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (pid, str(hero or "未知英雄"), str(event_type or "highlight"), str(text or "")[:160], str(kda or ""), ts),
            )
            self._conn.execute(
                """
                DELETE FROM highlight_moments
                WHERE id NOT IN (SELECT id FROM highlight_moments ORDER BY id DESC LIMIT ?)
                """,
                (max(5, int(max_keep)),),
            )
            self._conn.commit()
        self.record_interaction(pid, kind="highlight", now=ts)

    def recent_highlights(self, limit: int = 5, persona_id: str | None = None) -> list[HighlightMoment]:
        with self._lock:
            if persona_id:
                rows = self._conn.execute(
                    """
                    SELECT persona_id, hero, event_type, text, kda, created_at
                    FROM highlight_moments
                    WHERE persona_id = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (str(persona_id), limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT persona_id, hero, event_type, text, kda, created_at
                    FROM highlight_moments
                    ORDER BY id DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [HighlightMoment(*r) for r in rows]

    def build_persona_context(self, persona_id: str) -> str:
        """汇总全局战绩 + 该人设独立的陪伴默契与玩家偏好，用于连续陪伴感。"""
        parts = [self.build_player_context()]
        aff = self.get_persona_affinity(persona_id)
        if aff["matches"] > 0 or aff["chats"] > 0 or aff["highlights"] > 0:
            bits = []
            if aff["matches"] > 0:
                bits.append(f"一起打过 {aff['matches']} 局")
            if aff["chats"] > 0:
                bits.append(f"对话 {aff['chats']} 次")
            if aff["highlights"] > 0:
                bits.append(f"高光 {aff['highlights']} 次")
            if aff["win_streak"] >= 2:
                bits.append(f"连胜 {aff['win_streak']} 局")
            elif aff["lose_streak"] >= 2:
                bits.append(f"连败 {aff['lose_streak']} 局")
            parts.append("与你羁绊：" + "、".join(bits))
        notes = self.get_persona_notes(persona_id)
        if notes:
            note_txt = "；".join(f"{k}:{v}" for k, v in list(notes.items())[:5])
            parts.append("记住的玩家信息：" + note_txt)
        return "；".join(parts)

    def record_story_event(
        self,
        persona_id: str,
        hero: str,
        event_type: str,
        summary: str,
        emotion: str = "calm",
        *,
        max_keep: int = 80,
        now: float | None = None,
    ) -> None:
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO match_story_events (persona_id, hero, event_type, summary, emotion, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (str(persona_id or "bro"), str(hero or "未知英雄"), str(event_type), str(summary)[:160], str(emotion), ts),
            )
            self._conn.execute(
                "DELETE FROM match_story_events WHERE id NOT IN (SELECT id FROM match_story_events ORDER BY id DESC LIMIT ?)",
                (max(10, int(max_keep)),),
            )
            self._conn.commit()

    def recent_story_events(self, limit: int = 5, persona_id: str | None = None) -> list[dict[str, object]]:
        with self._lock:
            if persona_id:
                rows = self._conn.execute(
                    "SELECT persona_id, hero, event_type, summary, emotion, created_at FROM match_story_events WHERE persona_id = ? ORDER BY id DESC LIMIT ?",
                    (str(persona_id), limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT persona_id, hero, event_type, summary, emotion, created_at FROM match_story_events ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {"persona_id": r[0], "hero": r[1], "event_type": r[2], "summary": r[3], "emotion": r[4], "created_at": r[5]}
            for r in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

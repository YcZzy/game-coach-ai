"""本地轻量 SQLite 攻略知识库（RAG 雏形）。

前期直接用 SQLite 关键词检索，零向量模型内存开销；
后续数据量变大时可无缝替换为 BGE-small-zh + ChromaDB。
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading

HEROES_KNOWLEDGE_PATH = Path(__file__).resolve().parent.parent / "adapters" / "m3guo" / "heroes_knowledge.json"


DEFAULT_TIPS = [
    ("m3guo", "BOSS与炎魔", "BOSS 炎魔 精魄 炎魔之焰 上古号角 防抢", "娱乐模式第一波 BOSS 刷新前 30 秒优先清兵占视野；炎魔（主流约 17:30-18:00 刷新）极易爆发决胜团，击杀可获得炎魔之焰/上古号角或精魄，切忌无视野盲目偷打。"),
    ("m3guo", "熊王黑墨", "熊王 黑墨 巨熊掌 打断 殒天火", "熊王黑墨会随时间成长（约每 5 分钟增强），释放殒天火/熊王破等高伤 AOE 时注意打断，击杀掉落巨熊掌等增益道具。"),
    ("m3guo", "河道神符", "神符 控符 河道 2分钟", "河道神符每 2 分钟刷新一次，中路与辅助前期要积极控符并配合视野阴影，往往决定对线与游走胜负。"),
    ("m3guo", "对线", "抢2 补刀 消耗 仇恨", "开局第一波兵加第二波首兵可升 2 级，抢 2 打技能差；对拼时注意拉掉小兵仇恨避免白掉血。"),
    ("m3guo", "防抓", "消失 压线 视野 河道", "对面中单或游走位消失超过 6-8 秒，压线过深必须先回撤到安全距离，卡好河道与树林视野阴影。"),
    ("m3guo", "推塔", "减员 推塔 推进 上高 号角", "敌方减员 2 人以上且我方血量健康时，优先拿外塔扩大地图控制；拿到上古号角后可协同兵线总攻高地。"),
    ("m3guo", "发育", "刷钱 打野 打野位 掠夺 TP 远线 猎空爪 金沙影", "娱乐局奉行掠夺式刷钱：清本路线→收己野→掠夺敌野并用 TP 收无人远线；打野位可关注猎空爪过渡、金沙影等野区装备加快成型。"),
    ("m3guo", "出装", "跳石 御魔 BKB 红甲 专属 无双刃盾 碎甲之锥", "跳石依然是先手开团与逃生灵魂装；多控阵容输出位务必补御魔（青钢枪/盘龙枪）或红甲；对抗高物理爆发可考虑真*无双刃盾，破高甲可用碎甲之锥。"),
    ("m3guo", "节奏", "游走 支援 抱团 葫芦娃 五行增益", "4-11 级是游走黄金期，推完线多看小地图打以多打少；常备 TP 及时支援并关注野区五行增益，切忌逆风单带一个一个送。"),
]


class StrategyKnowledgeBase:
    """基于 SQLite 的轻量攻略检索库。"""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        # 语音识别回调在后台线程里检索攻略，SQLite 连接需允许跨线程并用锁串行化访问
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._init_schema()
        self._seed_defaults()
        self._sync_ai_kb()

    def _sync_ai_kb(self) -> None:
        """把梦三百科·AI 智能资料库的 145 英雄资料与版本热度同步进知识库（供 F8 语音问答检索）。"""
        try:
            from adapters.m3guo import ai_kb

            kb = ai_kb.load_ai_kb()
            heroes = kb.get("heroes") or {}
            if not heroes:
                return
            rows: list[tuple[str, str, str, str]] = []
            for name in heroes:
                brief = ai_kb.hero_brief(name, with_build=True, with_skills=True)
                if not brief:
                    continue
                pos = " ".join(ai_kb.hero_positions(name))
                rows.append(
                    (
                        "m3guo",
                        f"英雄资料:{name}",
                        f"{name} {pos} 出装 装备 加点 技能 打法 怎么玩 攻略",
                        brief,
                    )
                )
            hot = ai_kb.hot_list()[:12]
            if hot:
                hot_txt = "、".join(f"{r.get('name')}({r.get('hot')})" for r in hot if r.get("name"))
                rows.append(
                    (
                        "m3guo",
                        "版本热度",
                        "热度 热门 强势 版本 T0 T1 上榜 英雄",
                        f"官方AI资料库每日热度榜（{kb.get('hot_date') or ''}）前{len(hot)}：{hot_txt}",
                    )
                )
            with self._lock:
                self._conn.execute(
                    "DELETE FROM strategy_tips WHERE game = 'm3guo' AND "
                    "(category LIKE '英雄资料:%' OR category = '版本热度')"
                )
                self._conn.executemany(
                    "INSERT INTO strategy_tips (game, category, keywords, content) VALUES (?, ?, ?, ?)",
                    rows,
                )
                self._conn.commit()
        except Exception:
            # 资料库缺失/损坏时不影响知识库其他检索
            pass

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
                        content = tip if name in tip else f"【{name}】{tip}"
                        rows.append(("m3guo", f"英雄:{name}", kw, content))
            self._conn.executemany(
                "INSERT INTO strategy_tips (game, category, keywords, content) VALUES (?, ?, ?, ?)",
                rows,
            )
            self._conn.commit()

    def search(self, game: str, keyword: str, limit: int = 2) -> list[str]:
        pattern = f"%{keyword}%"
        with self._lock:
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
        with self._lock:
            cur = self._conn.execute(
                "SELECT category, keywords, content FROM strategy_tips WHERE game = ?",
                (game,),
            )
            rows = cur.fetchall()
        q_low = question.lower()
        scored: list[tuple[int, str]] = []
        for category, keywords, content in rows:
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
        with self._lock:
            self._conn.close()

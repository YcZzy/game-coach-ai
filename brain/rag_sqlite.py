"""本地轻量 SQLite 攻略知识库（RAG 雏形）。

前期直接用 SQLite 关键词检索，零向量模型内存开销；
后续数据量变大时可无缝替换为 BGE-small-zh + ChromaDB。
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading

from brain.bm25 import Bm25Index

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


# 玩家常见黑话/口语 → 知识库标准检索词扩展（零模型依赖，显著提高自然提问召回率）
SLANG_EXPANSIONS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("刮痧", "打不动", "肉太厚", "护甲高", "坦度高"), ("碎甲之锥", "破甲", "出装")),
    (("控多", "控制多", "被控", "晕到死", "秒控"), ("御魔", "BKB", "红甲", "青钢枪")),
    (("站不住", "老被秒", "保命", "太脆", "爆发高"), ("红甲", "御魔", "跳石", "无双刃盾")),
    (("蹲人", "老被抓", "gank", "老死"), ("防抓", "视野", "消失")),
    (("抢龙", "大龙", "大哥", "主宰"), ("炎魔", "BOSS", "上古号角")),
    (("刷不动", "好穷", "没钱", "经济差"), ("刷钱", "掠夺", "猎空爪", "发育")),
    (("拆迁", "推不动", "上高地"), ("推塔", "号角", "减员")),
    (("切后排", "留不住人"), ("跳石", "游走", "支援")),
    (("熊掌", "熊王"), ("熊王", "黑墨", "巨熊掌")),
    (("逆风", "翻盘", "劣势", "打不过", "守高"), ("逆风", "翻盘", "发育", "守塔")),
    (("出门装", "开局买", "开局出", "一级买"), ("出门装", "开局", "对线")),
    (("新手", "入门", "好上手", "推荐英雄"), ("新手", "推荐", "入门")),
    (("红甲", "红龙鳞甲"), ("抵挡*红龙鳞甲", "红龙鳞甲")),
)


def expand_slang_terms(question: str) -> list[str]:
    """根据口语黑话返回补充的标准检索词（保留去重顺序）。"""
    q_low = question.lower()
    expanded: list[str] = []
    seen: set[str] = set()
    for triggers, targets in SLANG_EXPANSIONS:
        if any(tr in q_low for tr in triggers):
            for tg in targets:
                tg_low = tg.lower()
                if tg_low not in seen:
                    seen.add(tg_low)
                    expanded.append(tg_low)
    return expanded


class StrategyKnowledgeBase:
    """基于 SQLite 的轻量攻略检索库。"""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        # 语音识别回调在后台线程里检索攻略，SQLite 连接需允许跨线程并用锁串行化访问
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._bm25_cache: dict[str, Bm25Index] = {}
        self._apply_pragmas()
        self._init_schema()
        self._seed_defaults()
        self._sync_ai_kb()

    def _apply_pragmas(self) -> None:
        """限制 SQLite 页缓存至 1MB，并启用 WAL 降低读写阻塞。"""
        try:
            self._conn.execute("PRAGMA cache_size=-1024")
            self._conn.execute("PRAGMA temp_store=MEMORY")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.Error:
            pass

    def _ai_kb_signature(self) -> str:
        from adapters.m3guo import ai_kb

        parts: list[str] = []
        for path in (
            ai_kb.AI_KB_PATH,
            ai_kb.AI_KB_DIR / "recommend-maps.json",
            ai_kb.AI_KB_DIR / "recommend-strategies.json",
            ai_kb.AI_KB_DIR / "dt26_official_guides.json",
        ):
            try:
                st = path.stat()
                parts.append(f"{path.name}:{st.st_mtime_ns}:{st.st_size}")
            except OSError:
                parts.append(f"{path.name}:missing")
        return "|".join(parts)

    def _sync_ai_kb(self) -> None:
        """把梦三百科·AI 智能资料库的 145 英雄资料与版本热度同步进知识库（文件未变时跳过重写）。"""
        try:
            from adapters.m3guo import ai_kb

            sig = self._ai_kb_signature()
            with self._lock:
                cur = self._conn.execute("SELECT value FROM kb_meta WHERE key = 'ai_kb_sig'")
                row = cur.fetchone()
                cnt = self._conn.execute(
                    "SELECT COUNT(*) FROM strategy_tips WHERE game = 'm3guo' AND category LIKE '英雄资料:%'"
                ).fetchone()[0]
                if row and row[0] == sig and cnt > 0:
                    return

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
            for item_name in (kb.get("items") or {}):
                item_desc = ai_kb.item_brief(item_name)
                if not item_desc:
                    continue
                info = (kb.get("items") or {}).get(item_name) or {}
                pos = " ".join(info.get("positions") or [])
                short_name = item_name.split("*")[-1] if "*" in item_name else item_name
                aliases = [k for k, v in ai_kb._ITEM_ALIASES.items() if v == item_name]
                alias_str = " ".join(aliases)
                kw = f"{item_name} {short_name} {alias_str} {pos} 装备 价格 多少钱 属性 效果".strip()
                rows.append(("m3guo", f"装备资料:{item_name}", kw, item_desc))
            for fname in ("recommend-maps.json", "recommend-strategies.json"):
                for entry in ai_kb.load_news_entries(fname):
                    title = entry["title"]
                    tag = entry["tag"]
                    sub = entry["subtitle"]
                    summary = entry["summary"].replace("\n", " ")[:220]
                    text = f"【{title}】{sub}：{summary}" if sub else f"【{title}】{summary}"
                    combined_meta = f"{title} {tag} {sub}"
                    # 隔离非娱乐*三国无双（DT26）模式的攻略资讯，避免问“新手玩什么英雄”串出军团出征/官渡内容
                    is_other_mode = any(m in combined_meta for m in ("军团出征", "英霸官渡", "官渡", "天命*荆州", "荆州争霸", "三国争霸"))
                    entry_mode = "other" if is_other_mode else "dt26"
                    rows.append(
                        (
                            "m3guo",
                            f"官方资讯:{title}",
                            f"{title} {tag} 攻略 更新 改动 玩法 新手".strip(),
                            text,
                            entry_mode,
                        )
                    )
            dt26_guides_path = ai_kb.AI_KB_DIR / "dt26_official_guides.json"
            if dt26_guides_path.exists():
                guides_data = json.loads(dt26_guides_path.read_text(encoding="utf-8"))
                for g in guides_data.get("entries") or []:
                    cat = str(g.get("category") or "").strip()
                    kw = str(g.get("keywords") or "").strip()
                    content = str(g.get("content") or "").strip()
                    if cat and content:
                        rows.append(("m3guo", cat, kw, content, "dt26"))
            normalized_rows = [r if len(r) == 5 else (*r, "dt26") for r in rows]
            with self._lock:
                self._conn.execute(
                    "DELETE FROM strategy_tips WHERE game = 'm3guo' AND "
                    "(category LIKE '英雄资料:%' OR category LIKE '装备资料:%' "
                    "OR category LIKE '官方资讯:%' OR category LIKE 'DT26指南:%' "
                    "OR category = '版本热度')"
                )
                self._conn.executemany(
                    "INSERT INTO strategy_tips (game, category, keywords, content, mode) VALUES (?, ?, ?, ?, ?)",
                    normalized_rows,
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO kb_meta (key, value) VALUES ('ai_kb_sig', ?)",
                    (sig,),
                )
                self._conn.commit()
                self._bm25_cache.clear()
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
                content TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'all'
            )
            """
        )
        # 兼容旧库平滑补齐 mode 列，用于隔离娱乐*三国无双(dt26)与其他地图攻略
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(strategy_tips)").fetchall()}
        if "mode" not in cols:
            self._conn.execute("ALTER TABLE strategy_tips ADD COLUMN mode TEXT NOT NULL DEFAULT 'all'")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_strategy_game_cat ON strategy_tips(game, category)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_strategy_game_mode ON strategy_tips(game, mode)"
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kb_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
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

    def search(self, game: str, keyword: str, limit: int = 2, mode: str = "dt26") -> list[str]:
        pattern = f"%{keyword}%"
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT content FROM strategy_tips
                WHERE game = ? AND mode IN (?, 'all')
                  AND (keywords LIKE ? OR category LIKE ? OR content LIKE ?)
                LIMIT ?
                """,
                (game, mode, pattern, pattern, pattern, limit),
            )
            return [row[0] for row in cur.fetchall()]

    @staticmethod
    def _candidate_tokens(question: str) -> list[str]:
        """抽取用于 SQLite 粗筛的 2~4 字词片与英文词，避免每次提问全表搬运进 Python。"""
        import re

        q = question.lower()
        tokens: list[str] = []
        seen: set[str] = set()
        for m in re.findall(r"[a-z0-9]{2,}", q):
            if m not in seen:
                seen.add(m)
                tokens.append(m)
        for seg in re.findall(r"[\u4e00-\u9fff]{2,}", q):
            # 取 2-gram 滑窗（上限控制，防止极长句子构造太多 LIKE）
            for i in range(0, min(len(seg) - 1, 14)):
                tok = seg[i : i + 2]
                if tok not in seen:
                    seen.add(tok)
                    tokens.append(tok)
                    if len(tokens) >= 16:
                        return tokens
        return tokens

    def _get_bm25(self, game: str, mode: str) -> Bm25Index:
        key = f"{game}:{mode}"
        idx = self._bm25_cache.get(key)
        if idx is None:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT category, keywords, content FROM strategy_tips WHERE game = ? AND mode IN (?, 'all')",
                    (game, mode),
                ).fetchall()
            idx = Bm25Index()
            idx.build([(str(c), str(k), str(t)) for c, k, t in rows])
            self._bm25_cache[key] = idx
        return idx

    def search_query(self, game: str, question: str, limit: int = 2, mode: str = "dt26") -> list[str]:
        """面向自然语言提问的混合检索（黑话同义词扩展 + 模式隔离 + 精确实体加权 + BM25 排序）。"""
        q_low = question.lower()
        slang_terms = expand_slang_terms(q_low)
        bm25_scores: dict[str, float] = {}
        try:
            bm25 = self._get_bm25(game, mode)
            for sc, _cat, content in bm25.search(q_low, extra_terms=slang_terms, limit=12):
                bm25_scores[content] = sc
        except Exception:
            pass
        tokens = self._candidate_tokens(q_low)
        for st in slang_terms:
            if st not in tokens:
                tokens.append(st)
        tokens = tokens[:24]
        with self._lock:
            rows = []
            if tokens:
                clauses = " OR ".join("(keywords LIKE ? OR category LIKE ?)" for _ in tokens)
                params: list[str] = [game, mode]
                for tok in tokens:
                    pat = f"%{tok}%"
                    params.extend((pat, pat))
                cur = self._conn.execute(
                    f"SELECT category, keywords, content FROM strategy_tips "
                    f"WHERE game = ? AND mode IN (?, 'all') AND ({clauses})",
                    params,
                )
                rows = cur.fetchall()
            if not rows:
                cur = self._conn.execute(
                    "SELECT category, keywords, content FROM strategy_tips WHERE game = ? AND mode IN (?, 'all')",
                    (game, mode),
                )
                rows = cur.fetchall()
        scored: list[tuple[int, str]] = []
        # 问"出装/打法"类通用词权重略低，避免压过具体的英雄/装备/主题词
        generic_kws = {
            "出装", "装备", "加点", "技能", "打法", "怎么玩", "攻略",
            "价格", "多少钱", "属性", "效果", "更新", "改动", "玩法", "新手",
            "热门", "强势", "版本", "英雄", "其他", "推荐",
        }
        is_item_price_q = any(w in q_low for w in ("多少钱", "价格", "多贵", "什么效果", "属性"))
        is_recipe_q = any(w in q_low for w in ("配方", "合成", "怎么合", "配件"))
        is_counter_q = any(w in q_low for w in ("克制", "怕谁", "搭档", "配合"))
        for category, keywords, content in rows:
            cat_low = str(category).lower()
            content_low = str(content).lower()
            score = 0
            if cat_low in q_low:
                score += 6
            # 提取 "英雄资料:于禁" / "装备资料:跳石" 里的实体名做精确加权
            entity = cat_low.split(":", 1)[1].strip() if ":" in cat_low else ""
            if entity and len(entity) >= 2 and entity in q_low:
                score += 12
            if is_item_price_q and cat_low.startswith("装备资料:") and entity and entity in q_low:
                score += 6
            if is_recipe_q and cat_low.startswith("dt26指南:合成配方-"):
                score += 6
            if is_counter_q and cat_low.startswith("dt26指南:克制与搭档-"):
                score += 6
            for kw in str(keywords).split():
                kw_low = kw.lower()
                if len(kw_low) < 2:
                    continue
                if kw_low in q_low:
                    score += 1 if kw_low in generic_kws else 5
            for st in slang_terms:
                if st in cat_low or st in str(keywords).lower() or st in content_low:
                    score += 1 if st in generic_kws else 2
            bm_sc = bm25_scores.get(content, 0.0)
            total = score + bm_sc * 1.2
            if total > 0:
                scored.append((total, content))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [content for _, content in scored[:limit]]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

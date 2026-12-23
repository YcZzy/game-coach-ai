"""《梦三国 2》界面（屏幕状态）识别。

对外置视觉来说，"当前在哪个界面"和"对局内数据"同样重要：
城镇挂机、房间等待、选英雄、对局中、结算界面需要区分，否则会在大厅/选人时
误用对局 HUD 数据（比如把城镇顶部的时钟当成对局时钟、把大厅绿条当成残血）。
"""

from __future__ import annotations

from enum import Enum
import re


class ScreenState(str, Enum):
    UNKNOWN = "unknown"           # 未知界面 / 载入中 / 识别不到
    CITY = "city"                 # 城镇大厅（挂机、组队、房间列表）
    ROOM_WAIT = "room_wait"       # 房间等待（等人准备）
    HERO_SELECT = "hero_select"   # 选择英雄界面
    IN_GAME = "in_game"           # 对局中
    RESULT = "result"             # 对局结算界面


SCREEN_LABELS: dict[ScreenState, str] = {
    ScreenState.UNKNOWN: "未知界面（菜单/载入中）",
    ScreenState.CITY: "城镇大厅（挂机/组队界面，不在对局中）",
    ScreenState.ROOM_WAIT: "房间等待界面（等人准备，对局尚未开始）",
    ScreenState.HERO_SELECT: "选择英雄界面（对局尚未开始）",
    ScreenState.IN_GAME: "对局中",
    ScreenState.RESULT: "对局结算界面（上一局刚结束）",
}


def screen_label(state: ScreenState) -> str:
    return SCREEN_LABELS.get(state, SCREEN_LABELS[ScreenState.UNKNOWN])


def _normalize(text: str) -> str:
    """去掉空白/标点，兼容 OCR 在词中间插入空格或符号的情况（"开始 匹配"）。"""
    return re.sub(r"[\s\W_]+", "", (text or "").lower())


def _matched(norm: str, words: tuple[str, ...]) -> list[str]:
    return [w for w in words if w in norm]


# ---- 关键词库（均按 normalize 后的文本做子串匹配） ----

_CITY_STRONG = ("开始匹配", "房间列表")
_CITY_WORDS = (
    "开始匹配",
    "房间列表",
    "创建房间",
    "所有地图",
    "玩家列表",
    "娱乐三国无双",
    "商城",
    "仓库",
    "军饷铺",
    "社交",
    "帮派",
    "成就",
    "房间号",
)

_ROOM_STRONG = (
    "取消准备",
    "全部准备",
    "准备就绪",
    "已准备",
    "开始游戏",
    "开始战斗",
    "离开房间",
    "邀请好友",
    "房间设置",
    "发起匹配",
    "房间内",
    "等待玩家",
    # 真实房间界面（梦三国2 娱乐三国无双房间）实测文案：
    # 顶部「晚风的房间 / 娱乐·三国无双 / 竞武模式」，中间「平均战斗力：12254」
    "平均战斗力",
    "竞武模式",
)
_ROOM_WORDS = ("准备", "邀请", "房间号", "等待", "离开", "房间内")
# 房间界面实测：左下「人数：1/5 匹配 返回」、房间名「xxx的房间」、顶部「常规」「复制」
_ROOM_HINTS = ("匹配", "返回", "人数", "常规", "复制", "空位")

# 选英雄界面（来源：官方新手教学 + 真实界面 OCR 实测）：
# 实测文案：推荐英雄 / 全部英雄 / 换装特效 / 定位 / 法术输出 / 物理输出 / 控制 / 生存 / 辅助 /
#           禁用英雄 / 我方 / 敌方 / 交换 / 曹操阵营 / 位置 / 重选 / 随机 / 准备 / 优势路空无一人
_HERO_STRONG = (
    "选择英雄",
    "请选择英雄",
    "选择你的英雄",
    "英雄选择",
    "选择英",
    "锁定英雄",
    "随机选择",
    "更换英雄",
    "选定英雄",
    "推荐英雄",
    "全部英雄",
    "禁用英雄",
    "换装特效",
    "重选",
)
_HERO_SUPPORT = ("随机", "确定", "锁定", "倒计时", "剩余时间", "更换", "英雄", "优势路", "劣势路", "阵营")

# 对局结算界面（真实截图 OCR 实测：商会/房间界面残留在背景里也能看到「人数 1/5 匹配 返回」，
# 所以结算必须排在房间等待之前判定）：
# 实测文案：本场战绩 / 荣誉称号 / 击/伤/助 / 详细数据 / 图表 / 时间：18分19秒 / 本局收益 / 关闭 / 胜利 / 魏国 吴国
_RESULT_STRONG = (
    "胜利",
    "失败",
    "平局",
    "本场战绩",
    "荣誉称号",
    "本局收益",
    "战力加成",
    "基础结算",
    "返回大厅",
    "再来一局",
)
_RESULT_SUPPORT = (
    "结算",
    "本局",
    "战绩",
    "评分",
    "伤害",
    "数据",
    "详细数据",
    "图表",
    "装备",
    "互动",
    "积分",
    "击/伤/助",
    "时间",
    "地图",
)


def _classify(text: str) -> tuple[ScreenState, list[str]]:
    norm = _normalize(text)
    if not norm:
        return ScreenState.UNKNOWN, []

    # 1) 结算：出现「本场战绩/荣誉称号/胜利…」等结算强词 + 任一数据词，或 >=3 个数据词
    rs = _matched(norm, _RESULT_STRONG)
    ru = _matched(norm, _RESULT_SUPPORT)
    if (rs and ru) or len(ru) >= 3:
        return ScreenState.RESULT, list(dict.fromkeys(rs + ru))[:6]

    # 2) 选英雄：出现明确选将词，或"随机/更换/剩余时间"组合，或 分路提示词(优势路/劣势路)+英雄
    hs = _matched(norm, _HERO_STRONG)
    if hs:
        return ScreenState.HERO_SELECT, hs
    if "随机" in norm and any(w in norm for w in ("剩余时间", "更换", "选定", "倒计时")):
        return ScreenState.HERO_SELECT, ["随机+"]
    if any(w in norm for w in ("优势路", "劣势路", "分路")) and "英雄" in norm:
        return ScreenState.HERO_SELECT, ["分路+英雄"]

    # 3) 城镇强词优先：「开始匹配 / 房间列表」是城镇独有（房间内有「匹配」「返回」但不会出现
    #    「开始匹配」，避免城镇房间列表里的房名「xxx的房间」被误判成房间等待）
    cs = _matched(norm, _CITY_STRONG)
    if cs:
        cw = _matched(norm, _CITY_WORDS)
        return ScreenState.CITY, list(dict.fromkeys(cs + cw))[:6]

    # 4) 房间等待：明确的房间界面词（真实界面：平均战斗力/竞武模式/人数 1/5/匹配+返回），
    #    或「准备」+ 房间上下文
    rm_s = _matched(norm, _ROOM_STRONG)
    if rm_s:
        return ScreenState.ROOM_WAIT, rm_s
    rm_h = _matched(norm, _ROOM_HINTS)
    if ("的房间" in norm or "人数" in norm) and len(rm_h) >= 2:
        # 房名「xxx的房间」或「人数：1/5」+ 至少两个房间按钮/信息词（匹配/返回/常规/复制）
        return ScreenState.ROOM_WAIT, (["的房间" if "的房间" in norm else "人数"] + rm_h)[:6]
    if "准备" in norm:
        rm_w = _matched(norm, _ROOM_WORDS)
        if len(rm_w) >= 2:
            return ScreenState.ROOM_WAIT, ["准备"] + rm_w[:3]

    # 5) 城镇：两个以上城镇功能词
    cw = _matched(norm, _CITY_WORDS)
    if len(cw) >= 2:
        return ScreenState.CITY, cw[:6]

    return ScreenState.UNKNOWN, []


def classify_match_result(text: str) -> str:
    """从结算界面 OCR 文本中识别本局胜负（win | loss | draw | unknown）。"""
    norm = _normalize(text)
    if not norm:
        return "unknown"
    win_hits = sum(1 for w in ("胜利", "大获全胜", "凯旋", "获胜") if w in norm)
    loss_hits = sum(1 for w in ("失败", "战败", "惜败", "遗憾落败") if w in norm)
    if win_hits > 0 and loss_hits == 0:
        return "win"
    if loss_hits > 0 and win_hits == 0:
        return "loss"
    if "平局" in norm and win_hits == 0 and loss_hits == 0:
        return "draw"
    return "unknown"


def classify_screen_text(text: str) -> ScreenState:
    """按全屏 OCR 文本判定当前处于哪个非对局界面（对局由 HUD 证据单独判定）。"""
    return _classify(text)[0]


def classify_screen_text_with_matches(text: str) -> tuple[ScreenState, list[str]]:
    """同 classify_screen_text，额外返回命中的关键词（用于日志诊断）。"""
    return _classify(text)


class ScreenStateTracker:
    """界面状态稳定器：连续多次观察到同一界面才切换，防止单次 OCR 抖动。"""

    def __init__(self, confirm_hits: int = 2, unknown_confirm_hits: int = 3) -> None:
        self.state: ScreenState = ScreenState.UNKNOWN
        self.confirm_hits = max(1, int(confirm_hits))
        self.unknown_confirm_hits = max(1, int(unknown_confirm_hits))
        self._pending: ScreenState | None = None
        self._count = 0

    def observe(self, raw: ScreenState, *, immediate: bool = False) -> ScreenState:
        if raw == self.state:
            self._pending = None
            self._count = 0
            return self.state
        if immediate and raw != ScreenState.UNKNOWN:
            self._pending = None
            self._count = 0
            self.state = raw
            return self.state
        if raw == self._pending:
            self._count += 1
        else:
            self._pending = raw
            self._count = 1
        needed = self.unknown_confirm_hits if raw == ScreenState.UNKNOWN else self.confirm_hits
        if self._count >= needed:
            self.state = raw
            self._pending = None
            self._count = 0
        return self.state

    def reset(self) -> None:
        self.state = ScreenState.UNKNOWN
        self._pending = None
        self._count = 0

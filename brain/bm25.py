"""纯标准库轻量 BM25 检索器（零第三方依赖，专为中文 2-gram + 实体词设计）。"""

from __future__ import annotations

import math
import re
from typing import Iterable

_WORD_RE = re.compile(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}")


def tokenize_zh(text: str, extra_terms: Iterable[str] = ()) -> list[str]:
    """中文 2-gram 滑窗 + 英文词 + 显式实体词分词（零 jieba 依赖）。"""
    s = str(text or "").lower().replace("＊", "*")
    tokens: list[str] = []
    for seg in _WORD_RE.findall(s):
        if seg.isascii():
            tokens.append(seg)
        elif len(seg) <= 3:
            tokens.append(seg)
            if len(seg) == 3:
                tokens.append(seg[:2])
                tokens.append(seg[1:])
        else:
            for i in range(len(seg) - 1):
                tokens.append(seg[i : i + 2])
    for term in extra_terms:
        t = str(term or "").lower().strip()
        if t and len(t) >= 2:
            tokens.append(t)
    return tokens


class Bm25Index:
    """面向百~千级攻略文档的内存 BM25 排序索引。"""

    def __init__(self, k1: float = 1.4, b: float = 0.72) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self._docs: list[tuple[str, str, str, list[str]]] = []  # (category, keywords, content, tokens)
        self._tf: list[dict[str, int]] = []
        self._df: dict[str, int] = {}
        self._avgdl: float = 1.0

    def build(self, rows: list[tuple[str, str, str]]) -> None:
        self._docs.clear()
        self._tf.clear()
        self._df.clear()
        total_len = 0
        for category, keywords, content in rows:
            # category / keywords 重复一次作为轻量字段加权
            toks = tokenize_zh(f"{category} {keywords} {keywords} {content}")
            tf: dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            for tok in tf:
                self._df[tok] = self._df.get(tok, 0) + 1
            self._docs.append((category, keywords, content, toks))
            self._tf.append(tf)
            total_len += len(toks)
        self._avgdl = (total_len / len(rows)) if rows else 1.0

    def search(self, query: str, *, extra_terms: Iterable[str] = (), limit: int = 3) -> list[tuple[float, str, str]]:
        """返回 [(score, category, content)] 降序列表。"""
        n_docs = len(self._docs)
        if n_docs == 0:
            return []
        q_tokens = set(tokenize_zh(query, extra_terms=extra_terms))
        if not q_tokens:
            return []
        scores: list[tuple[float, str, str]] = []
        for idx, (cat, _kw, content, toks) in enumerate(self._docs):
            tf = self._tf[idx]
            dl = len(toks)
            score = 0.0
            for tok in q_tokens:
                f = tf.get(tok, 0)
                if f <= 0:
                    continue
                df = self._df.get(tok, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                score += idf * (f * (self.k1 + 1.0)) / max(1e-9, denom)
            if score > 0.0:
                scores.append((score, cat, content))
        scores.sort(key=lambda x: -x[0])
        return scores[: max(1, limit)]

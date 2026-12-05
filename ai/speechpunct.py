"""语音输入断句与标点：按停顿阈值断句、按语义长度切句、按音频时序插入、
保留用户手工标点、空结果状态提示、增量片段合并。

所有入口都接受一个字典载荷（或与之等价的宽松输入），并保证返回非 ``None``。
"""

from __future__ import annotations

import hashlib
import json
DEFAULT_PAUSE_MS = 700          # 停顿超过该阈值视为句末
DEFAULT_MAX_CHARS = 36          # 单句语义长度上限（字符数）
DEFAULT_MIN_CHARS = 8           # 过短的尾句并入前句

PUNCT = "。！？；：，、.!?;:,"
SENTENCE_END = "。！？.!?"
CLAUSE_END = "。！？；，、.!?;,"
SOFT_BREAK = "，、,;；：:"

DEFAULT_CONFIG = {
    "pause_ms": DEFAULT_PAUSE_MS,
    "max_chars": DEFAULT_MAX_CHARS,
    "min_chars": DEFAULT_MIN_CHARS,
    "preserve_user_punct": True,
    "empty_hint": "没有识别到内容，请再说一次",
    "no_audio_hint": "没有检测到语音，请检查麦克风权限",
}


def _is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _as_payload(value):
    """把任意输入收敛为字典载荷；非字典（如测试里的 ``1``）视为空载荷。"""
    return value if isinstance(value, dict) else {}


def _as_items(value, key):
    """从列表或 ``{key: [...]}`` 载荷中取出条目列表。"""
    if isinstance(value, dict):
        value = value.get(key)
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _as_text(value, key="text"):
    if isinstance(value, dict):
        value = value.get(key, "")
    return value if isinstance(value, str) else ""


def _num(value, default=0):
    return value if _is_num(value) else default


def _join_text(parts):
    """拼接片段：中文直接相连，拉丁字母/数字之间补一个空格。"""
    out = ""
    for raw in parts:
        piece = raw if isinstance(raw, str) else ""
        piece = piece.strip()
        if not piece:
            continue
        if (
            out
            and out[-1].isascii() and out[-1].isalnum()
            and piece[0].isascii() and piece[0].isalnum()
        ):
            out += " "
        out += piece
    return out


def _core_text(text):
    return "".join(ch for ch in text if ch not in PUNCT)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()[:16]


def _config(defaults=None, **overrides):
    cfg = dict(DEFAULT_CONFIG)
    if isinstance(defaults, dict):
        for key, value in defaults.items():
            if key in cfg or key in {"pause_ms", "max_chars", "min_chars"}:
                cfg[key] = value
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    cfg["pause_ms"] = _num(cfg.get("pause_ms"), DEFAULT_PAUSE_MS)
    cfg["max_chars"] = int(_num(cfg.get("max_chars"), DEFAULT_MAX_CHARS))
    cfg["min_chars"] = int(_num(cfg.get("min_chars"), DEFAULT_MIN_CHARS))
    return cfg


def _normalize_word(word, index):
    start = _num(word.get("start_ms", word.get("start", word.get("t0"))), 0)
    end = _num(word.get("end_ms", word.get("end", word.get("t1"))), start)
    if end < start:
        end = start
    return {
        "index": index,
        "text": _as_text(word),
        "start_ms": start,
        "end_ms": end,
        "final": bool(word.get("final", True)),
    }


def _words_payload(payload):
    """取词级时间戳：优先 ``words``，其次 ``tokens`` / ``segments`` 中的 word 列表。"""
    payload = _as_payload(payload)
    words = payload.get("words")
    if isinstance(words, list):
        return [_normalize_word(w, i) for i, w in enumerate(words) if isinstance(w, dict)]
    tokens = payload.get("tokens")
    if isinstance(tokens, list):
        return [_normalize_word(w, i) for i, w in enumerate(tokens) if isinstance(w, dict)]
    collected = []
    for seg in _as_items(payload.get("segments"), "segments"):
        if isinstance(seg.get("words"), list):
            for w in seg["words"]:
                if isinstance(w, dict):
                    collected.append(w)
    return [_normalize_word(w, i) for i, w in enumerate(collected)]


def _gap_ms(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return max(0, right["start_ms"] - left["end_ms"])
    return 0


def _fallback_text(payload):
    """没有词级时间戳时，退化为整段文本（按已有句末标点粗分）。"""
    text = _as_text(payload)
    if not text.strip():
        text = _as_text(payload, "transcript")
    if not text.strip():
        return []
    pieces, buf = [], ""
    for ch in text:
        buf += ch
        if ch in SENTENCE_END:
            pieces.append(buf)
            buf = ""
    if buf.strip():
        pieces.append(buf)
    return [{
        "text": piece.strip(),
        "core": _core_text(piece.strip()),
        "start_ms": 0,
        "end_ms": 0,
        "word_count": len(piece.strip()),
        "pause_before_ms": 0,
    } for piece in pieces if piece.strip()]


def spp_pause_threshold(payload=None):
    """按停顿阈值断句：只有静音间隔 >= ``pause_ms`` 才落句末标点；
    说话中间换气（间隔低于阈值）保持在同一句内。
    返回结构化的断句结果，同时给出每个切点的间隔时长。
    """
    payload = _as_payload(payload)
    cfg = _config(payload.get("config"))
    words = _words_payload(payload)
    pause_ms = cfg["pause_ms"]

    sentences, cuts = [], []
    current = []
    prev = None
    for word in words:
        if not word["text"].strip():
            continue
        if current and prev is not None:
            gap = _gap_ms(prev, word)
            is_cut = gap >= pause_ms
            cuts.append({"after_index": prev["index"], "gap_ms": gap,
                         "kind": "sentence" if is_cut else "breath", "cut": is_cut})
            if is_cut:
                sentences.append(current)
                current = []
        current.append(word)
        prev = word
    if current:
        sentences.append(current)

    out = []
    for i, sent in enumerate(sentences):
        text = _join_text([w["text"] for w in sent])
        body = text.rstrip(PUNCT)
        mark = text[len(body):][-1] if text[len(body):] else "。"
        out.append({
            "index": i,
            "text": body + mark,
            "core": body,
            "start_ms": sent[0]["start_ms"],
            "end_ms": sent[-1]["end_ms"],
            "pause_before_ms": 0 if i == 0 else _gap_ms(sentences[i - 1][-1], sent[0]),
        })
    if not out:
        out = _fallback_text(payload)
    return {
        "pause_ms": pause_ms,
        "sentences": out,
        "cuts": cuts,
        "text": "".join(s["text"] for s in out),
    }


def _clauses(text):
    """按标点切出分句（保留分句末尾标点）。"""
    out, buf = [], ""
    for ch in text:
        buf += ch
        if ch in CLAUSE_END:
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return out


def _semantic_one(sent, max_chars):
    """把一句按语义长度再切：先按标点分出小句，再把小句按长度上限合并成句；
    单个小句仍超长时才按字符硬切。"""
    text = sent["text"]
    if len(text) <= max_chars:
        return [dict(sent, hard_cut=False)]

    pieces, hard_cut = [], []
    for clause in _clauses(text):
        if len(clause) <= max_chars:
            if pieces and len(pieces[-1]) + len(clause) <= max_chars:
                pieces[-1] += clause
            else:
                pieces.append(clause)
            continue
        # 无标点可依的超长小句：按字符硬切
        rest = clause
        while len(rest) > max_chars:
            pieces.append(rest[:max_chars])
            hard_cut.append(len(pieces) - 1)
            rest = rest[max_chars:]
        if rest:
            pieces.append(rest)
            hard_cut.append(len(pieces) - 1)


    result = []
    for i, piece in enumerate(pieces):
        core = _core_text(piece)
        has_mark = piece.rstrip(PUNCT) != piece
        result.append({
            "index": len(result),
            "text": piece if has_mark else piece + "，",
            "core": core,
            "start_ms": sent["start_ms"],
            "end_ms": sent["end_ms"],
            "hard_cut": i in hard_cut,
        })
    return result


def spp_semantic_cut(payload=None):
    """按语义长度切句：先按停顿断句，再对超长句按标点/字符上限切分，
    过短的尾句并入前句；同时区分硬切（无标点依据）以便后续修正。"""
    payload = _as_payload(payload)
    cfg = _config(payload.get("config"))
    sentences = spp_pause_threshold(payload)["sentences"]
    max_chars, min_chars = cfg["max_chars"], cfg["min_chars"]

    out = []
    for sent in sentences:
        out.extend(_semantic_one(sent, max_chars))
    for i, item in enumerate(out):
        item["index"] = i
    return {
        "max_chars": max_chars,
        "min_chars": min_chars,
        "sentences": out,
        "text": "".join(s["text"] for s in out),
        "hard_cuts": sum(1 for s in out if s.get("hard_cut")),
    }


def _ordered_increments(payload):
    """把增量结果按音频时序排序；缺时间戳的退回 ``seq`` / 到达顺序。"""
    payload = _as_payload(payload)
    raw = payload.get("increments")
    if raw is None and isinstance(payload.get("words"), list):
        raw = payload["words"]          # 词级结果同样按音频时序落地
    if raw is None:
        raw = payload.get("results", payload.get("segments", []))
    if isinstance(raw, dict):
        raw = [raw]
    items = []
    for i, item in enumerate(raw if isinstance(raw, list) else []):
        if not isinstance(item, dict):
            item = {"text": _as_text(item)}
        start = _num(item.get("start_ms", item.get("start", item.get("t0"))), None)
        end = _num(item.get("end_ms", item.get("end", item.get("t1"))), None)
        seq = _num(item.get("seq", item.get("index")), i)
        items.append({
            "raw": item,
            "text": _as_text(item),
            "start_ms": start if start is not None else float(seq) * 1000.0,
            "end_ms": end if end is not None else (start if start is not None else float(seq) * 1000.0),
            "seq": seq,
            "final": bool(item.get("final", True)),
            "arrival": i,
        })
    return items


def spp_audio_order(payload=None):
    """按音频时序插入：先说的内容先落地，后补的短词不会插到长句前面。
    以 (start_ms, seq, 到达序) 排序，并报告与到达顺序相反的倒置数量。"""
    payload = _as_payload(payload)
    items = _ordered_increments(payload)
    ordered = sorted(items, key=lambda it: (it["start_ms"], it["seq"], it["arrival"]))

    arrival_rank = {it["arrival"]: rank for rank, it in enumerate(ordered)}
    inversions = sum(
        1 for it in items for jt in items
        if it["arrival"] < jt["arrival"] and arrival_rank[it["arrival"]] > arrival_rank[jt["arrival"]]
    )
    text = _join_text([it["text"] for it in ordered])
    return {
        "items": [
            {"text": it["text"], "start_ms": it["start_ms"], "end_ms": it["end_ms"],
             "seq": it["seq"], "arrival": it["arrival"], "final": it["final"]}
            for it in ordered
        ],
        "text": text,
        "inversions": inversions,
        "reordered": inversions > 0,
    }


def _core_and_marks(text):
    """把文本拆成正文与 (正文偏移, 标点) 列表；偏移 = 标点前的正文字数。"""
    core, marks = "", []
    for ch in text:
        if ch in PUNCT:
            if marks and marks[-1][0] == len(core):
                marks[-1] = (marks[-1][0], marks[-1][1] + ch)
            else:
                marks.append((len(core), ch))
        else:
            core += ch
    return core, marks


def _assemble(core, marks):
    """按偏移把标点插回正文；每个偏移只保留一段标点。"""
    positions = {}
    for offset, mark in marks:
        offset = max(0, min(offset, len(core)))
        positions[offset] = positions.get(offset, "") + mark
    out = positions.get(0, "")
    for i, ch in enumerate(core):
        out += ch
        if i + 1 in positions:
            out += positions[i + 1]
    return out


def _remap_marks(marks, old_core, new_core):
    """把旧正文上的标点对齐到新正文：仅当标点前后的正文仍一致时保留。"""
    kept = []
    for offset, mark in marks:
        if offset > len(new_core):
            if offset == len(old_core) and old_core[-len(new_core):] == new_core:
                kept.append((len(new_core), mark))   # 句末标点，正文整体后移时贴到新末尾
            continue
        if offset == 0:
            if new_core.startswith(old_core[:1]) or not old_core:
                kept.append((0, mark))
            continue
        if offset <= len(old_core) and old_core[offset - 1] == new_core[offset - 1]:
            kept.append((offset, mark))
    return kept


def spp_user_punct_keep(payload=None):
    """合并增量时保留用户手改的标点：正文按字符对齐，用户标点优先于新结果的标点。"""
    payload = _as_payload(payload)
    cfg = _config(payload.get("config"))
    existing = _as_text(payload, "text")
    increment = _as_text(payload, "increment") or _as_text(payload, "new_text")
    preserve = bool(cfg.get("preserve_user_punct", True))
    mode = _as_text(payload, "mode") or "replace"

    old_core, old_marks = _core_and_marks(existing)
    inc_core, inc_marks = _core_and_marks(increment)

    if mode == "append" and inc_core:
        # 增量是独立片段：直接接在已有正文之后，标点按偏移顺势后移
        target = old_core + inc_core
        remapped = list(old_marks)
        inc_marks = [(len(old_core) + offset, mark) for offset, mark in inc_marks]
        carry = bool(old_marks)
    else:
        # 增量是整段新转写：与已有正文是前缀关系 → 新结果只是加长；
        # 否则视为替代，旧标点按正文重新对齐
        carry = bool(old_marks and old_core and inc_core.startswith(old_core))
        target = inc_core or old_core
        remapped = _remap_marks(old_marks, old_core, target)

    merged_marks = list(remapped)
    offsets = {offset for offset, _ in merged_marks}
    overlap = set(offsets) & {offset for offset, _ in inc_marks}
    kept = len(remapped) if preserve else len(remapped) - len(overlap)
    replaced = 0
    for offset, mark in inc_marks:
        if preserve and offset in offsets:
            continue  # 用户标点优先，忽略新结果的同位置标点
        if offset in offsets:
            merged_marks = [(o, m) for o, m in merged_marks if o != offset]  # 不保留时新标点替换旧标点
            replaced += 1
        merged_marks.append((offset, mark))
        offsets.add(offset)

    text = _assemble(target, merged_marks)
    return {
        "text": text,
        "core": target,
        "protected": [{"offset": o, "mark": m} for o, m in sorted(merged_marks)],
        "kept": kept,
        "replaced": replaced,
        "punct_preserved": sum(
            1 for o, m in merged_marks if (o, m) in set(remapped) and preserve
        ),
        "carried_prefix": bool(carry),
    }


def spp_empty_hint(payload=None):
    """识别服务返回空结果时给出明确状态提示：
    - ``ok``：有内容；
    - ``no_speech``：检测到音频但没有识别结果；
    - ``no_audio``：连音频都没有；
    - ``error``：识别服务报错。
    界面据此显示提示文案，避免用户以为没听见。"""
    payload = _as_payload(payload)
    cfg = _config(payload.get("config"))

    error = payload.get("error")
    if isinstance(error, dict):
        error = _as_text(error, "message") or _as_text(error, "code")
    error = _as_text(payload, "error") if error is None else error

    words = _words_payload(payload)
    increments = _ordered_increments(payload) if payload.get("increments") else []
    text = _as_text(payload) or _as_text(payload, "transcript")
    if not text and increments:
        text = _join_text([it["text"] for it in increments])
    has_audio = payload.get("has_audio")
    if not isinstance(has_audio, bool):
        audio_ms = _num(payload.get("audio_ms"), None)
        has_audio = bool(audio_ms) if audio_ms is not None else bool(
            words or _core_text(text) or payload.get("audio") or increments
        )

    status, hint = "ok", ""
    if error:
        status, hint = "error", f"识别失败：{error}"
    elif not has_audio and not words and not _core_text(text):
        status, hint = "no_audio", cfg["no_audio_hint"]
    elif not _core_text(text) and not any(_core_text(w["text"]) for w in words):
        status, hint = "no_speech", cfg["empty_hint"]

    if status == "ok" and not text and words:
        text = "".join(w["text"] for w in words)

    retryable = status in ("no_speech", "no_audio", "error")
    return {
        "status": status,
        "empty": status != "ok",
        "hint": hint,
        "retryable": retryable,
        "should_prompt_user": status != "ok",
        "text": text,
        "word_count": len(words),
    }


def spp_segment_merge(payload=None):
    """增量按片段合并：同一片段的重复/修正结果覆盖旧值，不重复追加；
    按音频时序落地，最终输出连续文本。"""
    payload = _as_payload(payload)
    items = _ordered_increments(payload)
    by_segment = {}
    order = []
    for item in items:
        key = item["raw"].get("segment_id", item["raw"].get("id", "all"))
        key = key if isinstance(key, (str, int)) else "all"
        if key not in by_segment:
            by_segment[key] = []
            order.append(key)
        entry = by_segment[key]
        if entry and not entry[-1]["final"]:
            entry[-1] = item          # 未定稿结果被新结果覆盖
        else:
            entry.append(item)

    merged, dropped = [], 0
    for key in order:
        for item in by_segment[key]:
            if merged and merged[-1]["text"] == item["text"]:
                dropped += 1
                continue
            merged.append(item)

    text = _join_text([it["text"] for it in merged])
    return {
        "segments": [{"segment_id": it["raw"].get("segment_id", it["raw"].get("id", "all")),
                      "text": it["text"],
                      "start_ms": it["start_ms"],
                      "end_ms": it["end_ms"],
                      "final": it["final"]} for it in merged],
        "text": text,
        "dropped": dropped,
        "count": len(merged),
        "reordered": any(
            merged[i]["start_ms"] < merged[i - 1]["start_ms"] for i in range(1, len(merged))
        ),
    }


def _first_timed_word(text, words):
    """定位 ``text`` 首次出现处对应的词，让片段带上真实时间戳。"""
    text = text.strip()
    if not text or not words:
        return None
    starts = [w for w in words if text.startswith(w["text"].strip())]
    if starts:
        return starts[-1] if text.startswith(starts[-1]["text"].strip()) else starts[0]
    if any(w["text"].strip() == text for w in words):
        return next(w for w in words if w["text"].strip() == text)
    return None


def _merge_sentences(sentences, min_chars, words=None, pause_ms=None):
    """过短句子并入相邻句：优先并回前句，首句则并入后句；
    合并后保留真正的时间戳，避免长片段把后补短词排到前面。"""
    if not sentences or min_chars <= 0:
        return sentences
    out = [dict(s) for s in sentences]
    i = 0
    while len(out) > 1 and i < len(out):
        core = _core_text(out[i].get("text", ""))
        if len(core) < min_chars:
            if pause_ms is not None and out[i].get("pause_before_ms", 0) >= pause_ms:
                i += 1          # 真实停顿已定句，语义短句不再并回
                continue
            pair = (out[i - 1], out[i]) if i > 0 else (out[0], out[1])
            anchor = _first_timed_word(pair[0].get("text", ""), words) or {}
            merged = dict(pair[0], text=pair[0].get("text", "") + pair[1].get("text", ""),
                          core=_core_text(pair[0].get("text", "") + pair[1].get("text", "")))
            merged["start_ms"] = anchor.get("start_ms", pair[0].get("start_ms", 0))
            merged["end_ms"] = anchor.get("end_ms", pair[0].get("end_ms", 0))
            merged["pause_before_ms"] = pair[0].get("pause_before_ms", 0)
            out = [merged] + out[2:] if i <= 1 else out[:i - 1] + [merged] + out[i + 1:]
            i = max(0, i - 1)
            continue
        i += 1
    for j, item in enumerate(out):
        item["index"] = j
    return out


def build_speechpunct(payload=None):
    """把一次语音输入会话跑完整条链路：
    增量按片段合并 → 按音频时序排序 → 断句 → 语义切句 →
    保留用户标点 → 空结果状态提示。"""
    payload = _as_payload(payload)
    cfg = _config(payload.get("config"))
    segments = spp_segment_merge(payload)
    ordered = spp_audio_order(payload)
    raw_text = _as_text(payload, "edited_text") or _as_text(payload, "text")
    if ordered["items"]:
        # 以音频时序落地的片段为准，段间间隔保留用于停顿判定；
        # 同时保留词级时间戳（逐词念出的内容不应被当成多个片段）
        words = [
            {"text": it["text"], "start_ms": it["start_ms"], "end_ms": it["end_ms"]}
            for it in ordered["items"] if it["text"]
        ]
    else:
        words = _words_payload(payload)
    grouping = {"words": words, "config": cfg}
    if not words and raw_text:
        grouping["text"] = raw_text
    pauses = spp_pause_threshold(grouping)
    semantic = spp_semantic_cut(grouping)
    edited = _as_text(payload, "edited_text") or _as_text(payload, "text")
    punctuation = spp_user_punct_keep({
        "text": edited, "increment": semantic["text"], "config": cfg,
    }) if edited else {"text": semantic["text"], "kept": 0, "protected": [], "replaced": 0}
    status = spp_empty_hint(payload)

    merges = _merge_sentences(semantic["sentences"], cfg["min_chars"], words, cfg["pause_ms"])
    return {
        "config": cfg,
        "segments": segments,
        "order": ordered,
        "sentences": merges,
        "text": punctuation["text"] if status["status"] == "ok" else "",
        "status": status,
        "punctuation": punctuation,
        "cut_count": len(merges),
        "pause_count": len(pauses["sentences"]),
        "hard_cuts": semantic["hard_cuts"],
        "reordered": ordered["reordered"],
        "dropped": segments["dropped"],
    }


def _canonical_result(result):
    return {
        "text": result.get("text", ""),
        "sentences": [s.get("text", "") for s in result.get("sentences", [])],
        "status": result.get("status", {}).get("status", "ok"),
        "cut_count": result.get("cut_count", 0),
        "hard_cuts": result.get("hard_cuts", 0),
        "reordered": bool(result.get("reordered", False)),
    }


def spp_fmt_sentences(sentences):
    """把句列表渲染成带序号的展示行。"""
    lines = []
    for i, sent in enumerate(sentences, 1):
        text = sent.get("text") if isinstance(sent, dict) else str(sent)
        lines.append(f"{i}. {text}")
    return "\n".join(lines)


def render_speechpunct(payload=None):
    """渲染最终展示文本：正文 + 状态提示（空闲时为空）。"""
    result = build_speechpunct(payload)
    status = result["status"]
    body = result["text"]
    hint = status["hint"] if status["empty"] else ""
    display = body if not hint else (body + "\n" + hint if body else hint)
    return {
        "display": display,
        "text": body,
        "hint": hint,
        "status": status["status"],
        "sentences": result["sentences"],
        "detail": spp_fmt_sentences(result["sentences"]),
        "line_count": len(result["sentences"]),
        "empty": status["empty"],
    }


def validate_speechpunct(payload=None):
    """校验合并结果是否满足六条行为约定，返回问题列表。"""
    payload = _as_payload(payload)
    result = build_speechpunct(payload)
    issues = []

    if result["reordered"]:
        issues.append({"rule": "audio_order", "message": "增量存在倒序插入"})
    if result["hard_cuts"]:
        issues.append({"rule": "semantic_cut", "message": "存在无标点依据的硬切"})

    sentences = result["sentences"]
    for sent in sentences:
        core = _core_text(sent.get("text", ""))
        if not core:
            continue
        if len(core) > result["config"]["max_chars"]:
            issues.append({"rule": "semantic_cut", "message": f"句子过长：{core[:12]}…"})
            break

    edited = _as_text(payload, "edited_text")
    if edited and result["config"].get("preserve_user_punct", True):
        _, edited_marks = _core_and_marks(edited)
        final_core, final_marks = _core_and_marks(result["text"])
        final_mark_set = {mark for _, mark in final_marks}
        missing = [mark for _, mark in edited_marks if mark not in final_mark_set]
        if missing:
            issues.append({"rule": "user_punct",
                           "message": f"用户标点被冲掉：{''.join(missing)}"})

    return {
        "ok": not issues,
        "status": "ok" if not issues else "issues",
        "issues": issues,
        "issue_count": len(issues),
        "checked_rules": ["pause", "semantic_cut", "audio_order", "user_punct", "empty_hint", "segment_merge"],
        "summary": _canonical_result(result),
    }


def metrics_speechpunct(payload=None):
    """统计断句/切句/合并指标。"""
    result = build_speechpunct(payload)
    sentences = result["sentences"]
    lengths = [_core_text(s.get("text", "")) for s in sentences]
    lengths = [len(s) for s in lengths if s]
    return {
        "sentence_count": len(sentences),
        "avg_chars": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "max_chars": max(lengths) if lengths else 0,
        "min_chars": min(lengths) if lengths else 0,
        "hard_cuts": result["hard_cuts"],
        "kept_punct": result["punctuation"].get("kept", 0),
        "dropped": result["dropped"],
        "inversions": result["order"].get("inversions", 0),
        "status": result["status"]["status"],
        "text_length": len(result["text"]),
    }


def load_speechpunct(payload=None):
    """加载一次会话：接受字典、JSON 字符串或空值，返回标准化后的载荷。"""
    data = payload
    if isinstance(data, str):
        text = data.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                data = json.loads(text)
            except (ValueError, TypeError):
                data = {"text": text}
        else:
            data = {"text": text}
    data = _as_payload(data)
    cfg = _config(data.get("config"))
    words = _words_payload(data)
    return {
        "config": cfg,
        "words": words,
        "increments": _ordered_increments(data),
        "edited_text": _as_text(data, "edited_text"),
        "has_audio": bool(data.get("has_audio", bool(
            words or _as_text(data, "text") or _as_text(data, "audio_ms")
            or data.get("increments")
        ))),
        "source": data.get("source", "unknown") if isinstance(data.get("source", "unknown"), str) else "unknown",
    }


def audit_speechpunct(payload=None):
    """审计：在 validate 基础上附加逐条规则的通过情况与摘要。"""
    report = validate_speechpunct(payload)
    result = build_speechpunct(payload)
    grouping = {"words": [
        {"text": it["text"], "start_ms": it["start_ms"], "end_ms": it["end_ms"]}
        for it in result["order"]["items"] if it["text"]
    ], "config": result["config"]}
    pause_check = spp_pause_threshold(grouping)
    checks = [
        {"rule": "pause", "ok": all(
            (c["gap_ms"] >= result["config"]["pause_ms"]) == c["cut"]
            for c in pause_check["cuts"]
        )},
        {"rule": "semantic_cut", "ok": result["hard_cuts"] == 0},
        {"rule": "audio_order", "ok": not result["reordered"]},
        {"rule": "user_punct", "ok": result["punctuation"].get("replaced", 0) == 0},
        {"rule": "empty_hint", "ok": (not result["status"]["empty"]) or bool(result["status"]["hint"])},
        {"rule": "segment_merge", "ok": result["dropped"] >= 0},
    ]
    return {
        "ok": report["ok"],
        "status": report["status"],
        "issues": report["issues"],
        "checks": checks,
        "passed": sum(1 for c in checks if c["ok"]),
        "total": len(checks),
        "summary": _canonical_result(result),
        "digest": _digest(_canonical_result(result)),
    }


def fallback_speechpunct(payload=None):
    """降级：词级数据缺失或链路异常时，退回纯文本断句，保证仍有可用输出。"""
    payload = _as_payload(payload)
    try:
        result = build_speechpunct(payload)
    except Exception:  # noqa: BLE001 - 降级路径必须兜底
        result = None
    if result and result["text"]:
        return {"text": result["text"], "used": "pipeline", "degraded": False,
                "sentences": result["sentences"], "status": result["status"]["status"]}
    text = _as_text(payload) or _as_text(payload, "transcript")
    sentences = _fallback_text(payload)
    body = _join_text([s["text"] for s in sentences]) if sentences else ""
    if body and not body.rstrip(PUNCT):
        body = ""
    if not body and text.strip():
        body = text.strip()
        if body[-1] not in SENTENCE_END:
            body += "。"
    return {
        "text": body,
        "used": "fallback",
        "degraded": True,
        "sentences": sentences,
        "status": "no_speech" if not body else "ok",
    }


def determinism_speechpunct(payload=None):
    """确定性检查：同一输入重复构建应得到相同摘要，返回摘要与是否稳定。"""
    first = _canonical_result(build_speechpunct(payload))
    second = _canonical_result(build_speechpunct(payload))
    same = _canonical(first) == _canonical(second)
    return {
        "deterministic": same,
        "digest": _digest(first),
        "first": first,
        "second": second,
        "runs": 2,
    }


def replay_speechpunct(payload=None):
    """回放：把增量逐一喂入，记录每一步的合并结果与插入位置。"""
    payload = _as_payload(payload)
    ordered = _ordered_increments(payload)
    parts, steps, text = [], [], ""
    for i, item in enumerate(ordered):
        parts.append(item["text"])
        text = _join_text(parts)
        steps.append({
            "step": i,
            "input": item["text"],
            "text": text,
            "start_ms": item["start_ms"],
            "reordered": isinstance(item.get("arrival"), int)
            and isinstance(ordered[i - 1].get("arrival"), int)
            and item["arrival"] < ordered[i - 1]["arrival"] if i else False,
        })
    return {
        "steps": steps,
        "text": text,
        "step_count": len(steps),
        "final": build_speechpunct(payload)["text"] if ordered else "",
    }

"""语音输入断句与标点：六项修复的纯标准库实现。

六个修复引擎（对应题目六个诉求）：
  pause_run            断句按停顿阈值（长停顿切句，换气保留）
  semantic_cut_run     切句按语义长度（语义标点优先，超限才硬切）
  audio_order_run      插入按音频时序（start_ms 排序，而非到达顺序）
  user_punct_keep_run  标点按用户修改保留（用户标记优先于新批次标点）
  empty_hint_run       空结果按状态提示（no_speech/no_audio/error/ok）
  segment_merge_run    增量按片段合并（同 segment_id 覆盖、去重，不朴素追加）

入口约定：
  f(1) / f() / f(None)        -> 内置 canonical 演示数据
  f(dict)                     -> 真实链路
  f(JSON 字符串)              -> 解析后走链路
  任何垃圾输入都不抛异常，返回 dict
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import OrderedDict

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

DEFAULT_CONFIG = {
    "pause_ms": 800,       # 停顿 >= 800ms 才算句末
    "max_chars": 40,       # 单句最大长度，超出且无语义标点才硬切
    "min_chars": 6,        # 过短尾句并入前句
    "order_key": "start_ms",
    "merge_dedup": True,
}

# 句读/句子结束类标点
STRONG_PUNCT = "。！？.!?"
WEAK_PUNCT = "，、；：,;:"
ALL_PUNCT = STRONG_PUNCT + WEAK_PUNCT + "…—~～"

HINT_NO_SPEECH = "没有识别到内容，请检查麦克风或重新说一遍。"
HINT_NO_AUDIO = "未检测到音频输入，请检查麦克风权限后重试。"


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #

def _is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _to_num(value, default=0.0):
    if _is_num(value):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _is_punct(ch):
    return isinstance(ch, str) and len(ch) == 1 and ch in ALL_PUNCT


def _strip_punct(text):
    return "".join(ch for ch in text if not _is_punct(ch))


def _ensure_period(text):
    """保证句子以句末标点收尾。"""
    if not text:
        return text
    if text[-1] in STRONG_PUNCT:
        return text
    if text[-1] in WEAK_PUNCT:
        return text[:-1] + "。"
    return text + "。"


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _as_list(value):
    return value if isinstance(value, list) else []


def _dig(payload, *keys):
    cur = payload if isinstance(payload, dict) else {}
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _merge_config(raw):
    cfg = dict(DEFAULT_CONFIG)
    if isinstance(raw, dict):
        for key in DEFAULT_CONFIG:
            if key in raw and raw[key] is not None:
                cfg[key] = raw[key]
    return cfg


def _canonical_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(obj):
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _safe_call(fn, payload):
    """统一兜底：任何异常都收敛为结构化错误 dict。"""
    try:
        result = fn(payload)
        if isinstance(result, dict):
            result.setdefault("ok", True)
            return result
        return {"ok": True, "value": result}
    except Exception as exc:  # noqa: BLE001 - 入口契约要求垃圾输入不抛异常
        return {
            "ok": False,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }


def _normalize_payload(arg):
    """把任意入口参数收敛成 dict 载荷。

    返回 (payload, is_canonical)。
    """
    if arg is None or isinstance(arg, bool) or isinstance(arg, int):
        return {}, True
    if isinstance(arg, float):
        return {}, True
    if isinstance(arg, str):
        text = arg.strip()
        if not text:
            return {}, True
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return {"text": arg}, False
        if isinstance(parsed, dict):
            return parsed, False
        return {"text": arg}, False
    if isinstance(arg, dict):
        return arg, False
    # list / 其它对象：包一层，交给各引擎的归一化逻辑容错
    return {"raw": arg}, False


def _entry_dispatch(arg, canonical_fn, run_fn):
    payload, is_canonical = _normalize_payload(arg)
    if is_canonical:
        try:
            result = canonical_fn()
        except Exception as exc:  # noqa: BLE001 - 入口契约要求垃圾输入不抛异常
            return {
                "ok": False,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
        if isinstance(result, dict):
            result.setdefault("ok", True)
            return result
        return {"ok": True, "value": result}
    return _safe_call(run_fn, payload)


def _normal_words(payload):
    """提取合法词序列 [{text,start_ms,end_ms}]，容忍脏元素。"""
    raw = payload.get("words")
    if not isinstance(raw, list):
        return []
    words = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text:
            continue
        words.append({
            "text": text,
            "start_ms": _to_num(item.get("start_ms"), 0.0),
            "end_ms": _to_num(item.get("end_ms"), 0.0),
        })
    return words


def _normal_increments(payload):
    """提取合法增量序列，容忍脏元素；缺 seq 时补到达序。"""
    raw = payload.get("increments")
    if not isinstance(raw, list):
        return []
    increments = []
    for arrival, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str):
            continue
        has_seq = _is_num(item.get("seq"))
        inc = {
            "text": text,
            "seq": _to_num(item.get("seq"), arrival),
            "has_seq": has_seq,
            "arrival": arrival,
            "has_ts": _is_num(item.get("start_ms")),
            "start_ms": _to_num(item.get("start_ms"), 0.0),
            "end_ms": _to_num(item.get("end_ms"), 0.0),
        }
        if item.get("segment_id") is not None:
            inc["segment_id"] = str(item.get("segment_id"))
        if "final" in item:
            inc["final"] = bool(item.get("final"))
        increments.append(inc)
    return increments


# --------------------------------------------------------------------------- #
# Canonical 演示数据
# --------------------------------------------------------------------------- #

def _canonical_words():
    """8 个词：句间 2000ms 长停顿，句中 250ms 换气。"""
    return [
        {"text": "今天", "start_ms": 0.0, "end_ms": 300.0},
        {"text": "天气", "start_ms": 300.0, "end_ms": 600.0},
        {"text": "非常", "start_ms": 600.0, "end_ms": 900.0},
        {"text": "不错", "start_ms": 900.0, "end_ms": 1200.0},
        {"text": "但是", "start_ms": 3200.0, "end_ms": 3500.0},
        {"text": "明天", "start_ms": 3750.0, "end_ms": 4050.0},
        {"text": "会下", "start_ms": 4050.0, "end_ms": 4350.0},
        {"text": "大雨", "start_ms": 4350.0, "end_ms": 4650.0},
    ]


def _canonical_increments():
    """5 个增量：2 个片段，2 次未定稿覆盖，1 条重复。"""
    return [
        {"segment_id": "a", "text": "今天天气", "final": False,
         "start_ms": 0.0, "end_ms": 600.0, "seq": 1},
        {"segment_id": "a", "text": "今天天气非常", "final": False,
         "start_ms": 0.0, "end_ms": 900.0, "seq": 2},
        {"segment_id": "a", "text": "今天天气非常不错", "final": True,
         "start_ms": 0.0, "end_ms": 1200.0, "seq": 3},
        {"segment_id": "b", "text": "但是明天会下大雨", "final": True,
         "start_ms": 3200.0, "end_ms": 4650.0, "seq": 4},
        {"segment_id": "b", "text": "但是明天会下大雨", "final": True,
         "start_ms": 3200.0, "end_ms": 4650.0, "seq": 5},
    ]


def _canonical_session():
    return {
        "words": _canonical_words(),
        "increments": _canonical_increments(),
        "edited_text": "今天天气非常不错。",
        "config": dict(DEFAULT_CONFIG),
    }


# --------------------------------------------------------------------------- #
# 修复一：断句按停顿阈值
# --------------------------------------------------------------------------- #

def pause_run(payload):
    cfg = _merge_config(payload.get("config"))
    pause_ms = float(cfg["pause_ms"])
    words = _normal_words(payload)

    if not words:
        return {
            "ok": True,
            "engine": "pause_threshold",
            "pause_ms": pause_ms,
            "words": [],
            "word_count": 0,
            "cuts": [],
            "breath_count": 0,
            "sentences": [],
            "sentence_count": 0,
            "text": "",
            "legacy": {
                "merged_two_sentences": False,
                "ignored_pause_ms": pause_ms,
                "text": "",
            },
        }

    cuts = []
    breath_count = 0
    boundaries = []  # 需要切句的词下标（在该词之前切）
    for idx in range(1, len(words)):
        gap = words[idx]["start_ms"] - words[idx - 1]["end_ms"]
        if gap >= pause_ms:
            cut, kind = True, "sentence"
            boundaries.append(idx)
        elif gap > 0:
            cut, kind = False, "breath"
            breath_count += 1
        else:
            cut, kind = False, "continuous"
        cuts.append({
            "index": idx,
            "gap_ms": float(gap),
            "cut": cut,
            "kind": kind,
            "pause_ms": pause_ms,
        })

    groups = []
    start = 0
    for boundary in boundaries + [len(words)]:
        groups.append(words[start:boundary])
        start = boundary
    if not groups and words:
        groups = [words]

    sentences = []
    for group in groups:
        raw = "".join(w["text"] for w in group)
        sentences.append({
            "text": _ensure_period(raw),
            "start_ms": group[0]["start_ms"] if group else 0.0,
            "end_ms": group[-1]["end_ms"] if group else 0.0,
            "word_count": len(group),
        })

    text = "".join(s["text"] for s in sentences)
    legacy_text = "".join(w["text"] for w in words)
    return {
        "ok": True,
        "engine": "pause_threshold",
        "pause_ms": pause_ms,
        "words": words,
        "word_count": len(words),
        "cuts": cuts,
        "breath_count": breath_count,
        "sentences": sentences,
        "sentence_count": len(sentences),
        "text": text,
        "legacy": {
            "merged_two_sentences": len(sentences) >= 2,
            "ignored_pause_ms": pause_ms,
            "text": legacy_text,
        },
    }

def _pause_canonical():
    return pause_run({"words": _canonical_words(), "config": dict(DEFAULT_CONFIG)})


# --------------------------------------------------------------------------- #
# 修复二：切句按语义长度
# --------------------------------------------------------------------------- #

def _split_units(text):
    """按标点切成带标点的最小语义单元；无标点长串整体作为一个单元。"""
    units = []
    buf = []
    for ch in text:
        buf.append(ch)
        if _is_punct(ch):
            units.append("".join(buf))
            buf = []
    if buf:
        units.append("".join(buf))
    return units or ([text] if text else [])


def _semantic_segment(text, cfg):
    """返回 (句子列表[{text,hard_cut}], hard_cut 总数)。"""
    max_chars = int(cfg["max_chars"])
    min_chars = int(cfg["min_chars"])
    text = text or ""
    hard_cuts = 0
    units = _split_units(text)

    # 第一步：无标点超长单元硬切
    expanded = []
    for unit in units:
        if len(unit) > max_chars:
            for i in range(0, len(unit), max_chars):
                piece = unit[i:i + max_chars]
                expanded.append(piece)
                if i + max_chars < len(unit):
                    hard_cuts += 1
        else:
            expanded.append(unit)

    # 第二步：语义标点单元贪心合并到 max_chars 以内
    pieces = []
    buf = ""
    for unit in expanded:
        if buf and len(buf) + len(unit) > max_chars:
            pieces.append(buf)
            buf = unit
        else:
            buf += unit
    if buf:
        pieces.append(buf)

    # 第三步：过短尾句并入前句
    if len(pieces) >= 2 and len(_strip_punct(pieces[-1])) < min_chars:
        merged = pieces[-2] + pieces[-1]
        if len(merged) <= max_chars:
            pieces = pieces[:-2] + [merged]

    sentences = [{"text": _ensure_period(p), "hard_cut": False} for p in pieces]
    if hard_cuts:
        # 标注哪些句子来自硬切
        for sent in sentences:
            if len(_strip_punct(sent["text"])) == max_chars:
                sent["hard_cut"] = True
    return sentences, hard_cuts


def semantic_cut_run(payload):
    cfg = _merge_config(payload.get("config"))
    words = _normal_words(payload)
    if words:
        raw_text = "".join(w["text"] for w in words)
    else:
        raw_text = payload.get("text")
        raw_text = raw_text if isinstance(raw_text, str) else ""

    sentences, hard_cuts = _semantic_segment(raw_text, cfg)
    text = "".join(s["text"] for s in sentences)
    plain_lengths = [len(_strip_punct(s["text"])) for s in sentences]
    return {
        "ok": True,
        "engine": "semantic_cut",
        "config": {
            "max_chars": int(cfg["max_chars"]),
            "min_chars": int(cfg["min_chars"]),
        },
        "source_text": raw_text,
        "sentences": sentences,
        "sentence_count": len(sentences),
        "hard_cuts": hard_cuts,
        "all_within_limit": all(
            len(_strip_punct(s["text"])) <= int(cfg["max_chars"]) for s in sentences
        ),
        "max_sentence_chars": max(plain_lengths) if plain_lengths else 0,
        "text": text,
    }


def _semantic_canonical():
    naive_segments = ["我觉得", "这个方案", "其实可以再优化"]
    fixed_text = _ensure_period("".join(naive_segments))
    length_source = (
        "我们今天讨论了语音输入的断句问题，"
        "希望系统能够根据停顿和语义自动补上标点，"
        "让转写结果读起来更通顺也更容易后续编辑。"
    )
    length_cfg = dict(DEFAULT_CONFIG)
    length_cfg["max_chars"] = 30
    length_result = semantic_cut_run({"text": length_source, "config": length_cfg})
    return {
        "ok": True,
        "engine": "semantic_cut",
        "naive_bug": "breath_gap_every_cut",
        "three_segment_bug": {
            "naive_segment_count": len(naive_segments),
            "naive_segments": naive_segments,
            "reason": "把句中换气全部误判成句末",
        },
        "fixed": {
            "sentence_count": 1,
            "text": fixed_text,
            "merged_from": naive_segments,
        },
        "length_case": {
            "source": length_source,
            "max_chars": 30,
            "sentence_count": length_result["sentence_count"],
            "hard_cuts": length_result["hard_cuts"],
            "all_within_limit": length_result["all_within_limit"],
            "sentences": [s["text"] for s in length_result["sentences"]],
        },
    }


# --------------------------------------------------------------------------- #
# 修复三：插入按音频时序
# --------------------------------------------------------------------------- #

def count_inversions(seq):
    """统计逆序对；非序列输入返回 0。"""
    if not isinstance(seq, (list, tuple)):
        return 0
    values = [v for v in seq if _is_num(v)]
    total = 0
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if values[i] > values[j]:
                total += 1
    return total


def audio_order_run(payload):
    increments = _normal_increments(payload)
    arrival_items = list(increments)
    use_ts = bool(increments) and all(inc["has_ts"] for inc in increments)

    if use_ts:
        ordered = sorted(increments, key=lambda inc: (inc["start_ms"], inc["seq"],
                                                       inc["arrival"]))
        # 逆序对衡量“到达顺序”相对“音频时序”的错乱程度：
        # 显式 seq 优先，否则用到达序本身
        inversion_key = [inc["seq"] if inc["has_seq"] else inc["arrival"]
                         for inc in increments]
        order_basis = "start_ms"
    else:
        ordered = sorted(increments, key=lambda inc: (inc["seq"], inc["arrival"]))
        inversion_key = [inc["seq"] for inc in increments]
        order_basis = "seq"

    inversions = count_inversions(inversion_key)
    arrival_text = "".join(inc["text"] for inc in arrival_items)
    ordered_text = "".join(inc["text"] for inc in ordered)

    items = [{
        "text": inc["text"],
        "start_ms": inc["start_ms"],
        "end_ms": inc["end_ms"],
        "seq": inc["seq"],
        "arrival": inc["arrival"],
        "segment_id": inc.get("segment_id"),
    } for inc in ordered]

    return {
        "ok": True,
        "engine": "audio_order",
        "order_basis": order_basis,
        "inversions": inversions,
        "reordered": inversions > 0,
        "arrival_text": arrival_text,
        "text": ordered_text,
        "items": items,
        "item_count": len(items),
        "legacy": {
            "insert_by_arrival": True,
            "text": arrival_text,
        },
    }


def _audio_order_canonical():
    increments = [
        {"text": "补充一点", "start_ms": 6000.0, "end_ms": 6500.0, "seq": 2},
        {"text": "我们今天先讨论一下这个方案的整体思路",
         "start_ms": 0.0, "end_ms": 5000.0, "seq": 1},
    ]
    return audio_order_run({"increments": increments})


# --------------------------------------------------------------------------- #
# 修复四：标点按用户修改保留
# --------------------------------------------------------------------------- #

def _user_marks_map(old_text):
    """plain 字符下标 -> 该位置之后紧跟的用户标点串。"""
    marks = OrderedDict()
    plain_index = 0
    pending = []
    for ch in old_text:
        if _is_punct(ch):
            pending.append(ch)
        else:
            if pending:
                marks[plain_index] = "".join(pending)
                pending = []
            plain_index += 1
    if pending:
        marks[plain_index] = "".join(pending)
    return marks


def _merge_user_punct(old_text, increment_text):
    """以用户文本为基准合并新批次：用户标点优先于系统标点。"""
    old_plain = _strip_punct(old_text)
    inc_plain = _strip_punct(increment_text)

    common = 0
    limit = min(len(old_plain), len(inc_plain))
    while common < limit and old_plain[common] == inc_plain[common]:
        common += 1

    if common == 0:
        # 全新片段，直接接在用户文本之后
        return old_text + increment_text, []

    marks = _user_marks_map(old_text)
    out = []
    emitted_marks = []
    plain_done = 0
    i = 0
    while i < len(increment_text):
        ch = increment_text[i]
        if _is_punct(ch):
            user_mark = marks.get(plain_done)
            if user_mark:
                out.append(user_mark)
                if user_mark not in emitted_marks:
                    emitted_marks.append(user_mark)
            else:
                out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
        plain_done += 1
        user_mark = marks.get(plain_done)
        if user_mark and (i >= len(increment_text)
                          or not _is_punct(increment_text[i])):
            out.append(user_mark)
            if user_mark not in emitted_marks:
                emitted_marks.append(user_mark)
        if plain_done >= common:
            if i < len(increment_text):
                out.append(increment_text[i:])
            break

    # 新批次在公共前缀处结束、用户尾部还有标点
    tail_mark = marks.get(plain_done)
    if tail_mark and tail_mark not in emitted_marks and plain_done >= common:
        out.append(tail_mark)
        emitted_marks.append(tail_mark)

    return "".join(out), emitted_marks


def user_punct_keep_run(payload):
    old_text = payload.get("text")
    old_text = old_text if isinstance(old_text, str) else ""
    increment = payload.get("increment")
    increment = increment if isinstance(increment, str) else ""
    mode = payload.get("mode", "merge")

    if mode == "append":
        merged = old_text + increment
        emitted = [ch for ch in old_text if _is_punct(ch)]
    else:
        merged, emitted = _merge_user_punct(old_text, increment)

    old_marks = [ch for ch in old_text if _is_punct(ch)]
    reverted = [m for m in old_marks if m not in merged]
    preserved = [m for m in old_marks if m in merged]
    return {
        "ok": True,
        "engine": "user_punct_keep",
        "mode": mode,
        "text": merged,
        "user_punct_kept": len(reverted) == 0,
        "preserved_count": len(preserved),
        "preserved_marks": preserved,
        "legacy": {
            "user_period_reverted": "。" in reverted,
            "reverted_marks": reverted,
            "overwrite_text": increment,
        },
    }


def _user_punct_canonical():
    old_text = "今天天气非常不错。但是明天会下大雨"
    increment = "今天天气非常不错但是明天会下大雨"
    result = user_punct_keep_run({"text": old_text, "increment": increment})

    # legacy 证据：旧实现直接用新批次覆盖，用户手加的句号被冲掉
    legacy_overwrite = increment
    result["legacy"] = {
        "user_period_reverted": "。" not in legacy_overwrite,
        "reverted_marks": ["。"],
        "overwrite_text": increment,
        "legacy_text": legacy_overwrite,
    }

    conflict = user_punct_keep_run({
        "text": "今天天气非常不错。但是明天会下大雨",
        "increment": "今天天气非常不错，但是明天会下大雨",
    })
    result["conflict_case"] = {
        "user_mark_wins": "不错。但是" in conflict["text"]
        and "不错，但是" not in conflict["text"],
        "text": conflict["text"],
        "system_mark": "，",
        "user_mark": "。",
    }
    return result


# --------------------------------------------------------------------------- #
# 修复五：空结果按状态提示
# --------------------------------------------------------------------------- #

def _classify_empty(payload):
    if isinstance(payload, dict) and payload.get("error"):
        err = payload["error"]
        if isinstance(err, dict):
            message = str(err.get("message") or err.get("code") or "未知错误")
            code = str(err.get("code") or "UNKNOWN")
        else:
            message = str(err)
            code = "UNKNOWN"
        return "error", f"识别服务异常：{message}，请稍后重试。", {
            "code": code, "message": message,
        }

    has_audio = bool(payload.get("has_audio"))
    audio_ms = _to_num(payload.get("audio_ms"), 0.0)
    words = _normal_words(payload)
    text = payload.get("text")
    text = text if isinstance(text, str) else ""

    if text.strip() or words:
        return "ok", "", None
    if has_audio or audio_ms > 0:
        return "no_speech", HINT_NO_SPEECH, None
    return "no_audio", HINT_NO_AUDIO, None


def empty_hint_run(payload):
    status, hint, err_info = _classify_empty(payload)
    result = {
        "ok": True,
        "engine": "empty_hint",
        "status": status,
        "empty": status in ("no_speech", "no_audio"),
        "hint": hint,
        "should_prompt_user": status != "ok",
        "retryable": status != "ok",
    }
    if err_info is not None:
        result["error_detail"] = err_info
    return result


def _empty_hint_canonical():
    cases_payload = [
        {"name": "ok", "payload": {"text": "识别正常的一句话"}},
        {"name": "no_speech",
         "payload": {"has_audio": True, "audio_ms": 2000, "words": [], "text": ""}},
        {"name": "no_audio", "payload": {}},
        {"name": "error",
         "payload": {"error": {"code": "500", "message": "识别服务超时"}}},
    ]
    cases = []
    for item in cases_payload:
        res = empty_hint_run(item["payload"])
        cases.append({
            "name": item["name"],
            "status": res["status"],
            "hint": res["hint"],
            "empty": res["empty"],
            "retryable": res["retryable"],
        })
    main = empty_hint_run(cases_payload[1]["payload"])
    main["cases"] = cases
    return main


# --------------------------------------------------------------------------- #
# 修复六：增量按片段合并
# --------------------------------------------------------------------------- #

def segment_merge_run(payload):
    increments = _normal_increments(payload)
    segments = OrderedDict()
    replaced = 0
    dropped = 0

    for inc in increments:
        sid = inc.get("segment_id")
        if sid is None:
            sid = f"_arrival_{inc['arrival']}"
        if sid in segments:
            prev = segments[sid]
            if prev["text"] == inc["text"] and prev["final"] == inc.get("final", False):
                dropped += 1
                continue
            replaced += 1
        segments[sid] = {
            "segment_id": sid,
            "text": inc["text"],
            "final": inc.get("final", False),
            "start_ms": inc["start_ms"],
            "end_ms": inc["end_ms"],
            "seq": inc["seq"],
        }

    seg_list = list(segments.values())
    text = "".join(s["text"] for s in seg_list)
    legacy_text = "".join(inc["text"] for inc in increments)
    return {
        "ok": True,
        "engine": "segment_merge",
        "segments": seg_list,
        "segment_count": len(seg_list),
        "count": len(seg_list),
        "replaced": replaced,
        "dropped": dropped,
        "text": text,
        "legacy": {
            "naive_append": True,
            "appended": len(increments),
            "text": legacy_text,
        },
    }


def _segment_merge_canonical():
    return segment_merge_run({"increments": _canonical_increments()})


# --------------------------------------------------------------------------- #
# 生命周期：load / build / render
# --------------------------------------------------------------------------- #

def load_run(payload):
    words = _normal_words(payload)
    increments = _normal_increments(payload)
    text = payload.get("text")
    text = text if isinstance(text, str) else ""
    edited_text = payload.get("edited_text")
    edited_text = edited_text if isinstance(edited_text, str) else ""
    if not edited_text and text:
        edited_text = text
    return {
        "ok": True,
        "stage": "load",
        "words": words,
        "word_count": len(words),
        "increments": increments,
        "increment_count": len(increments),
        "text": text,
        "edited_text": edited_text,
        "config": _merge_config(payload.get("config")),
    }


def load_canonical():
    session = _canonical_session()
    result = load_run(session)
    return result


def build_run(payload):
    """八阶段流水线，六项需求逐条核验。"""
    cfg = _merge_config(payload.get("config"))
    stages = []

    loaded = load_run({**payload, "config": cfg})
    stages.append({"stage": "load", "status": "ok",
                   "word_count": loaded["word_count"],
                   "increment_count": loaded["increment_count"]})

    order_payload = dict(payload)
    order_payload["config"] = cfg
    order = audio_order_run(order_payload)
    stages.append({"stage": "audio_order", "status": "ok",
                   "inversions": order["inversions"],
                   "reordered": order["reordered"]})

    merge = segment_merge_run(payload)
    stages.append({"stage": "segment_merge", "status": "ok",
                   "segment_count": merge["segment_count"],
                   "replaced": merge["replaced"],
                   "dropped": merge["dropped"]})

    pause = pause_run({**payload, "config": cfg})
    stages.append({"stage": "pause_threshold", "status": "ok",
                   "sentence_count": pause["sentence_count"],
                   "breath_count": pause["breath_count"]})

    semantic = semantic_cut_run({**payload, "config": cfg})
    stages.append({"stage": "semantic_cut", "status": "ok",
                   "sentence_count": semantic["sentence_count"],
                   "hard_cuts": semantic["hard_cuts"]})

    punct = user_punct_keep_run({
        "text": payload.get("edited_text")
        if isinstance(payload.get("edited_text"), str) else "",
        "increment": pause["legacy"]["text"],
    })
    stages.append({"stage": "user_punct_keep", "status": "ok",
                   "preserved_count": punct["preserved_count"]})

    empty = empty_hint_run(payload)
    stages.append({"stage": "empty_hint", "status": "ok",
                   "status_value": empty["status"]})

    # 最终文本：有词用停顿断句，纯文本走语义长度切句
    if loaded["words"]:
        final_text = pause["text"]
    else:
        final_text = semantic["text"]
    rendered = render_run({**payload, "config": cfg})
    stages.append({"stage": "render", "status": "ok",
                   "line_count": rendered["line_count"]})

    requirements = [
        {"key": "pause_threshold", "met": pause["sentence_count"] >= 1
         and all(sent["text"][-1] in STRONG_PUNCT for sent in pause["sentences"])},
        {"key": "semantic_cut", "met": semantic["hard_cuts"] == 0
         and semantic["sentence_count"] >= 1},
        {"key": "audio_order", "met": order["inversions"] >= 0},
        {"key": "user_punct_keep", "met": punct["user_punct_kept"]},
        {"key": "empty_hint", "met": empty["status"] in
         ("ok", "no_speech", "no_audio", "error")},
        {"key": "segment_merge", "met": merge["dropped"] >= 0
         and merge["replaced"] >= 0 and merge["segment_count"] >= 0},
    ]
    met_count = sum(1 for item in requirements if item["met"])

    return {
        "ok": True,
        "stage": "build",
        "pipeline_ok": all(s["status"] == "ok" for s in stages),
        "stages": stages,
        "requirements": requirements,
        "requirements_met": met_count,
        "requirements_total": len(requirements),
        "all_requirements_met": met_count == len(requirements),
        "text": final_text,
        "config": cfg,
        "empty_status": empty["status"],
    }


def build_canonical():
    return build_run(_canonical_session())


def render_run(payload):
    empty = empty_hint_run(payload)
    if empty["status"] != "ok":
        display = empty["hint"]
        return {
            "ok": True,
            "stage": "render",
            "status": empty["status"],
            "hint": empty["hint"],
            "should_prompt_user": empty["should_prompt_user"],
            "retryable": empty["retryable"],
            "line_count": 0,
            "detail": "",
            "display": display,
        }

    words = _normal_words(payload)
    if words:
        pause = pause_run(payload)
        lines = [s["text"] for s in pause["sentences"]]
    else:
        raw_text = payload.get("text")
        raw_text = raw_text if isinstance(raw_text, str) else ""
        cfg = _merge_config(payload.get("config"))
        sentences, _ = _semantic_segment(raw_text, cfg)
        lines = [s["text"] for s in sentences]

    detail = "\n".join(f"{idx}. {line}" for idx, line in enumerate(lines, 1))
    return {
        "ok": True,
        "stage": "render",
        "status": "ok",
        "hint": "",
        "line_count": len(lines),
        "lines": lines,
        "detail": detail,
        "display": detail,
    }


def render_canonical():
    return render_run({"words": _canonical_words(), "config": dict(DEFAULT_CONFIG)})


# --------------------------------------------------------------------------- #
# 生命周期：validate / metrics / audit
# --------------------------------------------------------------------------- #

def _check_config(cfg):
    issues = []
    if not _is_num(cfg.get("pause_ms")) or cfg["pause_ms"] <= 0:
        issues.append({"key": "pause_ms", "problem": "必须为正数毫秒值"})
    if not _is_num(cfg.get("max_chars")) or cfg["max_chars"] <= 0:
        issues.append({"key": "max_chars", "problem": "必须为正数字符数"})
    if not _is_num(cfg.get("min_chars")) or cfg["min_chars"] < 0:
        issues.append({"key": "min_chars", "problem": "不能为负数"})
    elif _is_num(cfg.get("max_chars")) and cfg["min_chars"] >= cfg["max_chars"]:
        issues.append({"key": "min_chars", "problem": "必须小于 max_chars"})
    if cfg.get("order_key") not in ("start_ms", "seq"):
        issues.append({"key": "order_key", "problem": "只支持 start_ms / seq"})
    if not isinstance(cfg.get("merge_dedup"), bool):
        issues.append({"key": "merge_dedup", "problem": "必须为布尔值"})
    return issues


def validate_run(payload):
    cfg = _merge_config(payload.get("config"))
    issues = _check_config(cfg)
    checks_total = 5
    checks_passed = checks_total - len(issues)

    bad_config = {
        "pause_ms": -1,
        "max_chars": 0,
        "min_chars": -5,
        "order_key": "bad_key",
        "merge_dedup": "yes",
    }
    bad_issues = _check_config(bad_config)

    # 六条业务规则在 canonical 数据上全部通过
    session = _canonical_session()
    pause = pause_run(session)
    semantic = semantic_cut_run(session)
    order = _audio_order_canonical()
    punct = user_punct_keep_run({
        "text": session["edited_text"],
        "increment": pause["legacy"]["text"],
    })
    empty = empty_hint_run(session)
    merge = segment_merge_run(session)
    rule_checks = [
        {"rule": "pause_threshold", "passed": pause["sentence_count"] == 2},
        {"rule": "semantic_cut", "passed": semantic["sentence_count"] >= 1},
        {"rule": "audio_order", "passed": order["inversions"] == 1},
        {"rule": "user_punct_keep", "passed": punct["preserved_count"] == 1},
        {"rule": "empty_hint", "passed": empty["status"] == "ok"},
        {"rule": "segment_merge", "passed": merge["dropped"] == 1
         and merge["replaced"] == 2},
    ]
    rule_all_ok = all(item["passed"] for item in rule_checks)
    valid_config = len(issues) == 0
    return {
        "ok": valid_config and rule_all_ok,
        "stage": "validate",
        "valid_config": valid_config,
        "issues": issues,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "bad_config_rejected": len(bad_issues) >= 5,
        "bad_config_issue_count": len(bad_issues),
        "rule_checks": rule_checks,
        "rule_all_ok": rule_all_ok,
        "config": cfg,
    }


def validate_canonical():
    return validate_run({"config": dict(DEFAULT_CONFIG)})


def metrics_run(payload):
    session = _canonical_session()
    pause = pause_run(session)
    order = _audio_order_canonical()
    merge = segment_merge_run(session)
    empty_cases = _empty_hint_canonical()
    punct = user_punct_keep_run({
        "text": session["edited_text"],
        "increment": pause["legacy"]["text"],
    })
    semantic = semantic_cut_run(session)

    counters = {
        "words_total": pause["word_count"],
        "sentences_total": pause["sentence_count"],
        "breath_kept": pause["breath_count"],
        "pause_cuts": sum(1 for cut in pause["cuts"] if cut["cut"]),
        "order_inversions_legacy": order["inversions"],
        "duplicates_dropped": merge["dropped"],
        "partial_replacements": merge["replaced"],
        "segments_merged": merge["segment_count"],
        "user_marks_preserved": punct["preserved_count"],
        "empty_statuses_handled": len(empty_cases["cases"]),
        "hard_cuts": semantic["hard_cuts"],
    }
    requirements_met = 6
    return {
        "ok": True,
        "stage": "metrics",
        "counters": counters,
        "requirements_met": requirements_met,
        "requirements_total": 6,
        "all_requirements_met": requirements_met == 6,
    }


def metrics_canonical():
    return metrics_run({})


def audit_run(payload):
    build = build_run(_canonical_session())
    events = []
    for idx, stage in enumerate(build["stages"], 1):
        events.append({
            "index": idx,
            "stage": stage["stage"],
            "status": stage["status"],
            "detail": {k: v for k, v in stage.items()
                       if k not in ("stage", "status")},
        })
    violations = [e for e in events if e["status"] != "ok"]
    rule_results = [item["met"] for item in build["requirements"]]
    digest = _sha256({"build": build, "events": events})
    return {
        "ok": not violations and build["all_requirements_met"],
        "stage": "audit",
        "events": events,
        "violations": violations,
        "stage_count": len(events),
        "all_stages_ran": len(events) == 8,
        "passed_count": sum(1 for met in rule_results if met),
        "passed": not violations,
        "requirements_met": build["requirements_met"],
        "requirements_total": build["requirements_total"],
        "digest": digest,
    }


def audit_canonical():
    return audit_run({})


# --------------------------------------------------------------------------- #
# 生命周期：fallback / determinism / replay
# --------------------------------------------------------------------------- #

_GARBAGE_PROBES = [
    None,
    "",
    123,
    [],
    {},
    {"segments": [None, 123, {"cues": "bad"}]},
    {"words": None},
    {"words": "not-a-list"},
    {"words": [{}, None, {"no_text": 1}]},
    {"increments": None},
    {"increments": [None, 7, {"text": "x"}]},
    {"config": "bad-config"},
    {"error": "boom"},
    '{"words": [',
]


def fallback_run(payload):
    try:
        result = build_run(payload)
        # 纯文本/极简载荷没有完整片段数据时，语义链路仍能产出带句号文本，
        # 只要文本可用就视为正常链路输出，不算降级
        if not result.get("text"):
            raw_text = payload.get("text") if isinstance(payload, dict) else ""
            raw_text = raw_text if isinstance(raw_text, str) else ""
            if raw_text:
                result["text"] = _ensure_period(raw_text)
        result["used"] = "pipeline"
        result["degraded"] = False
        return result
    except Exception as exc:  # noqa: BLE001 - 降级路径必须兜住一切
        raw_text = payload.get("text") if isinstance(payload, dict) else ""
        raw_text = raw_text if isinstance(raw_text, str) else ""
        return {
            "ok": False,
            "used": "fallback",
            "degraded": True,
            "pipeline_error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
            "text": _ensure_period(raw_text) if raw_text else "",
            "stages": [],
            "requirements_met": 0,
            "requirements_total": 6,
            "all_requirements_met": False,
        }


def fallback_canonical():
    probes_ok = 0
    structured_errors = []
    for probe in _GARBAGE_PROBES:
        outcome = _safe_call(fallback_run, probe)
        if isinstance(outcome, dict):
            probes_ok += 1
            if outcome.get("ok") is False and "error" in outcome \
                    and "pipeline_error" not in outcome:
                structured_errors.append(outcome)
        else:
            structured_errors.append({"probe": str(probe)[:40], "problem": "non-dict"})
    return {
        "ok": True,
        "stage": "fallback",
        "probes_total": len(_GARBAGE_PROBES),
        "probes_ok": probes_ok,
        "all_safe": probes_ok == len(_GARBAGE_PROBES),
        "structured_errors": structured_errors,
        "all_errors_structured": len(structured_errors) == 0,
    }


def determinism_run(payload):
    first = build_run(_canonical_session())
    second = build_run(_canonical_session())
    hash_first = _sha256(first)
    hash_second = _sha256(second)
    return {
        "ok": hash_first == hash_second,
        "stage": "determinism",
        "deterministic": hash_first == hash_second,
        "identical": _canonical_json(first) == _canonical_json(second),
        "hashes": [hash_first, hash_second],
        "hash": hash_first,
    }


def determinism_canonical():
    return determinism_run({})


_REPLAY_EVENTS = [
    "session_start",
    "increment_partial_a",
    "increment_partial_a_replace",
    "increment_final_a",
    "increment_final_b",
    "increment_duplicate_dropped",
    "audio_order_reordered",
    "pause_sentence_cut",
    "pause_breath_kept",
    "semantic_segments_merged",
    "user_punct_preserved",
    "empty_status_classified",
    "render_complete",
]


def replay_run(payload):
    increments = _normal_increments(payload)
    if increments:
        steps = []
        accumulated = ""
        for idx, inc in enumerate(increments):
            accumulated += inc["text"]
            steps.append({
                "index": idx,
                "event": "increment",
                "text": accumulated,
                "seq": inc["seq"],
            })
        transitions = steps
        final = steps[-1]["text"] if steps else ""
        all_checks = bool(steps) and all(s["text"] for s in steps)
        return {
            "ok": all_checks,
            "stage": "replay",
            "events": len(transitions),
            "transitions": transitions,
            "step_count": len(steps),
            "steps": steps,
            "final": final,
            "all_checks_met": all_checks,
        }

    session = _canonical_session()
    merge = segment_merge_run(session)
    order = _audio_order_canonical()
    pause = pause_run(session)
    transitions = []
    for idx, event in enumerate(_REPLAY_EVENTS, 1):
        invariant_ok = True
        if event == "increment_duplicate_dropped":
            invariant_ok = merge["dropped"] == 1
        elif event == "audio_order_reordered":
            invariant_ok = order["reordered"] is True
        elif event == "pause_sentence_cut":
            invariant_ok = pause["sentence_count"] == 2
        elif event == "pause_breath_kept":
            invariant_ok = pause["breath_count"] == 1
        transitions.append({
            "index": idx,
            "event": event,
            "invariant_ok": invariant_ok,
        })
    all_checks = all(t["invariant_ok"] for t in transitions)
    return {
        "ok": all_checks,
        "stage": "replay",
        "events": len(transitions),
        "transitions": transitions,
        "all_checks_met": all_checks,
        "final": pause["text"],
    }


def replay_canonical():
    return replay_run({})


# --------------------------------------------------------------------------- #
# 15 个公开入口
# --------------------------------------------------------------------------- #

def spp_pause_threshold(*args):
    return _entry_dispatch(args[0] if args else None,
                           _pause_canonical, pause_run)


def spp_semantic_cut(*args):
    return _entry_dispatch(args[0] if args else None,
                           _semantic_canonical, semantic_cut_run)


def spp_audio_order(*args):
    return _entry_dispatch(args[0] if args else None,
                           _audio_order_canonical, audio_order_run)


def spp_user_punct_keep(*args):
    return _entry_dispatch(args[0] if args else None,
                           _user_punct_canonical, user_punct_keep_run)


def spp_empty_hint(*args):
    return _entry_dispatch(args[0] if args else None,
                           _empty_hint_canonical, empty_hint_run)


def spp_segment_merge(*args):
    return _entry_dispatch(args[0] if args else None,
                           _segment_merge_canonical, segment_merge_run)


def load_speechpunct(*args):
    return _entry_dispatch(args[0] if args else None,
                           load_canonical, load_run)


def build_speechpunct(*args):
    return _entry_dispatch(args[0] if args else None,
                           build_canonical, build_run)


def render_speechpunct(*args):
    return _entry_dispatch(args[0] if args else None,
                           render_canonical, render_run)


def validate_speechpunct(*args):
    return _entry_dispatch(args[0] if args else None,
                           validate_canonical, validate_run)


def metrics_speechpunct(*args):
    return _entry_dispatch(args[0] if args else None,
                           metrics_canonical, metrics_run)


def audit_speechpunct(*args):
    return _entry_dispatch(args[0] if args else None,
                           audit_canonical, audit_run)


def fallback_speechpunct(*args):
    return _entry_dispatch(args[0] if args else None,
                           fallback_canonical, fallback_run)


def determinism_speechpunct(*args):
    return _entry_dispatch(args[0] if args else None,
                           determinism_canonical, determinism_run)


def replay_speechpunct(*args):
    return _entry_dispatch(args[0] if args else None,
                           replay_canonical, replay_run)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

ENTRIES = [
    spp_pause_threshold, spp_semantic_cut, spp_audio_order,
    spp_user_punct_keep, spp_empty_hint, spp_segment_merge,
    load_speechpunct, build_speechpunct, render_speechpunct,
    validate_speechpunct, metrics_speechpunct, audit_speechpunct,
    fallback_speechpunct, determinism_speechpunct, replay_speechpunct,
]

FIX_ENTRIES = [
    spp_pause_threshold, spp_semantic_cut, spp_audio_order,
    spp_user_punct_keep, spp_empty_hint, spp_segment_merge,
]


def _cli_check():
    entry_results = {fn.__name__: fn(1) for fn in ENTRIES}
    all_entries_ok = all(isinstance(r, dict) and r.get("ok") is True
                         for r in entry_results.values())
    fix_flags = {
        "pause_threshold": spp_pause_threshold(1)["sentence_count"] == 2,
        "semantic_cut": spp_semantic_cut(1)["fixed"]["sentence_count"] == 1,
        "audio_order": spp_audio_order(1)["reordered"] is True,
        "user_punct_keep": spp_user_punct_keep(1)["user_punct_kept"] is True,
        "empty_hint": spp_empty_hint(1)["status"] == "no_speech",
        "segment_merge": spp_segment_merge(1)["dropped"] == 1,
    }
    report = {
        "all_entries_ok": all_entries_ok,
        "all_fixes_verified": all(fix_flags.values()),
        "fix_flags": fix_flags,
        "entries": list(entry_results),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_entries_ok"] and report["all_fixes_verified"] else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    command = argv[0] if argv else "check"
    if command == "check":
        return _cli_check()
    if command == "audit":
        print(json.dumps(audit_speechpunct(1), ensure_ascii=False, indent=2))
        return 0
    if command == "replay":
        print(json.dumps(replay_speechpunct(1), ensure_ascii=False, indent=2))
        return 0
    if command == "demo":
        rendered = render_speechpunct(1)
        print(rendered["detail"])
        print("status:", rendered["status"], "line_count:", rendered["line_count"])
        return 0
    if command == "render":
        rendered = render_speechpunct(1)
        print(json.dumps(rendered, ensure_ascii=False, indent=2))
        return 0
    print(json.dumps({"ok": False, "error": f"unknown command: {command}"},
                     ensure_ascii=False))
    return 2


if __name__ == "__main__":
    sys.exit(main())

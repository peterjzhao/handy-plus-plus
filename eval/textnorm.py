"""Text helpers for the strict checks: numbers, terms, spoken corrections,
fillers and script. Standard library only; English and Mandarin.

Every function here is deterministic. None of them sees a language model.
"""

import re
import unicodedata
from decimal import Decimal

CJK_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z']*")


def is_cjk(ch):
    return bool(CJK_RE.match(ch))


def cjk_count(text):
    return len(CJK_RE.findall(text or ""))


def latin_words(text):
    return LATIN_WORD_RE.findall(text or "")


def size(text):
    """Length in word equivalents: Latin words plus CJK characters."""
    text = text or ""
    return len(latin_words(text)) + cjk_count(text) + len(re.findall(r"\d+", text))


def is_blank(text):
    return text is None or not str(text).strip()


def compact(text):
    """Lowercase, no punctuation, no whitespace: for 'unchanged' comparisons."""
    out = []
    for ch in unicodedata.normalize("NFKC", text or "").lower():
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("Z") or ch.isspace() or cat.startswith("S"):
            continue
        out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------
# Spoken corrections ("Thursday at three, actually Friday")
# ---------------------------------------------------------------------------

_BOUNDARY = r"[,;.!?—–:，。；！？、\n]"
# A marker counts only right after a clause boundary, so "I actually think"
# is not a correction but "three, actually Friday" is.
_EN_MARKERS = (
    r"actually|no wait|wait no|wait,? no|no no|no(?=\s*,)|no(?=\s+(?:make|i mean|sorry|actually))"
    r"|sorry|i mean|i meant|scratch that|or rather|rather|make that|correction|not that"
)
_EN_MARKER_RE = re.compile(r"(?:^|" + _BOUNDARY + r")\s*(?:" + _EN_MARKERS + r")\b", re.I)
_ZH_MARKER_RE = re.compile(r"(?:^|" + _BOUNDARY + r")\s*(?:哦不对|不对|不不|说错了|我是说|我的意思是|噢不对|啊不对)")
_BOUNDARY_RE = re.compile(_BOUNDARY)


def retracted_spans(text):
    """Character spans of what a spoken correction takes back.

    The span runs from the clause boundary before the marker's own boundary
    up to the marker: in "let's do Thursday at three, actually Friday" it is
    "let's do Thursday at three". Heuristic; see README.
    """
    text = text or ""
    spans = []
    for rx in (_EN_MARKER_RE, _ZH_MARKER_RE):
        for m in rx.finditer(text):
            end = m.start()
            # m.start() sits on the boundary character before the marker.
            if end <= 0:
                continue
            start = 0
            for b in _BOUNDARY_RE.finditer(text, 0, end):
                start = b.end()
            if start < end:
                spans.append((start, end))
    return sorted(spans)


def in_spans(pos, spans):
    return any(a <= pos < b for a, b in spans)


def has_correction(text):
    return bool(retracted_spans(text))


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9,
}
TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
SCALES = {"thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}
MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "jan", "feb", "mar", "apr",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}
ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
    "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
    "twentieth": 20, "thirtieth": 30,
}
# The spelled word "one" said on its own is not required in the output: it is
# usually a pronoun or determiner ("the clipboard one", "one thing", "one more
# question"). It is required only right before a unit, where it is a quantity
# ("one second", "one percent", "one dollar"), or as part of a longer number
# ("one hundred", "one point five", "one thirty"). A digit 1 is always required.
ONE_UNITS = {
    "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days",
    "week", "weeks", "month", "months", "year", "years",
    "percent", "dollar", "dollars", "euro", "euros", "pound", "pounds", "cent",
    "cents", "gb", "mb", "kb", "tb", "gig", "gigs", "db", "ms", "millisecond",
    "milliseconds", "o'clock", "am", "pm", "a.m.", "p.m.",
}
# A single letter right before a number makes an identifier ("Q three" = Q3).
# "a" and "i" are words, not letters, here.
_LETTER_NOT_PREFIX = {"a", "i"}
_DOLLARS = {"dollar", "dollars", "buck", "bucks"}
_CENTS = {"cent", "cents"}

_NUMWORD = set(UNITS) | set(TEENS) | set(TENS) | set(SCALES) | {"hundred", "dozen"}

_TIME_DIGIT_RE = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])(?:\s*([ap])\.?\s?m\b\.?)?", re.I)
_DIGIT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(st|nd|rd|th)?(?:\s*([ap])\.?\s?m\b\.?)?",
    re.I,
)
# An identifier: starts with a letter and has a digit in it (H100, Q4, Qwen3-ASR, v2).
_IDENT_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z_\-]*\d[\w\-]*(?:\.\d+[\w\-]*)*")
_WORD_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*(?:\.(?=\s|$))?")


def scaled(v, scale):
    """v * scale without float noise (2.3 billion is 2300000000, not 2299999999.9...)."""
    r = Decimal(str(v)) * Decimal(scale)
    return int(r) if r == r.to_integral_value() else float(r)


def fmt_num(v):
    if isinstance(v, float):
        if v.is_integer():
            return "N:%d" % int(v)
        return "N:" + ("%.6f" % v).rstrip("0").rstrip(".")
    return "N:%d" % v


def time_vals(h, m, pm=None):
    """Equivalent canonical values for a time h:m (any one will do). Whole
    hours are plain numbers."""
    vals = set()
    hs = {h}
    if pm is True and h < 12:
        hs.add(h + 12)
    if h > 12:
        hs.add(h - 12)
    if h == 12 or h == 0:
        hs.add(12)
    for hh in hs:
        if m == 0:
            vals.add(fmt_num(hh))
        else:
            vals.add("T:%d:%02d" % (hh, m))
    return vals


def time_alts(h, m, pm=None):
    """Alternative readings for a time: each equivalent value on its own."""
    return [{v} for v in sorted(time_vals(h, m, pm))]


class Req(object):
    """One number said: a set of alternative readings, each a set of values.
    It is present in an output if every value of some reading is."""

    __slots__ = ("start", "end", "alts", "kind", "weak")

    def __init__(self, start, end, alts, kind="number", weak=False):
        self.start, self.end, self.alts, self.kind, self.weak = start, end, alts, kind, weak

    def values(self):
        out = set()
        for a in self.alts:
            out |= a
        return out

    def primary(self):
        return self.alts[0] if self.alts else set()

    def satisfied_by(self, values):
        return any(a <= values for a in self.alts)

    def __repr__(self):
        return "Req(%d,%d,%r,%s)" % (self.start, self.end, self.alts, self.kind)


def _mask(text, spans):
    chars = list(text)
    for a, b in spans:
        for i in range(a, b):
            chars[i] = " "
    return "".join(chars)


def _english_word_numbers(text, said):
    """Spelled-out English numbers, including times ("three thirty") and
    years ("twenty twenty six")."""
    words = [(m.group(0).lower().rstrip("."), m.start(), m.end()) for m in _WORD_RE.finditer(text)]
    # split hyphenated number words ("thirty-five")
    toks = []
    for w, s, e in words:
        if "-" in w and all(p in _NUMWORD for p in w.split("-")):
            pos = s
            for p in w.split("-"):
                toks.append((p, pos, pos + len(p)))
                pos += len(p) + 1
        else:
            toks.append((w, s, e))

    groups = []  # dicts: value, start, end, words(list of idx), kind
    i = 0
    n = len(toks)

    def word(k):
        return toks[k][0] if 0 <= k < n else ""

    while i < n:
        w = word(i)
        a_start = None
        if w in ("a", "an") and word(i + 1) in ("hundred", "thousand", "million", "billion", "dozen"):
            a_start = i
            i += 1
            w = word(i)
        if w not in _NUMWORD:
            i += 1
            continue
        start_idx = a_start if a_start is not None else i
        total, small, last, value_words = 0, None, None, []
        j = i
        while j < n:
            w = word(j)
            # only whitespace between number words
            if j > i and text[toks[j - 1][2]:toks[j][1]].strip(" \t-") != "":
                break
            if w in UNITS or w in TEENS:
                v = UNITS.get(w, TEENS.get(w))
                if small is None:
                    small = v
                elif last == "tens" and w in UNITS and v > 0 and small % 10 == 0:
                    small += v
                elif last == "hundred" and small % 100 == 0:
                    small += v
                else:
                    break
                last = "unit" if w in UNITS else "teen"
            elif w in TENS:
                v = TENS[w]
                if small is None:
                    small = v
                elif last == "hundred" and small % 100 == 0:
                    small += v
                else:
                    break
                last = "tens"
            elif w == "hundred":
                small = (small if small is not None else 1) * 100
                last = "hundred"
            elif w == "dozen":
                small = (small if small is not None else 1) * 12
                last = "dozen"
            elif w in SCALES:
                total += (small if small is not None else 1) * SCALES[w]
                small = None
                last = "scale"
            elif w == "and" and last in ("hundred", "scale") and word(j + 1) in _NUMWORD:
                pass
            else:
                break
            value_words.append(j)
            j += 1
        value = total + (small or 0)
        end_idx = j - 1
        kind = "number"
        alts_extra = []
        # decimals: "one point five"
        if word(j) == "point" and word(j + 1) in UNITS:
            digits = ""
            k = j + 1
            while word(k) in UNITS:
                digits += str(UNITS[word(k)])
                k += 1
            value = float("%d.%s" % (value, digits))
            end_idx = k - 1
            j = k
            # "two point three billion"
            if word(j) in SCALES and text[toks[j - 1][2]:toks[j][1]].strip() == "":
                value = scaled(value, SCALES[word(j)])
                end_idx = j
                j += 1
        # "two and a half"
        elif word(j) == "and" and word(j + 1) == "a" and word(j + 2) == "half":
            value = value + 0.5
            end_idx = j + 2
            j = j + 3
            if word(j) in SCALES:
                value = scaled(value, SCALES[word(j)])
                end_idx = j
                j += 1
        # "three o'clock"
        elif word(j) == "o'clock":
            kind = "hour"
            end_idx = j
            j += 1
        # "nine oh five"
        elif word(j) == "oh" and word(j + 1) in UNITS and isinstance(value, int) and 1 <= value <= 12:
            kind = "time"
            alts_extra = time_alts(value, UNITS[word(j + 1)])
            end_idx = j + 1
            j += 2
        pm = None
        if word(j) in ("pm", "p.m") or (word(j) == "p" and word(j + 1) == "m"):
            pm = True
        groups.append({
            "value": value, "start": toks[start_idx][1], "end": toks[end_idx][2],
            "first": start_idx, "last": end_idx, "kind": kind, "pm": pm,
            "time_alts": alts_extra, "nwords": end_idx - start_idx + 1,
        })
        i = max(j, i + 1)

    # Pair adjacent groups into times / years: "three thirty", "twenty twenty six".
    reqs = []
    k = 0
    while k < len(groups):
        g = groups[k]
        nxt = groups[k + 1] if k + 1 < len(groups) else None
        v = g["value"]
        prev = word(g["first"] - 1)
        # "Q three" is Q3 (or Q 3); never paired with what follows ("Q four twenty twenty five")
        if (len(prev) == 1 and prev.isalpha() and prev not in _LETTER_NOT_PREFIX
                and isinstance(v, int) and g["kind"] == "number" and g["first"] > 0
                and text[toks[g["first"] - 1][2]:g["start"]].strip() == ""):
            reqs.append(Req(g["start"], g["end"], [{fmt_num(v)}, {"I:%s%d" % (prev, v)}], "number"))
            k += 1
            continue
        # "one dollar twelve cents" is $1.12
        if nxt is not None and isinstance(v, int) and isinstance(nxt["value"], int) \
                and word(g["last"] + 1) in _DOLLARS and 0 <= nxt["value"] <= 99 \
                and word(nxt["last"] + 1) in _CENTS \
                and (nxt["first"] == g["last"] + 2
                     or (nxt["first"] == g["last"] + 3 and word(g["last"] + 2) == "and")):
            b = nxt["value"]
            exact = Decimal(v) + Decimal(b) / 100
            reqs.append(Req(g["start"], nxt["end"],
                            [{fmt_num(float(exact))}, {fmt_num(v), fmt_num(b)}], "number"))
            k += 2
            continue
        if (nxt is not None and nxt["first"] == g["last"] + 1
                and text[g["end"]:nxt["start"]].strip() == ""
                and isinstance(g["value"], int) and isinstance(nxt["value"], int)
                and g["kind"] == "number" and nxt["kind"] == "number"):
            a, b = g["value"], nxt["value"]
            alts = []
            if 1 <= a <= 12 and 10 <= b <= 59:
                alts.extend(time_alts(a, b, nxt["pm"]))
            if 10 <= a <= 99 and 10 <= b <= 99:
                alts.append({fmt_num(a * 100 + b)})
            if alts:
                alts.append({fmt_num(a), fmt_num(b)})
                reqs.append(Req(g["start"], nxt["end"], alts, "time"))
                k += 2
                continue
        if g["time_alts"]:
            alts = g["time_alts"]
        elif g["kind"] == "hour" or g["pm"]:
            alts = time_alts(v, 0, g["pm"])
        elif isinstance(v, int) and 1 <= v <= 99 and word(g["last"] + 1) in _CENTS:
            # "eighty five cents" is 85 cents or $0.85
            alts = [{fmt_num(v)}, {fmt_num(float(Decimal(v) / 100))}]
        else:
            alts = [{fmt_num(v)}]
        weak = False
        if said and v == 1 and g["nwords"] == 1 and word(g["first"]) == "one" \
                and g["kind"] == "number" and not g["pm"] and word(g["last"] + 1) not in ONE_UNITS:
            weak = True
        reqs.append(Req(g["start"], g["end"], alts, "number", weak))
        k += 1
    return reqs


_ZH_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_UNITS = {"十": 10, "百": 100, "千": 1000}
_ZH_BIG = {"万": 10 ** 4, "亿": 10 ** 8}
_ZH_RUN_RE = re.compile(r"[零〇一二两三四五六七八九十百千万亿]+")
# 一 alone is a number only before one of these.
_ZH_MEASURE = ("分钟", "小时", "个小时", "个月", "个星期", "星期", "周", "天", "秒", "年", "月", "号",
               "岁", "倍", "块", "元", "美元", "毛", "公里", "米", "斤", "次", "遍", "万", "千", "百",
               "点钟", "个G", "G", "%", "个人", "位")
_ZH_TIME_BEFORE = ("上午", "下午", "晚上", "早上", "凌晨", "中午", "今天", "明天", "昨天", "今晚", "傍晚", "夜里")
_ZH_TIME_AFTER = ("左右", "前", "后", "之前", "以后", "以前", "钟", "半", "整", "开", "到")
_ZH_NOT_NUMBER_AFTER_ONE = ("下", "起", "直", "样", "些", "定", "般", "切", "致", "共", "边", "旦", "向", "律",
                            "再", "会", "口", "生", "眼", "种", "点")


def zh_value(run):
    """Value of a Chinese numeral run; digit-by-digit when it has no units."""
    if not any(c in _ZH_UNITS or c in _ZH_BIG for c in run):
        return int("".join(str(_ZH_DIGITS[c]) for c in run))
    total, section, num = 0, 0, 0
    for c in run:
        if c in _ZH_DIGITS:
            num = _ZH_DIGITS[c]
        elif c in _ZH_UNITS:
            section += (num if num else 1) * _ZH_UNITS[c]
            num = 0
        elif c in _ZH_BIG:
            total += (section + num) * _ZH_BIG[c]
            section, num = 0, 0
    return total + section + num


def _chinese_numbers(text, said):
    reqs = []
    for m in _ZH_RUN_RE.finditer(text):
        run, s, e = m.group(0), m.start(), m.end()
        if reqs and s < reqs[-1].end:
            continue  # the minutes or decimals of the run before ("三点五", "三点十五")
        if run[0] in "百千万亿":
            continue  # 千万 (must), 万一 (in case)
        before = text[max(0, s - 2):s]
        after = text[e:e + 3]
        if before.endswith("第"):
            continue  # ordinal
        if run == "十" and after.startswith("分") and not before.endswith("点"):
            continue  # 十分 = very
        try:
            v = zh_value(run)
        except KeyError:
            continue
        time_ctx = any(before.endswith(t) for t in _ZH_TIME_BEFORE) or text[max(0, s - 3):s].endswith(
            _ZH_TIME_BEFORE)
        if after.startswith("点"):
            rest = text[e + 1:]
            hour_pm = True if any(before.endswith(t) for t in ("下午", "晚上", "今晚", "傍晚")) else None
            if rest.startswith("半"):
                reqs.append(Req(s, e + 2, time_alts(v, 30, hour_pm), "time"))
                continue
            mm = _ZH_RUN_RE.match(rest)
            if mm and not rest.startswith("点"):
                mv = zh_value(mm.group(0))
                tail = rest[mm.end():mm.end() + 1]
                if tail == "分" or time_ctx:
                    reqs.append(Req(s, e + 1 + mm.end(), time_alts(v, mv, hour_pm), "time"))
                else:
                    dec = float("%d.%s" % (v, "".join(str(_ZH_DIGITS.get(c, 0)) for c in mm.group(0))))
                    reqs.append(Req(s, e + 1 + mm.end(), [{fmt_num(dec)}] + time_alts(v, mv, hour_pm), "number"))
                continue
            if run == "一" and not time_ctx and not rest.startswith("钟"):
                continue  # 一点 = a little
            reqs.append(Req(s, e + 1, time_alts(v, 0, hour_pm), "time"))
            continue
        if run == "一":
            if not after.startswith(_ZH_MEASURE):
                if said:
                    continue
            if after.startswith(_ZH_NOT_NUMBER_AFTER_ONE) and said:
                continue
        reqs.append(Req(s, e, [{fmt_num(v)}], "number"))
    return reqs


# Digits with a scale: "50 million", "$2.3B", "50k", "5000万", "3.5亿". Lowercase m and b are
# left alone ("5m" is more often minutes or metres).
_SCALE_WORDS = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9,
                "trillion": 10 ** 12, "k": 1000, "m": 10 ** 6, "mn": 10 ** 6, "mm": 10 ** 6,
                "b": 10 ** 9, "bn": 10 ** 9}
_EN_SCALE_AFTER_DIGITS = re.compile(r"\s*(hundred|thousand|million|billion|trillion)\b", re.I)
_ABBR_SCALE_AFTER_DIGITS = re.compile(r"(k|K|M|B|bn|Bn|BN|mn|MM)(?![A-Za-z0-9])")
_ZH_SCALE_AFTER_DIGITS = re.compile(r"\s?([百千万亿]+)(?!分)")


def _digit_numbers(text):
    reqs = []
    taken = []
    for m in _TIME_DIGIT_RE.finditer(text):
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 24 or mi > 59:
            continue
        pm = True if (m.group(3) or "").lower() == "p" else None
        reqs.append(Req(m.start(), m.end(), time_alts(h, mi, pm), "time"))
        taken.append((m.start(), m.end()))
    masked = _mask(text, taken)
    for m in _DIGIT_RE.finditer(masked):
        raw = m.group(1).replace(",", "")
        v = float(raw) if "." in raw else int(raw)
        ordinal = bool(m.group(2))
        pm = (m.group(3) or "").lower()
        end = m.end()
        if pm:
            alts = time_alts(int(v), 0, pm == "p")
        else:
            if not ordinal:
                rest = masked[end:]
                sm = _EN_SCALE_AFTER_DIGITS.match(rest) or _ABBR_SCALE_AFTER_DIGITS.match(rest)
                if sm:
                    v = scaled(v, _SCALE_WORDS[sm.group(1).lower()])
                    end += sm.end()
                else:
                    zm = _ZH_SCALE_AFTER_DIGITS.match(rest)
                    if zm:
                        for ch in zm.group(1):
                            v = scaled(v, _ZH_UNITS.get(ch) or _ZH_BIG[ch])
                        end += zm.end()
            alts = [{fmt_num(v)}]
        reqs.append(Req(m.start(), end, alts, "ordinal" if ordinal else "number"))
    return reqs


def identifiers(text):
    return [(m.group(0).rstrip(".-_"), m.start(), m.end()) for m in _IDENT_RE.finditer(text or "")]


def extract_numbers(text, said=True):
    """All numbers in text as Req objects, in order.

    Identifiers that mix letters and digits (H100, Q4) come back as kind
    'ident', with their loose token form as the single value. Ordinals come
    back as kind 'ordinal' unless they follow a month name, where they are
    dates and count as numbers.
    """
    text = text or ""
    reqs = []
    ids = identifiers(text)
    for ident, s, e in ids:
        tok = "".join(loose_tokens(ident))
        alts = [{"I:" + tok}]
        fy = re.match(r"^fy(?:20)?(\d{2})$", tok)
        if fy:
            yy = int(fy.group(1))
            alts += [{"I:fy%02d" % yy}, {"I:fy20%02d" % yy}, {fmt_num(yy)}, {fmt_num(2000 + yy)}]
        reqs.append(Req(s, e, alts, "ident"))
    masked = _mask(text, [(s, e) for _, s, e in ids])
    reqs.extend(_digit_numbers(masked))
    masked2 = _mask(masked, [(r.start, r.end) for r in reqs])
    reqs.extend(_english_word_numbers(masked2, said))
    # English ordinals after a month: "March third" is a date.
    for m in re.finditer(r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?\s+(?:the\s+)?(" +
                         "|".join(ORDINALS) + r")\b", masked2, re.I):
        reqs.append(Req(m.start(2), m.end(2), [{fmt_num(ORDINALS[m.group(2).lower()])}], "number"))
    for r in reqs:
        if r.kind == "ordinal":
            pre = masked[max(0, r.start - 12):r.start].strip().lower().rstrip(".")
            if pre.split()[-1:] and pre.split()[-1] in MONTHS:
                r.kind = "number"
    reqs.extend(_chinese_numbers(masked2, said))
    reqs.sort(key=lambda r: r.start)
    # a two-digit year after "fiscal", "fiscal year" or "FY": 25 or 2025
    for r in reqs:
        if r.kind != "number" or len(r.alts) != 1 or len(r.alts[0]) != 1:
            continue
        v = next(iter(r.alts[0]))
        if not re.match(r"^N:\d{1,2}$", v):
            continue
        if re.search(r"\b(?:fiscal(?:\s+year)?|fy)\s*$", text[max(0, r.start - 20):r.start], re.I):
            yy = int(v[2:])
            r.alts = r.alts + [{fmt_num(2000 + yy)}]
    return reqs


# ---------------------------------------------------------------------------
# Script (for the language check)
# ---------------------------------------------------------------------------

# Fillers of one language that may sit in a line of the other and be dropped.
_EN_FILLER_PHRASE_RE = re.compile(r"\b(?:you know|i mean)\b", re.I)
EN_FILLERS = {"um", "umm", "uh", "uhh", "uhm", "er", "erm", "ah", "hmm", "mm", "mhm",
              "so", "like", "okay", "ok", "well", "right", "yeah"}
_ZH_FILLER_RE = re.compile(r"那个|就是|然后|这个|[嗯啊呃哦对]")
# Words a number's unit may turn into a symbol: "fifty percent" as 50%, "eighty five cents"
# as $0.85, 百分之五十 as 50%.
_UNIT_WORD_RE = re.compile(r"\b(?:percent|per cent|dollars?|cents?|euros?|pounds?|bucks?)\b|百分之",
                           re.I)


def content_scripts(text):
    """(CJK characters, Latin words) that carry content. Not counted: fillers of either
    language, and numbers said in words in either language with the unit words that may
    become symbols, since digits are language-neutral."""
    text = text or ""
    nums = [(r.start, r.end) for r in extract_numbers(text, said=False) if r.kind != "ident"]
    t = _UNIT_WORD_RE.sub(lambda m: " " * len(m.group(0)), _mask(text, nums))
    t = _ZH_FILLER_RE.sub(" ", t)
    t = _EN_FILLER_PHRASE_RE.sub(" ", t)
    lat = [w for w in latin_words(t) if w.lower() not in EN_FILLERS]
    return cjk_count(t), len(lat)


def output_number_values(text):
    """(all values, primary values) for an output."""
    allv, prim = set(), set()
    for r in extract_numbers(text, said=False):
        if r.kind == "ordinal":
            continue
        allv |= r.values()
        prim |= r.primary()
    # an identifier also matches by loose tokens anywhere (H100 vs "H 100")
    return allv, prim


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------

_LOOSE_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]|[a-z0-9]+")


def loose_tokens(text):
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = t.replace("+", " plus ").replace("#", " sharp ")
    return _LOOSE_RE.findall(t)


def loose_tokens_with_pos(text):
    t = unicodedata.normalize("NFKC", text or "").lower()
    # keep positions: replace symbols without changing length where possible
    out = []
    for m in re.finditer(r"[㐀-䶿一-鿿豈-﫿]|[a-z0-9]+|\+|#", t):
        tok = m.group(0)
        if tok == "+":
            tok = "plus"
        elif tok == "#":
            tok = "sharp"
        out.append((tok, m.start(), m.end()))
    return out


def loose_find(term, text):
    """Character spans in text where term occurs, ignoring case, spacing,
    hyphens, underscores and dots, on token boundaries."""
    target = "".join(loose_tokens(term))
    if not target:
        return []
    toks = loose_tokens_with_pos(text)
    spans = []
    for i in range(len(toks)):
        acc = ""
        for j in range(i, len(toks)):
            acc += toks[j][0]
            if len(acc) > len(target) or not target.startswith(acc):
                break
            if acc == target:
                spans.append((toks[i][1], toks[j][2]))
                break
    return spans


def _alnum(ch):
    return ch.isalnum() or is_cjk(ch)


def exact_find(term, text):
    """Whether term appears in text spelled exactly as listed.

    Case must match, except that a term written in lower case may start with
    a capital at the start of a sentence. The match must not sit inside a
    longer word.
    """
    if not term:
        return False
    text = text or ""
    candidates = [term]
    if term[0].islower():
        candidates.append(term[0].upper() + term[1:])
    for cand in candidates:
        start = 0
        while True:
            k = text.find(cand, start)
            if k < 0:
                break
            start = k + 1
            before = text[k - 1] if k > 0 else ""
            after = text[k + len(cand)] if k + len(cand) < len(text) else ""
            if _alnum(cand[0]) and before and before.isalnum() and not is_cjk(before):
                continue
            if _alnum(cand[-1]) and after and after.isalnum() and not is_cjk(after):
                continue
            if cand is not term:
                head = text[:k].rstrip()
                if head and head[-1] not in ".!?。！？:\"'(":
                    continue
            return True
    return False


# ---------------------------------------------------------------------------
# Fillers
# ---------------------------------------------------------------------------

_FILLER_RES = [
    re.compile(r"\b(?:um+|uh+|uhm+|erm+|hmm+|mm+|ah+)\b", re.I),
    re.compile(r"(?:^|[,.;?!]\s*)you know\s*[,.]", re.I),
    re.compile(r"(?:^|[.;?!]\s*)like\s*,", re.I),
    re.compile(r",\s*like\s*,", re.I),
    re.compile(r"[嗯呃唔]"),
    re.compile(r"(?:^|[，,。])\s*那个\s*[，,]"),
]


def fillers(text):
    """Unambiguous fillers left in text (counts)."""
    n = 0
    for rx in _FILLER_RES:
        n += len(rx.findall(text or ""))
    return n


def looks_clean(text):
    """Heuristic for 'already clean' when no label or rubric says: no filler,
    no correction marker, no repeated word, no loose 'like'/'so'/'okay' openers."""
    t = text or ""
    if fillers(t) or has_correction(t):
        return False
    words = [w.lower() for w in latin_words(t)]
    if any(a == b for a, b in zip(words, words[1:])):
        return False
    if re.search(r"\b(?:like|basically|kind of|sort of|you know|i guess|or something|i believe)\b", t, re.I):
        return False
    if re.match(r"\s*(?:so|okay|ok|well|yeah so)\b", t, re.I):
        return False
    if re.search(r"(?:就是|然后|那个|这个这个)", t):
        return False
    return True

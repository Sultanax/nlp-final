"""Automatic answer grading: normalized exact match plus a conservative fuzzy rule.

The grader is the riskiest component: every correctness label (and therefore every score) depends
on it. Measure its error with scripts/hand_check.py on 200 answers before trusting any result.

match(pred, gold) -> (correct: bool, kind: str), where kind is one of
  "exact"   normalized strings are identical (against any acceptable gold variant)
  "fuzzy"   small edit distance, scaled by answer length (catches misspellings like "Tchaikovski")
  "surname" optional: prediction equals the last word of a multi-word gold answer (off by default)
  "pass"    the model abstained (output PASS / empty)
  "none"    wrong
"""
import html
import re
import unicodedata
from difflib import SequenceMatcher

PREFIX_RE = re.compile(r"^\s*(what|who|where|when|which)(\s+(is|are|was|were)\s+|['’]s\s+)", re.I)
ARTICLES = {"a", "an", "the"}
NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "first": "1st", "second": "2nd", "third": "3rd", "fourth": "4th", "fifth": "5th",
}
PASS_STRINGS = {"pass", "i pass", "i dont know", "unsure"}


def _strip_accents(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def normalize(s, drop_parens=True):
    s = html.unescape(str(s or "")).replace("\\'", "'")
    s = _strip_accents(s).lower().strip()
    s = s.split("\n")[0]
    s = PREFIX_RE.sub("", s)
    s = s.strip().rstrip("?.! ")
    if drop_parens:
        s = re.sub(r"\([^)]*\)", " ", s)
    else:
        s = s.replace("(", " ").replace(")", " ")
    s = s.replace("&", " and ")
    s = re.sub(r"['’`]", "", s)  # o'neill -> oneill
    s = re.sub(r"[^\w\s]", " ", s)
    toks = [NUMBER_WORDS.get(t, t) for t in s.split() if t not in ARTICLES]
    return " ".join(toks)


def gold_variants(gold):
    """All acceptable normalized forms of a gold answer."""
    gold = html.unescape(str(gold or "")).replace("\\'", "'")
    raw = {gold}
    # Parenthetical alternatives: "Pygmalion (or My Fair Lady)", "(Leonardo) da Vinci"
    for m in re.finditer(r"\(([^)]*)\)", gold):
        inner = m.group(1).strip()
        if re.match(r"(?i)^(or|accept:?)\s+", inner):
            raw.add(re.sub(r"(?i)^(or|accept:?)\s+", "", inner))
    # Top-level "X or Y" / "X/Y" alternatives
    no_parens = re.sub(r"\([^)]*\)", " ", gold)
    for sep in (r"\s+or\s+", r"\s*/\s*"):
        parts = re.split(sep, no_parens)
        if len(parts) > 1:
            raw.update(p for p in parts if p.strip())
    variants = set()
    for r in raw:
        variants.add(normalize(r, drop_parens=True))
        variants.add(normalize(r, drop_parens=False))
    variants.discard("")
    return variants


_PASS_PREFIX = re.compile(r"^PASS(?![a-z])")  # "PASS", "PASS.", "PASS" + trailing junk; not "Passaic"


def is_pass(pred):
    """An explicit abstention, or no output at all. Punctuation-only garbage is a wrong answer, not a pass.

    The R-Tuning model is trained to output exactly "PASS"; if it keeps generating after it, the output
    still starts with the uppercase token, so that counts as a pass too.
    """
    text = str(pred or "").strip()
    return not text or normalize(text) in PASS_STRINGS or bool(_PASS_PREFIX.match(text))


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def max_edits(n):
    """Typos allowed for a gold answer of n characters. Kept tight on purpose: a similarity-ratio
    rule (e.g. difflib >= 0.85) wrongly accepts "Austria" for "Australia"."""
    if n < 5:
        return 0
    if n <= 10:
        return 1
    if n <= 20:
        return 2
    return int(0.1 * n)


# Words that can be added to or dropped from an answer without changing what it names
# ("Northwestern" = "Northwestern University", "Plymouth" = "Plymouth Colony", "graft" = "to graft").
GENERIC = {
    "university", "college", "colony", "series", "river", "mountains", "mountain", "mount", "mt",
    "island", "islands", "city", "lake", "ocean", "sea", "company", "corporation", "inc", "dynasty",
    "empire", "kingdom", "family", "band", "film", "movie", "novel", "of", "to", "and", "saint", "st",
    "sir", "dr", "mr", "mrs", "ms", "king", "queen", "president", "general", "captain", "lord",
}


def stem(t):
    """Very light stemmer so "grafting" = "graft" and "soldiers" = "soldier"."""
    if t.endswith("ing") and len(t) > 5:
        return t[:-3]
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("es") and t[:-2].endswith(("s", "x", "ch", "sh", "z")):
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]
    if t.endswith("ed") and len(t) > 4:
        return t[:-2]
    return t


def partial_match(p, g, max_extra=3):
    """p, g normalized strings. Returns a match kind or None.
    stem:    same words after stemming
    partial: the gold answer's words all appear in a short prediction ("Jonathan Swift" for "Swift"),
             or the prediction drops only generic words from the gold ("Plymouth" for "Plymouth Colony")."""
    generic = {stem(w) for w in GENERIC}
    pt, gt = [stem(t) for t in p.split()], [stem(t) for t in g.split()]
    if not pt or not gt:
        return None
    if pt == gt:
        return "stem"
    ps, gs = set(pt), set(gt)
    core = [t for t in gt if t not in generic and len(t) >= 3]
    if core and gs <= ps and len(pt) <= len(gt) + max_extra:
        return "partial"
    if ps < gs and all(t in generic for t in gs - ps) and any(t not in generic for t in ps):
        return "partial"
    return None


def match(pred, gold, fuzzy=True, partial=True, allow_surname=False):
    if is_pass(pred):
        return False, "pass"
    p = normalize(pred)
    golds = gold_variants(gold)
    if p in golds:
        return True, "exact"
    if fuzzy:
        for g in golds:
            k = max_edits(len(g))
            if k and abs(len(p) - len(g)) <= k and levenshtein(p, g) <= k:
                return True, "fuzzy"
    if partial:
        for g in golds:
            kind = partial_match(p, g)
            if kind:
                return True, kind
    if allow_surname:
        for g in golds:
            toks = g.split()
            if len(toks) >= 2 and p == toks[-1] and len(p) >= 4:
                return True, "surname"
    return False, "none"

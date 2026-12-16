"""Load, clean, normalize and split the Kaggle "200,000+ Jeopardy! Questions" dataset.

Accepts either release of the dataset:
  * JEOPARDY_QUESTIONS1.json  (keys: category, air_date, question, value, answer, round, show_number)
  * JEOPARDY_CSV.csv          (columns: Show Number, Air Date, Round, Category, Value, Question, Answer)

Pipeline (matches the proposal):
  1. drop media clues (images/audio/video, detected by links and phrases like "seen here")
  2. set aside Final Jeopardy! clues (no fixed value) -> final.jsonl, drop Tiebreakers
  3. normalize dollar values by board position. Values doubled on 2001-11-26, so a clue is mapped
     to its row (1-5) and round; the normalized value is v = row * (1 for J!, 2 for DJ!), i.e. 1..10,
     which is the clue's worth in units of $200 at post-2001 prices.
     Clues whose dollar amount is not a legal board value for their round and era must be
     Daily Double wagers, and are dropped. (Daily Doubles whose wager happens to equal a board value
     cannot be detected from this dataset; that is a known, small source of noise.)
  4. split by episode (show_number) 90/5/5 into train/dev/test, then split train at the clue level
     into Train-A (teaches the answer format) and Train-B (held-out clues used to get honest
     correctness labels for the answer model).

Usage:
  python -m jbuzz.data --raw data/raw/JEOPARDY_QUESTIONS1.json --out data/processed
"""
import argparse
import csv
import html
import json
import random
import re
from collections import Counter
from pathlib import Path

from .categories import category_type
from .io_utils import write_json, write_jsonl

VALUE_DOUBLING_DATE = "2001-11-26"
MAIN_ROUNDS = {"Jeopardy!": 1, "Double Jeopardy!": 2}
DOLLARS_PER_UNIT = 200  # report scores in post-2001 dollars: v=1 is a $200 clue

MEDIA_RE = re.compile(
    r"<a\s|href=|\.jpe?g\b|\.mp3\b|\.wmv\b|\.mov\b|\.mp4\b|j-archive\.com/media|"
    r"clue crew|\bseen here\b|\bshown here\b|\bpictured here\b|\bheard here\b|"
    r"\(video|\[video|\(audio|\[audio",
    re.I,
)
TAG_RE = re.compile(r"<[^>]+>")


def clean_text(s):
    """Unescape HTML, drop tags and stray quoting/backslashes, collapse whitespace."""
    if s is None:
        return ""
    s = str(s)
    s = s.replace("\\'", "'").replace('\\"', '"')
    s = html.unescape(s)
    s = TAG_RE.sub(" ", s)
    s = s.strip()
    # The JSON release wraps every clue in single quotes: "'This city on the Hudson...'"
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        s = s[1:-1]
    return re.sub(r"\s+", " ", s).strip()


def parse_value(v):
    if v is None:
        return None
    s = str(v).strip().replace("$", "").replace(",", "")
    if not s or s.lower() == "none":
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def board_row(round_name, value, air_date):
    """Return the board row (1-5) for a legal board value, else None (likely a Daily Double)."""
    if round_name not in MAIN_ROUNDS or value is None:
        return None
    post = air_date >= VALUE_DOUBLING_DATE
    base = {(1, False): 100, (2, False): 200, (1, True): 200, (2, True): 400}[(MAIN_ROUNDS[round_name], post)]
    if value % base != 0:
        return None
    row = value // base
    return row if 1 <= row <= 5 else None


def load_raw(path):
    path = Path(path)
    if path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        return [
            {
                "show_number": str(r.get("show_number", "")).strip(),
                "air_date": str(r.get("air_date", "")).strip(),
                "round": str(r.get("round", "")).strip(),
                "category": r.get("category", ""),
                "value": r.get("value"),
                "question": r.get("question", ""),
                "answer": r.get("answer", ""),
            }
            for r in rows
        ]
    if path.suffix == ".csv":
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            reader.fieldnames = [h.strip() for h in reader.fieldnames]  # headers have leading spaces
            return [
                {
                    "show_number": r["Show Number"].strip(),
                    "air_date": r["Air Date"].strip(),
                    "round": r["Round"].strip(),
                    "category": r["Category"],
                    "value": r["Value"],
                    "question": r["Question"],
                    "answer": r["Answer"],
                }
                for r in reader
            ]
    raise ValueError(f"Unsupported file type: {path}")


def era_of(air_date):
    try:
        year = int(air_date[:4])
    except ValueError:
        return "unknown"
    return f"{year // 10 * 10}s"


def process(raw_rows):
    """Clean rows. Returns (main_clues, final_clues, stats)."""
    stats = Counter()
    main, final = [], []
    for i, r in enumerate(raw_rows):
        stats["raw"] += 1
        raw_q = str(r["question"] or "")
        if MEDIA_RE.search(raw_q):
            stats["dropped_media"] += 1
            continue
        clue, answer = clean_text(raw_q), clean_text(r["answer"])
        category = clean_text(r["category"])
        if not clue or not answer:
            stats["dropped_empty"] += 1
            continue
        rec = {
            "id": f"{r['show_number']}-{i}",
            "show_number": r["show_number"],
            "air_date": r["air_date"],
            "era": era_of(r["air_date"]),
            "round": r["round"],
            "category": category,
            "category_type": category_type(category),
            "clue": clue,
            "answer": answer,
        }
        if r["round"] == "Final Jeopardy!":
            final.append(rec)
            stats["final_jeopardy"] += 1
            continue
        if r["round"] not in MAIN_ROUNDS:
            stats["dropped_other_round"] += 1
            continue
        value_raw = parse_value(r["value"])
        row = board_row(r["round"], value_raw, r["air_date"])
        if row is None:
            stats["dropped_daily_double_or_bad_value"] += 1
            continue
        rec.update(value_raw=value_raw, row=row, value=row * MAIN_ROUNDS[r["round"]])
        main.append(rec)
        stats["kept"] += 1
    return main, final, dict(stats)


def split_by_episode(clues, seed=0, frac=(0.90, 0.05, 0.05)):
    shows = sorted({c["show_number"] for c in clues})
    random.Random(seed).shuffle(shows)
    n_train = int(round(frac[0] * len(shows)))
    n_dev = int(round(frac[1] * len(shows)))
    which = {}
    for k, s in enumerate(shows):
        which[s] = "train" if k < n_train else ("dev" if k < n_train + n_dev else "test")
    out = {"train": [], "dev": [], "test": []}
    for c in clues:
        out[which[c["show_number"]]].append(c)
    return out


def split_train_ab(train, train_a_frac=0.25, seed=0, max_train_b=None):
    idx = list(range(len(train)))
    random.Random(seed + 1).shuffle(idx)
    n_a = int(round(train_a_frac * len(train)))
    a = [train[i] for i in idx[:n_a]]
    b = [train[i] for i in idx[n_a:]]
    if max_train_b:
        b = b[:max_train_b]
    return a, b


def cap_by_episode(clues, n):
    """Keep whole episodes (in order of first appearance) until about n clues."""
    out, shows = [], []
    for c in clues:
        if c["show_number"] not in shows:
            if len(out) >= n:
                break
            shows.append(c["show_number"])
        if c["show_number"] in shows:
            out.append(c)
    return [c for c in clues if c["show_number"] in set(shows)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="Kaggle JSON or CSV file")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_a_frac", type=float, default=0.25,
                    help="Fraction of train clues used to teach the answer format (rest -> Train-B labels). "
                         "Format learning needs few examples, so most clues go to Train-B.")
    ap.add_argument("--max_train_b", type=int, default=None, help="Optionally cap Train-B to save compute")
    ap.add_argument("--max_train_a", type=int, default=None, help="Optionally cap Train-A")
    ap.add_argument("--max_eval", type=int, default=None, help="Optionally cap dev and test (whole episodes kept)")
    args = ap.parse_args()

    main_clues, final, stats = process(load_raw(args.raw))
    splits = split_by_episode(main_clues, seed=args.seed)
    train_a, train_b = split_train_ab(splits["train"], args.train_a_frac, args.seed, args.max_train_b)
    if args.max_train_a:
        train_a = train_a[: args.max_train_a]
    if args.max_eval:
        for k in ("dev", "test"):
            splits[k] = cap_by_episode(splits[k], args.max_eval)

    out = Path(args.out)
    for name, rows in [("train_a", train_a), ("train_b", train_b), ("dev", splits["dev"]),
                       ("test", splits["test"]), ("final_jeopardy", final)]:
        write_jsonl(out / f"{name}.jsonl", rows)
        stats[f"n_{name}"] = len(rows)
    stats["category_types_test"] = dict(Counter(c["category_type"] for c in splits["test"]))
    stats["values_test"] = dict(sorted(Counter(c["value"] for c in splits["test"]).items()))
    write_json(out / "stats.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

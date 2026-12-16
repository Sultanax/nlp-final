"""Make a small fake dataset in the Kaggle JSON format, for smoke-testing the pipeline offline.

It includes the awkward cases the real data has: media clues, Final Jeopardy!, a Tiebreaker,
Daily Double wagers, pre/post-2001 values, HTML escapes and quoted clues.
    python scripts/make_toy_data.py --out data/raw/toy.json --n_shows 40
"""
import argparse
import json
import random
from pathlib import Path

FACTS = [
    ("U.S. STATE CAPITALS", "This city on the Hudson River is the capital of New York", "Albany"),
    ("U.S. STATE CAPITALS", "Sacramento is the capital of this state", "California"),
    ("WORLD GEOGRAPHY", "This is the largest country in South America", "Brazil"),
    ("WORLD GEOGRAPHY", "This river flows through Cairo", "the Nile"),
    ("SCIENCE", "H2O is the chemical formula for this", "water"),
    ("SCIENCE", "This planet is known as the Red Planet", "Mars"),
    ("AUTHORS", "He wrote \"The Old Man and the Sea\"", "(Ernest) Hemingway"),
    ("AUTHORS", "This playwright wrote \"Hamlet\"", "William Shakespeare"),
    ("POP MUSIC", "This \"Queen of Pop\" sang \"Like a Virgin\"", "Madonna"),
    ("U.S. HISTORY", "He was the first President of the United States", "George Washington"),
    ("\"B\" WORDS", "A flying mammal that hangs upside down", "a bat"),
    ("MOVIES", "Dorothy's dog in \"The Wizard of Oz\"", "Toto"),
    ("SPORTS", "Number of players on a baseball team's field", "nine"),
    ("ANIMALS", "The tallest land animal", "a giraffe"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/toy.json")
    ap.add_argument("--n_shows", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = []
    for s in range(args.n_shows):
        show = 1000 + s
        year = rng.choice([1988, 1995, 2004, 2010])
        date = f"{year}-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}"
        post = date >= "2001-11-26"
        for rnd, base in (("Jeopardy!", 200 if post else 100), ("Double Jeopardy!", 400 if post else 200)):
            for k in range(10):
                cat, clue, ans = rng.choice(FACTS)
                row = rng.randint(1, 5)
                value = f"${base * row:,}"
                if k == 0 and rnd == "Double Jeopardy!":
                    value = f"${rng.randint(5, 30) * 100 + 37:,}"  # Daily Double wager
                q = f"'{clue}'"
                if k == 1 and s % 5 == 0:
                    q = "'<a href=\"http://www.j-archive.com/media/x.jpg\" target=\"_blank\">This</a> landmark is seen here'"
                rows.append({"category": cat, "air_date": date, "question": q.replace("\"", "&quot;"),
                             "value": value, "answer": ans, "round": rnd, "show_number": str(show)})
        rows.append({"category": "FINAL CATEGORY", "air_date": date, "question": "'Final clue text'",
                     "value": None, "answer": "Final answer", "round": "Final Jeopardy!", "show_number": str(show)})
    rows.append({"category": "TIE", "air_date": "2010-01-01", "question": "'tiebreak'", "value": None,
                 "answer": "x", "round": "Tiebreaker", "show_number": "9999"})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f)
    print(f"wrote {len(rows)} toy clues -> {args.out}")


if __name__ == "__main__":
    main()

"""Map free-text Jeopardy! categories to a handful of broad types for analysis.

This is a transparent keyword heuristic, not a classifier. It is deliberately
simple so you can audit it: run `python -m jbuzz.categories data/processed/test.jsonl`
to print the most common categories per type and fix the keyword lists.
Order matters: the first matching type wins.
"""
import re
import sys
from collections import Counter, defaultdict

# Wordplay is checked first because e.g. "STATE" in quotes ("STATE"MENTS) is wordplay, not geography.
WORDPLAY_PATTERNS = [
    r'"',  # quoted letters/words in the category title, e.g. "B" BEFORE "C"
    r"\bRHYME", r"\bANAGRAM", r"BEFORE (&|AND) AFTER", r"\bLETTER", r"\bWORDS?\b",
    r"\bSPELL", r"\bPUN", r"\bHOMONYM", r"\bSYNONYM", r"\bPALINDROME", r"\bABBREV",
    r"\bCROSSWORD", r"\bPREFIX", r"\bSUFFIX", r"\bVOCABULARY", r"\bQUOTATIONS?\b",
    r"\bHIDDEN\b", r"\bLETTERS\b", r"\bACRONYM",
    r"\bHOMOPHONE", r"\bDICTIONARY", r"\bPHRASE", r"\bPROVERB", r"\bQUOTES?\b", r"\bEXPRESSIONS?\b",
    r"\bADJECTIVE", r"\bVERBS?\b", r"\bNOUNS?\b", r"FROM THE (LATIN|GREEK|FRENCH|GERMAN|SPANISH|ITALIAN)",
    r"\bDOUBLE TALK", r"\bCOMMON BOND", r"\bSTUPID ANSWERS", r"\bSLANG", r"\bIDIOM", r"\bETYMOLOG",
]

TYPE_KEYWORDS = {
    "geography": [
        "GEOGRAPH", "COUNTR", "CAPITAL", "STATE", "CITIES", "CITY", "RIVER", "LAKE",
        "ISLAND", "MOUNTAIN", "WORLD", "MAP", "AFRICA", "ASIA", "EUROPE", "AMERICA",
        "OCEAN", "NATION", "TRAVEL", "FLAG", "PROVINC",
        "WATER", "U\\.S\\.A", "LANDMARK", "WHERE AM I", "PLACES", "LARGEST IN AREA", "HIGHWAY", "PORTS?\\b",
        "COAST", "DESERT", "CANADA", "MEXICO", "CHINA", "JAPAN", "INDIA", "RUSSIA", "FRANCE", "ENGLAND",
        "BRITAIN", "BRITISH", "IRELAND", "AUSTRALIA", "TEXAS", "CALIFORNIA", "NEW YORK", "VOLCANO", "BAY",
        "TOWN", "REGION", "CONTINENT", "LATIN AMERICA", "EXPLORATION",
    ],
    "history": [
        "HISTOR", "WAR", "PRESIDENT", "KING", "QUEEN", "EMPIRE", "CENTURY", "ANCIENT",
        "REVOLUTION", "POLITIC", "CONGRESS", "FIRST LADIES", "BATTLE", "ROYAL", "1700",
        "1800", "1900", "EXPLORER", "COLONIAL",
        "CHIEF", "MIDDLE AGES", "OLD WEST", "RULER", "MILITARY", "SUPREME COURT", "GOVERNMENT", "DYNAST",
        "PHARAOH", "ARCHAEOLOG", "CIVILIZATION", "THE 1[0-9]00S", "THE 19[0-9]0S", "VICE PRESIDENT",
        "SENATE", "TREAT(Y|IES)", "EMPEROR", "CZAR", "TSAR", "MONARCH", "LEADER", "U\\.S\\. GOVERNMENT",
    ],
    "science": [
        "SCIENCE", "BIOLOG", "CHEMI", "PHYSIC", "ANATOMY", "ANIMAL", "BIRD", "MEDIC",
        "ASTRONOM", "SPACE", "ELEMENT", "MATH", "NATURE", "PLANT", "TREE", "INSECT",
        "DISEASE", "HEALTH", "WEATHER", "INVENT", "TECHNOLOG", "COMPUTER", "BODY",
        "DINOSAUR", "MAMMAL", "FISH", "GEOLOG",
        "SCIENTIST", "ZOOLOG", "BOTAN", "OLOGIES", "PLANET", "GEOMETRY", "WEIGHTS", "MEASURE", "METAL",
        "FLOWER", "GARDEN", "AGRICULTUR", "ENVIRONMENT", "NUMBER", "ATOM", "ENERGY", "OCEANOGRAPH",
        "GEMS", "MINERAL", "DOGS?\\b", "CATS?\\b", "HORSE", "REPTILE", "ENGINEER", "AVIATION",
    ],
    "literature_arts": [
        "LITERATURE", "AUTHOR", "BOOK", "NOVEL", "POET", "POEM", "SHAKESPEARE", "PLAY",
        "ART", "PAINT", "OPERA", "CLASSICAL", "COMPOSER", "MYTH", "BIBLE", "RELIGION",
        "PHILOSOPH", "THEATRE", "THEATER", "LANGUAGE", "FICTION", "CHARACTERS",
        "BALLET", "DANCE", "SCULPT", "MUSEUM", "PHOTOGRAPH", "DRAMA", "NONFICTION", "BESTSELLER",
        "BIOGRAPH", "LIT\\b", "SHORT STOR", "PEN NAME", "LIBRAR", "TESTAMENT", "SAINT", "ARCHITECT",
        "WRITER", "PLAYWRIGHT", "NOVELIST", "ARTIST", "GODS", "LEGEND", "FAIRY TALE", "NURSERY RHYME",
    ],
    "pop_culture": [
        "MOVIE", "FILM", "TV", "TELEVISION", "MUSIC", "SONG", "POP", "ROCK", "STAR",
        "CELEBRIT", "SPORT", "BASEBALL", "FOOTBALL", "BASKETBALL", "OLYMPIC", "HOCKEY",
        "GOLF", "TENNIS", "SITCOM", "BROADWAY", "HOLLYWOOD", "OSCAR", "ACTOR", "ACTRESS",
        "CARTOON", "COMIC", "GAME", "TOY", "FOOD", "DRINK", "FASHION", "BRAND",
        "COMMERCIAL", "HIT", "SINGER", "BAND",
        "MAGAZINE", "NEWSPAPER", "DIRECTOR", "SCREEN", "AWARD", "POTABLE", "FRUIT", "VEGETABLE",
        "HERB", "SPICE", "COOK", "CUISINE", "DESSERT", "CHEESE", "BEER", "WINE", "COCKTAIL", "CANDY",
        "SOAP", "SHOW", "RADIO", "VIDEO", "BOWL", "CHAMPION", "ATHLETE", "BOXING", "SOCCER",
    ],
}

TYPES = ["wordplay", *TYPE_KEYWORDS.keys(), "other"]
_WORDPLAY_RE = re.compile("|".join(WORDPLAY_PATTERNS))
# Keywords match at the start of a word ("KING" matches KINGS but not COOKING).
_TYPE_RES = {t: re.compile(r"\b(" + "|".join(kws) + ")") for t, kws in TYPE_KEYWORDS.items()}


def category_type(category: str) -> str:
    cat = (category or "").upper()
    if _WORDPLAY_RE.search(cat):
        return "wordplay"
    for t, rx in _TYPE_RES.items():
        if rx.search(cat):
            return t
    return "other"


if __name__ == "__main__":
    from .io_utils import read_jsonl

    rows = read_jsonl(sys.argv[1])
    by_type = defaultdict(Counter)
    for r in rows:
        by_type[category_type(r["category"])][r["category"]] += 1
    for t in TYPES:
        total = sum(by_type[t].values())
        print(f"\n== {t}: {total} clues ==")
        for cat, n in by_type[t].most_common(15):
            print(f"  {n:5d}  {cat}")

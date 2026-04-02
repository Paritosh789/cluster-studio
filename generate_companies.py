"""
Generates 20k messy company name rows that simulate real sales-rep data entry:
  - Keyboard-adjacent typos
  - Transpositions, missing/double letters
  - Vowel drops (SMS style)
  - Random caps / all-lower / all-upper
  - Initialism (TCS, HDFC, GMP...)
  - Partial names (just first word, first 2 words)
  - Phonetic swaps (f/ph, k/c, z/s)
  - OCR-style errors (l→1, O→0)
  - Missing/extra spaces, merged words
  - Filler suffixes typed from memory ("& co", "pvt", "lmt", "lltd"...)
  - Truncation mid-word
  - Swapped token order
  - Number substitutions (@ for a, 3 for e)
"""

import sqlite3
import random
import re

BASE_COMPANIES = [
    # Pharma
    "Glenmark Pharmaceuticals", "Sun Pharma", "Cipla", "Dr Reddys Laboratories",
    "Lupin Pharmaceuticals", "Aurobindo Pharma", "Biocon", "Cadila Healthcare",
    "Torrent Pharmaceuticals", "Alkem Laboratories", "Abbott India", "Pfizer India",
    "Novartis India", "GlaxoSmithKline Pharma", "Sanofi India", "Bayer Pharmaceuticals",
    "Merck India", "Johnson and Johnson", "Wockhardt", "IPCA Laboratories",
    # IT
    "Tata Consultancy Services", "Infosys Technologies", "Wipro Limited",
    "HCL Technologies", "Tech Mahindra", "Mindtree", "Mphasis", "Hexaware Technologies",
    "NIIT Technologies", "Persistent Systems", "Zensar Technologies", "Cyient",
    "Mastech Holdings", "Sonata Software", "KPIT Technologies", "Sasken Technologies",
    "Rolta India", "Geometric Limited", "Infosonics Corporation", "Datamatics Global",
    # Banking
    "State Bank of India", "HDFC Bank", "ICICI Bank", "Axis Bank", "Kotak Mahindra Bank",
    "Punjab National Bank", "Bank of Baroda", "Canara Bank", "Union Bank of India",
    "IndusInd Bank", "Yes Bank", "Federal Bank", "South Indian Bank", "Karur Vysya Bank",
    "City Union Bank", "Lakshmi Vilas Bank", "Dhanlaxmi Bank", "RBL Bank",
    "Bandhan Bank", "AU Small Finance Bank",
    # FMCG
    "Hindustan Unilever", "Procter and Gamble India", "Nestlé India", "Britannia Industries",
    "Dabur India", "Marico", "Godrej Consumer Products", "Emami", "Colgate Palmolive India",
    "Gillette India", "ITC Limited", "Patanjali Ayurved", "Haldirams", "MTR Foods",
    "Amul India", "Mother Dairy", "Parle Products", "Bikano", "Bikanervala", "Priya Foods",
    # Auto
    "Tata Motors", "Mahindra and Mahindra", "Maruti Suzuki India", "Hero MotoCorp",
    "Bajaj Auto", "TVS Motor Company", "Ashok Leyland", "Eicher Motors",
    "Force Motors", "Hindustan Motors", "Escorts Limited", "Atul Auto",
    "Piaggio Vehicles", "SML Isuzu", "VST Tillers Tractors",
    # Steel / Mfg
    "Tata Steel", "JSW Steel", "Steel Authority of India", "Jindal Steel and Power",
    "Bhushan Steel", "Essar Steel", "Vizag Steel", "Uttam Galva Steels",
    "Shyam Steel Industries", "Mukand Steel", "Kalyani Steels",
    # Real Estate
    "DLF Limited", "Godrej Properties", "Oberoi Realty", "Prestige Estates",
    "Brigade Enterprises", "Sobha Limited", "Puravankara", "Kolte Patil Developers",
    "Mahindra Lifespace", "Lodha Developers", "Hiranandani Group", "Shapoorji Pallonji",
    # Telecom
    "Reliance Jio", "Airtel Bharti", "Vodafone Idea", "BSNL", "MTNL",
    "Tata Teleservices", "Uninor India", "Videocon Telecom",
    # Energy
    "Reliance Industries", "ONGC", "Indian Oil Corporation", "Bharat Petroleum",
    "Hindustan Petroleum", "GAIL India", "Power Grid Corporation", "NTPC Limited",
    "Adani Power", "Torrent Power", "CESC Limited", "Tata Power", "JSW Energy",
    # Others
    "Larsen and Toubro", "Aditya Birla Group", "Bajaj Group", "Murugappa Group",
    "RPG Group", "Wadia Group", "Raymond Limited", "Arvind Mills",
    "Welspun India", "Vardhman Textiles", "Bombay Dyeing", "Mafatlal Industries",
]

# ── Keyboard adjacency map for realistic finger-slip typos ────────────────────
KEYBOARD_ADJACENT = {
    'a': 'sqwz', 'b': 'vghn', 'c': 'xdfv', 'd': 'serfxc', 'e': 'wrsd',
    'f': 'drtgvc', 'g': 'ftyhbv', 'h': 'gyujbn', 'i': 'ujko', 'j': 'huikm',
    'k': 'jiolm', 'l': 'kop', 'm': 'njk', 'n': 'bhjm', 'o': 'iklp',
    'p': 'ol', 'q': 'wa', 'r': 'edft', 's': 'awedxz', 't': 'rfgy',
    'u': 'yhji', 'v': 'cfgb', 'w': 'qase', 'x': 'zsdc', 'y': 'tghu',
    'z': 'asx',
}

PHONETIC_SWAPS = [
    ("ph", "f"), ("ck", "k"), ("ce", "se"), ("ci", "si"),
    ("gh", "g"), ("wh", "w"), ("kn", "n"), ("wr", "r"),
    ("qu", "kw"), ("x", "ks"), ("z", "s"), ("c", "k"),
]

FILLER_SUFFIXES = [
    "& co", "and co", "pvt", "pvt ltd", "lmt", "lltd", "ltd.",
    "p ltd", "co.", "inc.", "corp.", "llp.", "& sons", "group",
    "india", "ind", "co pvt ltd", "private", "priv ltd", "",
]

WORD_ABBREVS = {
    "Pharmaceuticals": ["Pharma", "Pharm", "Phrma", "Pharamceuticals", "Pharm.", "ph"],
    "Technologies":    ["Tech", "Techno", "Tec", "Tchnologies", "tech"],
    "Laboratories":    ["Labs", "Lab", "Labz", "Labratory", "Lbs"],
    "Industries":      ["Inds", "Ind", "Industr", "Indus"],
    "Consultancy":     ["Consulting", "Consult", "Consltancy", "Cnsltncy"],
    "International":   ["Intl", "Int", "Intnl", "Intrntnl"],
    "Corporation":     ["Corp", "Corpn", "Crp"],
    "Solutions":       ["Sol", "Soln", "Slns"],
    "Services":        ["Svc", "Svcs", "Serv", "Srvcs"],
    "Engineering":     ["Engg", "Engg.", "Eng"],
    "Healthcare":      ["Hlthcr", "Hlth", "Health"],
    "Financial":       ["Fin", "Finl"],
    "Management":      ["Mgmt", "Mgmnt", "Mngt"],
    "Limited":         ["Ltd", "Lmtd", "Lmt", "Lltd"],
    "Private":         ["Pvt", "Priv", "Pvt."],
}

# ── Mutation helpers ──────────────────────────────────────────────────────────

def keyboard_typo(s):
    """Replace one random char with an adjacent key."""
    chars = list(s)
    indices = [i for i, c in enumerate(chars) if c.lower() in KEYBOARD_ADJACENT]
    if not indices:
        return s
    i = random.choice(indices)
    c = chars[i]
    adj = KEYBOARD_ADJACENT.get(c.lower(), "")
    if adj:
        replacement = random.choice(adj)
        chars[i] = replacement.upper() if c.isupper() else replacement
    return "".join(chars)

def transpose(s):
    """Swap two adjacent characters."""
    if len(s) < 2:
        return s
    i = random.randint(0, len(s) - 2)
    lst = list(s)
    lst[i], lst[i+1] = lst[i+1], lst[i]
    return "".join(lst)

def drop_char(s):
    """Delete a random non-space char."""
    idxs = [i for i, c in enumerate(s) if c != " "]
    if not idxs:
        return s
    i = random.choice(idxs)
    return s[:i] + s[i+1:]

def double_char(s):
    """Double a random letter (fat-finger)."""
    idxs = [i for i, c in enumerate(s) if c.isalpha()]
    if not idxs:
        return s
    i = random.choice(idxs)
    return s[:i] + s[i] + s[i:]

def drop_vowels(s):
    """Remove most vowels — SMS / lazy style."""
    vowels = "aeiouAEIOU"
    result = []
    for i, c in enumerate(s):
        if c in vowels and i > 0 and random.random() < 0.6:
            continue
        result.append(c)
    return "".join(result)

def phonetic_swap(s):
    """Apply a random phonetic substitution."""
    random.shuffle(PHONETIC_SWAPS)
    for frm, to in PHONETIC_SWAPS:
        if frm in s.lower():
            idx = s.lower().find(frm)
            return s[:idx] + to + s[idx+len(frm):]
    return s

def initialism(s):
    """GlaxoSmithKline → GSK, Tata Consultancy Services → TCS"""
    words = s.split()
    if len(words) < 2:
        return s
    return "".join(w[0].upper() for w in words if w[0].isalpha())

def partial_name(s):
    """Keep only first 1 or 2 tokens."""
    words = s.split()
    keep = random.randint(1, min(2, len(words)))
    return " ".join(words[:keep])

def truncate_mid_word(s):
    """Cut string at a random mid-point."""
    if len(s) < 5:
        return s
    cut = random.randint(3, len(s) - 2)
    return s[:cut]

def swap_tokens(s):
    """Swap order of two random words."""
    words = s.split()
    if len(words) < 2:
        return s
    i, j = random.sample(range(len(words)), 2)
    words[i], words[j] = words[j], words[i]
    return " ".join(words)

def merge_words(s):
    """Remove all spaces → 'TataMotors'"""
    return s.replace(" ", "")

def random_case(s):
    """Apply random casing."""
    choice = random.choice(["upper", "lower", "title", "random"])
    if choice == "upper":   return s.upper()
    if choice == "lower":   return s.lower()
    if choice == "title":   return s.title()
    # random per-char
    return "".join(c.upper() if random.random() > 0.5 else c.lower() for c in s)

def ocr_errors(s):
    """Simulate OCR: l→1, O→0, rn→m, etc."""
    mapping = {"l": "1", "O": "0", "o": "0", "I": "1", "S": "5"}
    result = []
    for c in s:
        if c in mapping and random.random() < 0.4:
            result.append(mapping[c])
        else:
            result.append(c)
    return "".join(result)

def add_filler_suffix(s):
    suf = random.choice(FILLER_SUFFIXES)
    return f"{s} {suf}".strip() if suf else s

def abbreviate_words(s):
    result = s
    for full, abbrevs in WORD_ABBREVS.items():
        if full in result:
            result = result.replace(full, random.choice(abbrevs))
    return result

def extra_spaces(s):
    """Randomly insert or double spaces."""
    words = s.split()
    sep = random.choice(["  ", " ", "  ", " - ", "-"])
    return sep.join(words)

def number_substitution(s):
    """Replace some letters with numbers: a→@, e→3, i→1, o→0."""
    mapping = {"a": "@", "e": "3", "i": "1", "o": "0", "s": "5"}
    result = []
    for c in s:
        if c.lower() in mapping and random.random() < 0.35:
            result.append(mapping[c.lower()])
        else:
            result.append(c)
    return "".join(result)

# ── Full mutation pool ────────────────────────────────────────────────────────

ALL_MUTATIONS = [
    keyboard_typo,
    transpose,
    drop_char,
    double_char,
    drop_vowels,
    phonetic_swap,
    initialism,
    partial_name,
    truncate_mid_word,
    swap_tokens,
    merge_words,
    random_case,
    ocr_errors,
    add_filler_suffix,
    abbreviate_words,
    extra_spaces,
    number_substitution,
    lambda s: abbreviate_words(keyboard_typo(s)),
    lambda s: add_filler_suffix(partial_name(s)),
    lambda s: random_case(drop_char(s)),
    lambda s: merge_words(abbreviate_words(s)),
    lambda s: transpose(drop_char(s)),
    lambda s: add_filler_suffix(abbreviate_words(random_case(s))),
    lambda s: partial_name(random_case(s)),
    lambda s: drop_vowels(partial_name(s)),
    lambda s: ocr_errors(keyboard_typo(s)),
    lambda s: number_substitution(abbreviate_words(s)),
    lambda s: extra_spaces(keyboard_typo(s)),
]

def mutate(name, n_variants=6):
    variants = [name]  # always include the original
    mutations_to_use = random.sample(ALL_MUTATIONS, min(n_variants, len(ALL_MUTATIONS)))
    for fn in mutations_to_use:
        try:
            v = fn(name).strip()
            if v and v not in variants:
                variants.append(v)
        except Exception:
            pass
    return variants

# ── Generate rows ─────────────────────────────────────────────────────────────

def generate_rows(target=20000):
    rows = []
    cluster_id = 1
    while len(rows) < target:
        base = random.choice(BASE_COMPANIES)
        n_variants = random.randint(3, 10)
        variants = mutate(base, n_variants)
        selected = [random.choice(variants) for _ in range(n_variants)]
        for v in selected:
            if len(rows) >= target:
                break
            rows.append((len(rows) + 1, cluster_id, base, v))
        cluster_id += 1
    return rows

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    db_path = "companies.db"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS company_names")
    cur.execute("""
        CREATE TABLE company_names (
            id             INTEGER PRIMARY KEY,
            cluster_id     INTEGER,
            canonical_name TEXT,
            raw_name       TEXT
        )
    """)

    rows = generate_rows(20000)
    cur.executemany(
        "INSERT INTO company_names VALUES (?, ?, ?, ?)", rows
    )
    conn.commit()

    total    = cur.execute("SELECT COUNT(*) FROM company_names").fetchone()[0]
    clusters = cur.execute("SELECT COUNT(DISTINCT cluster_id) FROM company_names").fetchone()[0]

    print(f"Total rows    : {total:,}")
    print(f"Clusters      : {clusters:,}")

    print("\n── Sample Glenmark variants ──────────────────────────────────")
    samples = cur.execute(
        "SELECT raw_name FROM company_names WHERE canonical_name='Glenmark Pharmaceuticals' LIMIT 15"
    ).fetchall()
    for (r,) in samples:
        print(f"  {r}")

    print("\n── Random messy sample (any company) ────────────────────────")
    random_rows = cur.execute(
        "SELECT canonical_name, raw_name FROM company_names ORDER BY RANDOM() LIMIT 20"
    ).fetchall()
    for canonical, raw in random_rows:
        print(f"  [{canonical}]  →  {raw}")

    conn.close()
    print(f"\nSaved to {db_path}")

if __name__ == "__main__":
    main()

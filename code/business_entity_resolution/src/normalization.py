"""Country-agnostic text normalization and tokenization module for Entity Resolution."""
import re
import unicodedata

# Generic legal/entity stopwords across US, India, and France
LEGAL_STOPWORDS = {
    # US / UK / International
    "inc", "incorporated", "corp", "corporation", "co", "company", "llc", "llp", "lp",
    "limited", "ltd", "pvt", "private", "plc", "gmbh", "holdings", "group", "enterprises",
    "services", "consultants", "consulting", "solutions", "international", "global",
    # French (zero-shot for test set)
    "sarl", "sas", "sasu", "sci", "eurl", "sa", "snc", "gie", "sca", "scs", "association",
    "ets", "etablissements", "ste", "societe", "groupe",
    # Indian context modifiers / honorifics
    "shri", "smt", "mr", "mrs", "dr", "the", "and", "of", "in", "at", "for"
}

# Unified dictionary mapping for legal form canonical replacements
LEGAL_MAP = {
    "private limited": "private limited",
    "pvt ltd": "private limited",
    "pvt. ltd.": "private limited",
    "pvt ltd.": "private limited",
    "pvt. ltd": "private limited",
    "private ltd.": "private limited",
    "corporation": "corporation",
    "corp": "corporation",
    "corp.": "corporation",
    "incorporated": "incorporated",
    "inc": "incorporated",
    "inc.": "incorporated",
    "company": "company",
    "co": "company",
    "co.": "company",
    "llc": "llc",
    "l.l.c.": "llc",
    "llp": "llp",
    "l.l.p.": "llp",
    "lp": "lp",
    "l.p.": "lp",
    "limited": "limited",
    "ltd": "limited",
    "ltd.": "limited",
    "private": "private",
    "pvt": "private",
    "pvt.": "private",
    "sarl": "sarl",
    "s.a.r.l.": "sarl",
    "sas": "sas",
    "s.a.s.": "sas",
    "sasu": "sasu",
    "s.a.s.u.": "sasu",
    "sci": "sci",
    "s.c.i.": "sci",
    "eurl": "eurl",
    "e.u.r.l.": "eurl",
    "sa": "sa",
    "s.a.": "sa",
}

# Unified dictionary mapping for address terms replacements
ADDRESS_MAP = {
    "street": "street", "st": "street", "st.": "street",
    "road": "road", "rd": "road", "rd.": "road",
    "avenue": "avenue", "ave": "avenue", "ave.": "avenue", "av": "avenue", "av.": "avenue",
    "drive": "drive", "dr": "drive", "dr.": "drive",
    "boulevard": "boulevard", "blvd": "boulevard", "blvd.": "boulevard", "bd": "boulevard", "bd.": "boulevard",
    "lane": "lane", "ln": "lane", "ln.": "lane",
    "court": "court", "ct": "court", "ct.": "court",
    "terrace": "terrace", "ter": "terrace", "ter.": "terrace",
    "parkway": "parkway", "pkwy": "parkway", "pkwy.": "parkway",
    "place": "place", "pl": "place", "pl.": "place",
    "highway": "highway", "hwy": "highway", "hwy.": "highway",
    "suite": "suite", "ste": "suite", "ste.": "suite",
    "apartment": "apartment", "apt": "apartment", "apt.": "apartment",
    "floor": "floor", "fl": "floor", "fl.": "floor",
    "building": "building", "bldg": "building", "bldg.": "building",
    "number": "number", "no": "number", "no.": "number", "num": "number",
    "house number": "house number", "hno": "house number", "h.no": "house number",
    "door number": "door number", "dno": "door number", "d.no": "door number",
    "plot number": "plot number", "pno": "plot number", "p.no": "plot number",
    "rue": "rue", "r.": "rue", "r": "rue",
    "allee": "allee", "allée": "allee", "all": "allee", "all.": "allee",
    "impasse": "impasse", "imp": "impasse", "imp.": "impasse",
    "chemin": "chemin", "chem": "chemin", "chem.": "chemin",
    "route": "route", "rte": "route", "rte.": "route",
}

# Single-pass pre-compiled unified regex patterns
# Sort keys by length descending to match multi-word terms first (e.g., 'private limited' before 'private')
LEGAL_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(LEGAL_MAP.keys(), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

ADDRESS_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(ADDRESS_MAP.keys(), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Static pre-compiled patterns
AMPERSAND_RE = re.compile(r"&")
URL_PREFIX_RE = re.compile(r"^https?://(?:www\.)?")
TLD_RE = re.compile(r"\.(?:com|org|net|in|fr|co|io)\b")
NOISE_EDGE_RE = re.compile(r"^[^\w]+|[^\w]+$")
PUNCT_RE = re.compile(r"[^\w\s]")
SPACE_RE = re.compile(r"\s+")
ZERO_NUM_RE = re.compile(r"\b0+([1-9]\d*)\b")
WORD_RE = re.compile(r"\w+")


def normalize_unicode(text: str) -> str:
    """Normalize unicode characters to NFKD decomposed form."""
    if not text:
        return ""
    return unicodedata.normalize("NFKD", str(text))


def normalize_country(country: str) -> str:
    """Normalize country code / label to clean uppercase."""
    if not country:
        return "UNKNOWN"
    return str(country).strip().upper()


def normalize_business_name(name: str) -> str:
    """Comprehensive, country-agnostic normalization for business names."""
    if not name:
        return ""
    t = normalize_unicode(name).lower()
    t = AMPERSAND_RE.sub(" and ", t)
    t = URL_PREFIX_RE.sub("", t)
    t = TLD_RE.sub("", t)
    t = LEGAL_PATTERN.sub(lambda m: LEGAL_MAP.get(m.group(0).lower(), m.group(0)), t)
    t = NOISE_EDGE_RE.sub("", t)
    t = PUNCT_RE.sub(" ", t)
    t = SPACE_RE.sub(" ", t).strip()
    return t


def normalize_business_address(address: str) -> str:
    """Comprehensive, country-agnostic normalization for business addresses."""
    if not address:
        return ""
    t = normalize_unicode(address).lower()
    t = ZERO_NUM_RE.sub(r"\1", t)
    t = AMPERSAND_RE.sub(" and ", t)
    t = ADDRESS_PATTERN.sub(lambda m: ADDRESS_MAP.get(m.group(0).lower(), m.group(0)), t)
    t = PUNCT_RE.sub(" ", t)
    t = SPACE_RE.sub(" ", t).strip()
    return t


def extract_tokens(text: str) -> list[str]:
    """Extract word tokens from text."""
    if not text:
        return []
    return [tok for tok in WORD_RE.findall(text.lower()) if tok]


def extract_informative_name_tokens(normalized_name: str) -> list[str]:
    """Extract meaningful name tokens by filtering generic legal and stop words."""
    tokens = extract_tokens(normalized_name)
    informative = [t for t in tokens if t not in LEGAL_STOPWORDS and len(t) >= 2]
    return informative if informative else tokens


def extract_char_ngrams(text: str, n: int = 3) -> list[str]:
    """Extract character n-grams from text."""
    clean = SPACE_RE.sub("", text.lower())
    if not clean:
        return []
    if len(clean) <= n:
        return [clean]
    return [clean[i:i+n] for i in range(len(clean) - n + 1)]


def extract_prefix_signature(normalized_name: str, length: int = 4) -> str:
    """Extract the first alphanumeric prefix signature of the business name."""
    clean = SPACE_RE.sub("", normalized_name.lower())
    if not clean:
        return ""
    return clean[:length]

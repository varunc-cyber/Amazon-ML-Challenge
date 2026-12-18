"""Text cleaning for business names and addresses.

Design rule: every step is country-agnostic. Abbreviation tables mix English,
French and Indian forms and are applied to *every* record, so an unseen
country (France in test) goes through exactly the same code path.
Only the standard library is used (unicodedata, not the GPL `unidecode`).
"""
import re
import unicodedata

from translit import INDIC, phon_key, romanize_word

_COMBINING = re.compile(r"[̀-ͯ]")          # Latin accents after NFKD (é -> e)
_MS = re.compile(r"\bm\s*/\s*s\b")                  # Indian "M/s" (= messrs) prefix
_IDTAG = re.compile(r"\((?:id|ref|reg)[^)]*\)")     # "(ID: 69194)" noise
_URL = re.compile(r"https?://|www\.|\.(?:com|net|org|in|fr|co|biz|info)\b")
# Keep letters/digits of any script. Indic vowel signs (U+0900-U+0DFF) are combining
# marks, which \w alone would treat as separators and split words apart.
_NONWORD = re.compile(r"[^\wऀ-෿]+|_+")
_INITIALS = re.compile(r"\b(?:[a-z] )+[a-z]\b")     # "l l c" -> "llc", "s a s" -> "sas"
_DIGITS = re.compile(r"\d+")
_ORDINAL = re.compile(r"^(\d+)(?:st|nd|rd|th)$")          # "55th", and noisy "55rd" -> "55"
ORDINAL_WORDS = {"first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5",
                 "sixth": "6", "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10",
                 "eleventh": "11", "twelfth": "12", "fifteenth": "15", "twentieth": "20",
                 "premier": "1", "premiere": "1", "deuxieme": "2"}

# Name tokens -> canonical form (so "Pvt" and "Private" compare equal)
NAME_ABBR = {
    "pvt": "private", "pvte": "private", "prvt": "private", "ltd": "limited", "ltda": "limited",
    "co": "company", "cos": "company", "corp": "corporation", "inc": "incorporated",
    "incorp": "incorporated", "intl": "international", "mfg": "manufacturing",
    "bros": "brothers", "svc": "services", "svcs": "services", "assoc": "associates",
    "ent": "enterprises", "entp": "enterprises", "grp": "group", "inds": "industries",
    "mgmt": "management", "natl": "national", "sys": "systems", "dev": "development",
    "cie": "compagnie", "ste": "societe", "sté": "societe",
}
# Words that carry no identity (legal forms, fillers). Removed for the "core" name.
NAME_STOP = {
    "private", "limited", "company", "corporation", "incorporated", "llc", "llp", "lp", "plc",
    "pllc", "pc", "opc", "sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "scop", "gmbh",
    "the", "and", "of", "et", "de", "la", "le", "les", "du", "des", "compagnie", "societe",
}
# Legal-form words (after NAME_ABBR). Two records of one business keep or drop the legal
# form, but rarely change it: "X SARL" vs "X SAS" is usually a different business.
LEGAL_FORMS = {
    "private", "limited", "company", "corporation", "incorporated", "llc", "llp", "lp", "plc",
    "pllc", "pc", "opc", "sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "scop", "gmbh",
}
# Address tokens -> canonical form (English / Indian / French street vocabulary)
ADDR_ABBR = {
    "st": "street", "str": "street", "saint": "street", "rd": "road", "ave": "avenue",
    "av": "avenue", "avn": "avenue", "blvd": "boulevard", "bd": "boulevard", "boul": "boulevard",
    "dr": "drive", "drv": "drive", "ln": "lane", "ct": "court", "hwy": "highway",
    "pkwy": "parkway", "pl": "place", "sq": "square", "ste": "suite", "apt": "apartment",
    "fl": "floor", "flr": "floor", "bldg": "building", "nr": "near", "opp": "opposite",
    "dist": "district", "distt": "district", "mkt": "market", "ngr": "nagar", "sec": "sector",
    "ph": "phase", "r": "rue", "ch": "chemin", "imp": "impasse", "rte": "route", "cr": "cross",
}
ADDR_DROP = {"null", "none", "nan", "na"}


# Phonetic keys of the long legal words, so "praivet" (प्राइवेट, or a Latin respelling)
# is dropped like "private". Only long words are used: short keys collide with real
# names (e.g. "sci" and "sky" share key "sk").
STOP_KEYS = {phon_key(w) for w in ("private", "limited", "company", "corporation", "incorporated",
                                    "elelpi", "elelsi")}   # romanised LLP / LLC


def _base_tokens(s, romanize=True):
    s = unicodedata.normalize("NFKD", s)
    s = _COMBINING.sub("", s).lower()
    s = s.replace("&", " and ").replace("'", "").replace("’", "")
    s = _MS.sub(" ", s)
    s = _IDTAG.sub(" ", s)
    s = _URL.sub(" ", s)
    s = _NONWORD.sub(" ", s)
    s = _INITIALS.sub(lambda m: m.group(0).replace(" ", ""), s)
    out = []
    for t in s.split():
        m = _ORDINAL.match(t)
        t = m.group(1) if m else ORDINAL_WORDS.get(t, t)
        out.append(romanize_word(t) if romanize else t)   # Indic script -> Latin
    return out


def _dedupe(tokens):
    # Noise often repeats words ("Ortiz's Ortiz's Painting"); keep first occurrence
    return list(dict.fromkeys(tokens))


def clean_name(s):
    """Returns (full cleaned name, core name without legal/stop words, phonetic key).
    Stop words are also matched by phonetic key, so romanised "praivet" (प्राइवेट)
    is removed like "private"."""
    toks, core = [], []
    for t in _dedupe(_base_tokens(s, romanize=False)):
        if INDIC.search(t):
            t = romanize_word(t)
        t = NAME_ABBR.get(t, t)
        # key match also catches phonetic respellings in Latin script ("prevet", "praivet")
        is_stop = t in NAME_STOP or (len(t) >= 5 and phon_key(t) in STOP_KEYS)
        toks.append(t)
        if not is_stop:
            core.append(t)
    toks, core = _dedupe(toks), _dedupe(core) or _dedupe(toks)
    return " ".join(toks), " ".join(core), " ".join(dict.fromkeys(phon_key(t) for t in core))


def clean_address(s):
    toks = [str(int(t)) if t.isdecimal() else ADDR_ABBR.get(t, t)   # "07927" -> "7927"
            for t in _base_tokens(s) if t not in ADDR_DROP]
    return " ".join(_dedupe(toks))


def numbers(s):
    """Distinct numbers in a string, leading zeros removed ("07927" == "7927").
    Ranges like "46391-46393" give both ends."""
    return " ".join(dict.fromkeys(str(int(d)) for d in _DIGITS.findall(s)))


def clean_record(name, address):
    full, core, key = clean_name(name)
    indic = "1" if INDIC.search(name) else ""
    return full, core, clean_address(address), numbers(address), key, indic

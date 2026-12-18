"""Standard-library transliteration of Indic scripts + a coarse phonetic key.

Why: ~5-10% of S2/S3 names are written in Devanagari/Tamil/Gujarati/... while S1
is always Latin ("स्काई" = "Sky"). No external model or data: each character's
official Unicode name already spells its sound ("DEVANAGARI LETTER SA",
"TAMIL VOWEL SIGN II", "DEVANAGARI SIGN VIRAMA"), so we rebuild a romanisation
from `unicodedata.name`. It works for every Indic script the same way.

The phonetic key then maps Latin and romanised text into the same coarse
consonant skeleton ("systems" and "सिस्टम्स" -> "stms"), which tolerates
vowel spelling and aspiration differences.
"""
import re
import unicodedata
from functools import lru_cache

_VOWELS = {"A", "AA", "I", "II", "U", "UU", "E", "EE", "AI", "O", "OO", "AU", "SHORT E", "SHORT O",
           "CANDRA E", "CANDRA O", "VOCALIC R", "VOCALIC RR", "VOCALIC L", "VOCALIC LL", "OE", "OOE",
           "AW", "UE", "UUE"}
_VOWEL_TEXT = {"VOCALIC R": "ri", "VOCALIC RR": "ri", "VOCALIC L": "li", "VOCALIC LL": "li",
               "SHORT E": "e", "SHORT O": "o", "CANDRA E": "e", "CANDRA O": "o", "OE": "o",
               "OOE": "o", "AW": "au", "UE": "u", "UUE": "u"}
INDIC = re.compile(r"[ऀ-෿]")
_REPEAT = re.compile(r"(.)\1+")


@lru_cache(maxsize=None)
def _char(ch):
    """-> (kind, text). kind: C consonant, V independent vowel, M vowel sign,
    X virama (kills inherent 'a'), N nasal/other sound, D digit, '' ignore."""
    nm = unicodedata.name(ch, "")
    if not nm:
        return ("", "")
    if " LETTER " in nm:
        val = nm.split(" LETTER ", 1)[1]
        if val.startswith("CHILLU "):                       # Malayalam vowel-less consonant
            return ("N", val[7:].lower())
        if val in _VOWELS:
            return ("V", _VOWEL_TEXT.get(val, val.lower()))
        val = val.split()[-1]                               # "DDDHA" etc.; drop qualifiers
        return ("C", (val[:-1] if val.endswith("A") and len(val) > 1 else val).lower())
    if " VOWEL SIGN " in nm:
        val = nm.split(" VOWEL SIGN ", 1)[1]
        return ("M", _VOWEL_TEXT.get(val, val.lower()))
    if "VIRAMA" in nm or "PULLI" in nm:
        return ("X", "")
    if "ANUSVARA" in nm or "CANDRABINDU" in nm or "TIPPI" in nm:
        return ("N", "n")
    if "VISARGA" in nm:
        return ("N", "h")
    if " DIGIT " in nm:
        return ("D", str(unicodedata.digit(ch, 0)))
    return ("", "")                                          # nukta, addak, marks: ignore


def romanize_word(word):
    """Romanise one Indic word; Latin words are returned unchanged."""
    if not INDIC.search(word):
        return word
    out, inherent = [], False
    for ch in word:
        kind, txt = _char(ch)
        if kind == "C":
            out.append(txt + "a")
            inherent = True
            continue
        if kind == "M" and inherent:
            out[-1] = out[-1][:-1] + txt
        elif kind == "X" and inherent:
            out[-1] = out[-1][:-1]
        elif kind in ("V", "N", "D", "M"):
            out.append(txt)
        elif not kind and ch.isascii():
            out.append(ch)
        inherent = False
    s = "".join(out)
    if inherent and len(s) > 2:          # Hindi drops the final inherent vowel: "राम" -> "ram"
        s = s[:-1]
    # collapse doubled letters (long vowels, retroflex "tt"): "maharaashttra" -> "maharashtra"
    return _REPEAT.sub(_ONE, s)


def _ONE(m):
    return m.group(1)



_CLASSES = str.maketrans({"c": "k", "q": "k", "g": "k", "d": "t", "b": "p", "f": "p",
                          "w": "v", "z": "j", "x": "s"})


@lru_cache(maxsize=1_000_000)
def phon_key(word):
    """Coarse consonant skeleton: drop vowels (keep a leading one), drop aspiration h,
    merge voiced/unvoiced pairs, collapse repeats. 'systems' -> 'stms'."""
    w = romanize_word(word).lower()
    w = w.replace("ph", "f")
    w = re.sub(r"(?<=[bcdgjkpstz])h", "", w)
    w = w.translate(_CLASSES)
    head = w[0] if w and w[0] in "aeiou" else ""
    body = re.sub(r"[aeiouy]", "", w[1:] if head else w)
    return re.sub(r"(.)\1+", r"\1", head + body)

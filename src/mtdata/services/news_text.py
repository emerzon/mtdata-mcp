"""Text normalization helpers for news provider payloads."""

from __future__ import annotations

import re
from typing import Any, Optional

from ..utils.security import without_hidden_text

_LEGAL_FORMS = frozenset(
    "inc incorporated corp corporation ltd limited llc plc co company ag se sa nv spa ab asa oyj kgaa".split()
)
# What brokers add to the name of a company: "Bank of America Corporation Common Stock", "Alphabet Inc. - Class A".
_SHARE_KIND = re.compile(
    r"[\s-]+(?:\(|(?:common|ordinary|class [a-c]|american deposit[ao]ry|adr|cfd)\b).*", re.IGNORECASE
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_MOJIBAKE_MARKERS = ("\u00c3", "\u00c2", "\u00e2", "\u00d4", "\u00c7", "\ufffd")
_MOJIBAKE_ENCODINGS = ("cp1252", "latin1", "cp850", "cp858")
# UTF-8 punctuation that was decoded as Windows-1252 or latin-1.
_MOJIBAKE_SEQUENCE_REPAIRS = (
    ("\u00e2\u20ac\u2122", "\u2019"),  # â€™ -> ’
    ("\u00e2\u0080\u0099", "\u2019"),
    ("\u00e2\u20ac\u02dc", "\u2018"),  # â€˜ -> ‘
    ("\u00e2\u0080\u0098", "\u2018"),
    ("\u00e2\u20ac\u0153", "\u201c"),  # âœ -> “
    ("\u00e2\u0080\u009c", "\u201c"),
    ("\u00e2\u20ac\u009d", "\u201d"),  # â€ -> ”
    ("\u00e2\u0080\u009d", "\u201d"),
    ("\u00e2\u20ac\u201c", "\u2013"),  # â€“ -> –
    ("\u00e2\u0080\u0093", "\u2013"),
    ("\u00e2\u20ac\u201d", "\u2014"),  # â€” -> —
    ("\u00e2\u0080\u0094", "\u2014"),
    ("\u00e2\u20ac\u00a6", "\u2026"),  # â€¦ -> …
    ("\u00e2\u0080\u00a6", "\u2026"),
)


def _mojibake_score(text: str) -> int:
    return sum(text.count(marker) for marker in _MOJIBAKE_MARKERS)


def _repair_known_mojibake_sequences(text: str) -> str:
    current = text
    for garbled, repaired in _MOJIBAKE_SEQUENCE_REPAIRS:
        if garbled in current:
            current = current.replace(garbled, repaired)
    return current


def _repair_news_mojibake(text: str) -> str:
    current = _repair_known_mojibake_sequences(text)
    for _ in range(3):
        current_score = _mojibake_score(current)
        if current_score == 0:
            break
        best = current
        best_score = current_score
        for encoding in _MOJIBAKE_ENCODINGS:
            try:
                candidate = current.encode(encoding).decode("utf-8")
            except UnicodeError:
                continue
            candidate = _repair_known_mojibake_sequences(candidate)
            candidate_score = _mojibake_score(candidate)
            if candidate_score < best_score:
                best = candidate
                best_score = candidate_score
        if best == current:
            break
        current = best
    return _repair_known_mojibake_sequences(current)


def normalize_news_text(value: Any) -> Any:
    """Repair common provider mojibake, compact whitespace, and drop what nobody can see in news text."""
    if not isinstance(value, str):
        return value
    text = _repair_news_mojibake(without_hidden_text(value).strip())
    text = _CONTROL_RE.sub(" ", without_hidden_text(text))  # The repair can bring invisible characters back.
    return _WHITESPACE_RE.sub(" ", text).strip()


# Words that begin many names, or that mean something else in headlines. Alone they are no evidence: "Bank of America",
# but not "Bank".
_NO_NAME_ALONE = frozenset(
    """advanced air allied american applied banco bank best beyond boston british camden capital charles charter church
    cincinnati cms columbia consolidated deutsche digital dollar dow dutch electronic eli energy equity erie essex expand
    extra fair federal fidelity fifth first five gen general genuine global globe grocery hartford home host illinois
    interactive international invitation iron jack johnson las live mitsubishi morgan nasdaq national new news norfolk
    north northern norwegian old packaging palo principal public quest regency republic rio royal s&p sba south southern
    southwest standard state steel super taiwan texas the trade u.s. under union united universal urban us walt warner
    waste west western world""".split()
)
# Names that are ordinary words or surnames as well. They count only in a headline about a business.
_ORDINARY_NAMES = frozenset(
    """ally arm baker ball bill block bloom box brown builders cardinal carnival carrier chewy citizens cooper crown
    delta dominion duke eagle edwards emerson everest ford fox gap grab guess henry hunt jacobs key lam lamb liberty
    lucid marathon marsh martin match molina monster mosaic oracle paramount philip pinnacle plug pool post progressive
    ralph raymond regions riot root ross sea shake shell simon snap square stanley strategy sun target toast tractor
    travelers tyler tyson unity visa waters wells williams zebra zoom""".split()
)
_LONG_FORMS = frozenset(
    """bancorp companies enterprises entertainment financial global group holding holdings industries international
    investment manufacturing platforms systems technologies technology trust""".split()
)
_BUSINESS = (
    r"shares?|stock|CEO|earnings|profits?|revenue|sales|forecast|outlook|guidance|dividend|buyback|recalls?|inc|corp"
)
# What headlines call a company, if its name does not tell.
_BRANDS = {
    "AAPL": ("iPhone", "iPad"),
    "AMD": ("AMD",),
    "AMZN": ("AWS",),
    "BAC": ("BofA",),
    "C": ("Citi",),
    "DIS": ("Disney",),
    "GM": ("GM",),
    "GOOG": ("Google", "YouTube"),
    "GOOGL": ("Google", "YouTube"),
    "IBM": ("IBM",),
    "JNJ": ("J&J",),
    "JPM": ("JPMorgan", "JP Morgan"),
    "LLY": ("Lilly",),
    "MCD": ("McDonald's",),
    "META": ("Facebook", "Instagram", "WhatsApp"),
    "MSFT": ("Azure", "Xbox"),
    "PG": ("P&G",),
    "SMCI": ("Super Micro", "Supermicro"),
    "TSM": ("TSMC",),
    "WBD": ("Warner Bros",),
    "XOM": ("ExxonMobil",),
}


def _company_names(company: str) -> tuple[set[str], str]:
    """Return how headlines call "Goldman Sachs Group Inc": the names of several words, and the single word "Goldman"."""
    company = _SHARE_KIND.sub("", re.sub(r"^the\s", "", company, flags=re.IGNORECASE))
    names = {company.rstrip(".")}  # "Dow Inc" is the company, "Dow" is the index
    words = [re.sub(r"\.com$", "", word.rstrip(",")) for word in company.split()]
    for endings in (_LEGAL_FORMS | {"", "the", "and"}, _LONG_FORMS):
        while len(words) > 1 and re.sub(r"[.,&()]", "", words[-1]).lower() in endings:
            words.pop()
        names.add(" ".join(words))
    alone = words[0] if words else ""
    if alone.lower() in _NO_NAME_ALONE or len(words) > 1 and len(alone) < 3:
        alone = ""
    return {name for name in names if " " in name}, alone


def _is_the_company(title: str, name: re.Match[str]) -> bool:
    """Tell whether a word that is written like a company's name means the company, judging by the words around it."""
    after = title[name.end() :]
    if re.match(rf"'s\b|\s+(?:{_BUSINESS})\b", after, re.IGNORECASE):
        return True
    ordinary = name[0].lower() in _ORDINARY_NAMES
    if ordinary and not re.search(rf"\b(?:{_BUSINESS}|chief executive)\b", title, re.IGNORECASE):
        return False
    clause = re.split(r"[^\w' ]", title[: name.start()])[-1].split()
    if not clause or len(clause) == 1 and not ordinary:
        return True  # "Apple rises", "Nvidia, Apple rise", "Why Apple rises"
    long_words = re.findall(r"[A-Za-z]{4,}", title)
    if sum(word[0].isupper() for word in long_words) > 0.7 * len(long_words):  # Every Word Has a Capital Letter
        return not ordinary
    # In "names Kelly Apple" the capital letter in front belongs to the same name.
    return not clause[-1][0].isupper()


def headline_evidence(title: str, *, ticker: str, company: str) -> Optional[str]:
    """Say what in a headline names a company: "company_name", "brand_name", "symbol_token", or None.

    Many names and tickers are ordinary words, such as Target, NOW or ALL. So a name needs its capital letter, and one
    that is a common word a sign that the company is meant: "Target's stock", but not "Raises Price Target". A ticker
    counts only in capitals. One of up to three letters, or one in a headline that is all in capitals, needs a form such as
    $NOW, (NOW) or NYSE: NOW.
    """
    title = title.replace("\u2019", "'")
    phrases, alone = _company_names(company)

    def written(name: str) -> str:
        # Headlines write Nvidia, Finviz writes NVIDIA. "$3M" is a sum, not the company.
        return rf"(?<![\w$€£])[{re.escape(name[0] + name[0].upper())}](?i:{re.escape(name[1:])})(?!\w)"

    if any(re.search(written(phrase), title) for phrase in phrases):
        return "company_name"
    if alone and any(_is_the_company(title, match) for match in re.finditer(written(alone), title)):
        return "company_name"
    brands = _BRANDS.get(ticker)
    if brands and re.search(rf"(?<!\w)(?:{'|'.join(brands)})s?(?!\w)", title):
        return "brand_name"
    symbol = re.escape(ticker).replace(r"\-", "[-.]")
    marked = rf"(?:\$|\(|\b[A-Z]{{2,}}:\s?){symbol}(?!\w)"
    bare = rf"(?<!\w){symbol}(?!\w)"
    if re.search(marked, title) or (len(ticker) > 3 and not title.isupper() and re.search(bare, title)):
        return "symbol_token"
    return None

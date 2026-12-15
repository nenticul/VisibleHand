"""Identity transplants (backlog item 10b; method: docs/research/method_identity_transplants.md).

Each dossier (country A, forecast date d) is rewritten as if it were about K other
countries B: every name that identifies A is replaced by B's equivalent as it stood
on d. Country names and demonyms, capital and cities, central bank, currency,
heads of state and government and central bank governors are swapped. Numbers are
left alone, so the evidence is unchanged; how often the forecaster still recognises
A is measured separately (self-identification probe, item 10).

Label countries are drawn at random, reproducibly, from the same matching group
(crisisbench.names.GROUPS) among the countries whose IMF figures for the previous
year were closest to A's, so that the swap is plausible. Whether it is plausible is
checked afterwards by a discriminator (item 10b's done-check), not assumed.

Nothing about B after d is inserted: only the people in office on d, the currency in
use that year, and names. B's outcome in d's year is what the method regresses on;
it is never put in the text.

Run:  python -m crisisbench.transforms.transplant   (needs the dossiers and the name tables)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import date
from pathlib import Path

import numpy as np

from crisisbench import OUT_DIR
from crisisbench.names import GROUP_OF, GROUPS, OLD_CURRENCIES, THE, CountryNames, Person, load
from crisisbench.universe import BY_ISO2

K = 4
POOL = 8                          # draw the K labels from the POOL nearest countries in the group
FOLDER = OUT_DIR / "transplants"
FEATURES = ("NGDP_RPCH", "PCPIPCH", "BCA_NGDPD")


# ── matching ───────────────────────────────────────────────────────────────────

def features(iso2: str, d: date) -> np.ndarray | None:
    """Growth, log inflation and current account for the year before d, as the WEO
    edition public on d showed them."""
    from crisisbench.dossier.build import _weo_tables
    from crisisbench.vintages.weo import as_of
    out = []
    for code in FEATURES:
        table = _weo_tables().get(code, {})
        try:
            _, series = as_of(table, BY_ISO2[iso2].iso3, d, allow_stale=True)
        except (KeyError, ValueError):
            return None
        x = series.get(d.year - 1)
        if x is None:
            return None
        out.append(np.sign(x) * np.log1p(abs(x)) if code == "PCPIPCH" else x)
    return np.array(out)


def labels_for(iso2: str, d: date, k: int = K, pool: int = POOL) -> list[str]:
    """K label countries for (iso2, d): same group, nearest on IMF figures, drawn at random
    with a seed fixed by the case, so the draw is reproducible."""
    group = [c for c in GROUPS[GROUP_OF[iso2]].split() if c != iso2]
    me = features(iso2, d)
    feats = {c: features(c, d) for c in group}
    have = [c for c in group if feats[c] is not None]
    if me is not None and len(have) >= k:
        X = np.array([feats[c] for c in have] + [me])
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        dist = np.linalg.norm(X[:-1] - X[-1], axis=1)
        candidates = [have[i] for i in np.argsort(dist, kind="stable")[:max(pool, k)]]
    else:
        candidates = group
    rng = random.Random(f"{iso2}-{d.isoformat()}")
    return sorted(rng.sample(sorted(candidates), min(k, len(candidates))))


# ── rewriting ──────────────────────────────────────────────────────────────────

def _surname(name: str) -> str:
    return name.split()[-1] if name.split() else name


def _counterpart(p: Person, b: CountryNames, d: date) -> Person | None:
    """B's holder of the same role at the middle of p's term (never after d), else on d."""
    mid = p.start + (min(p.end, d) - p.start) / 2 if p.start < d else d
    return b.person_at(p.role, min(mid, d)) or b.person_at(p.role, d)


def mapping(a: CountryNames, b: CountryNames, d: date, speakers: list[str] = ()) -> list[tuple[str, str, str]]:
    """(A's term, B's replacement, category), longest terms first."""
    pairs: list[tuple[str, str, str]] = []
    for n in a.names:
        pairs.append((n, b.names[0], "country"))
        if b.iso2 in THE:            # "Argentina's" -> "the Netherlands'"; "the Argentina" never occurs
            pairs[-1] = (n, "the " + b.names[0], "country")
            pairs.append(("the " + n, "the " + b.names[0], "country"))
            pairs.append(("The " + n, "The " + b.names[0], "country"))
    if a.iso2 in THE:
        pairs += [("the " + n, b.names[0] if b.iso2 not in THE else "the " + b.names[0], "country") for n in a.names]
        pairs += [("The " + n, b.names[0] if b.iso2 not in THE else "The " + b.names[0], "country") for n in a.names]
    for dm in a.demonyms:
        pairs.append((dm, b.demonyms[0] if b.demonyms else b.names[0], "demonym"))
    if a.capital and b.capital:
        pairs.append((a.capital, b.capital, "city"))
    for i, city in enumerate(a.cities):
        pairs.append((city, b.cities[i] if i < len(b.cities) else b.capital, "city"))
    for bank in a.central_bank:
        if b.central_bank:
            pairs.append((bank, b.central_bank[0], "central_bank"))
    if a.iso2 == "US" and b.central_bank:     # whole phrase, so "US" is not swapped inside it
        for us in ("US", "U.S."):
            for tail in (" Federal Reserve System", " Federal Reserve"):
                pairs.append((us + tail, b.central_bank[0], "central_bank"))
                # "the U.S. Federal Reserve" starts at "the", so the article form is needed too,
                # or "the U.S." matches first and leaves "Federal Reserve" to be swapped alone
                pairs.append(("the " + us + tail, "the " + b.central_bank[0], "central_bank"))
                pairs.append(("The " + us + tail, "The " + b.central_bank[0], "central_bank"))
    for acr in a.cb_acronyms:
        rep_acr = b.cb_acronyms[0] if b.cb_acronyms else (b.central_bank[0] if b.central_bank else "the central bank")
        pairs.append((acr, rep_acr, "central_bank"))
    a_name, a_code = a.currency_at(d.year)
    b_name, b_code = b.currency_at(d.year)
    if a_name and b_name and "US dollar" not in (a_name, b_name):
        a_terms = {a_name, _surname(a_name)} | {c[1] for c in a.currencies} | set(OLD_CURRENCIES.get(a.iso2, []))
        for t in a_terms:
            rep = b_name if t == a_name or " " in t else _surname(b_name)
            pairs += [(t, rep, "currency"), (t + "s", rep + "s", "currency")]
        if a_code and b_code:
            pairs.append((a_code, b_code, "currency"))
    for p in a.people:
        if p.start >= d:
            # A's later office holders can appear before d in other jobs (a deputy governor,
            # a minister). Inserting B's later holder would leak B's future, so the full name
            # becomes a neutral phrase; surnames are left to the leftover report.
            neutral = "a senior central bank official" if p.role == "governor" else "a senior politician"
            pairs += [(v, neutral, "person") for v in p.variants if " " in v]
            continue
        q = _counterpart(p, b, d)
        for v in p.variants:
            if q is None:
                rep = {"head_of_state": "the head of state", "head_of_government": "the head of government",
                       "governor": "the Governor"}[p.role]
            else:
                rep = q.name if v == p.name or " " in v else _surname(q.name)
            pairs.append((v, rep, "person"))
    gov = b.person_at("governor", d)
    for s in speakers:                # speech authors not in Wikidata's governor list
        if s and not any(s == v for v, _, _ in pairs):
            pairs += [(s, gov.name if gov else "the Governor", "person")]
            if len(_surname(s)) > 3:
                pairs.append((_surname(s), _surname(gov.name) if gov else "the Governor", "person"))
    seen, out = set(), []
    for t, r, c in sorted(pairs, key=lambda x: -len(x[0])):
        if t and t not in seen and t != r:
            seen.add(t)
            out.append((t, r, c))
    return out


def _any_case(term: str, category: str) -> bool:
    """Acronyms (US, UK, BCRA, ARS) match only as written: in lower case "us" is a word."""
    if term.isupper() or len(term) <= 3:
        return False
    return " " in term or category.split(":")[0] in ("country", "demonym", "city", "central_bank")


PROTECTED = ("US dollar", "U.S. dollar", "US dollars", "U.S. dollars", "US Federal Reserve")
# The Fed is world context in every dossier, but in a US dossier it names the country.
PROTECTED_FOR_US = PROTECTED[:4]


def rewrite(text: str, pairs: list[tuple[str, str, str]], protected: tuple[str, ...] = PROTECTED
            ) -> tuple[str, dict]:
    """Replace every A term in one pass (so a replacement is never replaced again).
    "US dollar" is the reference currency in every dossier and is never touched."""
    if not pairs:
        return text, {}
    for i, ph in enumerate(protected):
        text = text.replace(ph, f"\x00{i}\x00")
    # Names, places and multi-word terms match in any case ("Daniel Arap Moi", "KENYA" in
    # speech headings). Single-word person names match as written or in capitals only,
    # so a surname that is also a word is not replaced in lower case.
    lookup = {t: (r, c) for t, r, c in pairs}
    folded = {t.casefold(): (r, c) for t, r, c in pairs if _any_case(t, c)}
    alts = []
    for t, _, c in pairs:
        alts.append(f"(?i:{re.escape(t)})" if _any_case(t, c) else re.escape(t) + "|" + re.escape(t.upper()))
    pattern = re.compile(r"(?<![\w])(" + "|".join(alts) + r")(?![\w])")
    counts: dict[str, int] = {}

    def sub(m: re.Match) -> str:
        hit = m.group(1)
        found = lookup.get(hit) or folded.get(hit.casefold()) or next(
            (v for t, v in lookup.items() if t.upper() == hit or re.fullmatch(re.escape(t), hit, flags=re.I)), None)
        if found is None:             # Unicode case folding that re and str disagree on
            return hit
        r, c = found
        counts[c] = counts.get(c, 0) + 1
        return r.upper() if hit not in lookup and hit.isupper() else r      # "KENYA" -> "GHANA"

    out = pattern.sub(sub, text)
    for r in {r for _, r, _ in pairs if r.endswith("s")}:      # "the Philippines's" -> "the Philippines'"
        out = out.replace(r + "'s", r + "'").replace(r + "\u2019s", r + "\u2019")
    for i, ph in enumerate(protected):
        out = out.replace(f"\x00{i}\x00", ph)
    return out, counts


def _terms(c: CountryNames) -> set[str]:
    return set(c.names) | set(c.demonyms) | {c.capital} | set(c.cities) | set(c.central_bank) \
        | set(c.cb_acronyms) | {v for p in c.people for v in p.variants if " " in v}


def leftovers(text: str, a: CountryNames, b: CountryNames | None = None) -> dict[str, int]:
    """A's identifying terms still in the text (case-insensitive), for the plausibility report.
    Terms B shares (Elizabeth II for Canada, a governor who later moved) do not count."""
    terms = _terms(a) - (_terms(b) if b else set())
    # mask what is meant to be there: the reference currency, and B's inserted names
    # ("Reserve Bank of Zimbabwe" contains South Africa's "Reserve Bank")
    for t in sorted(set(PROTECTED_FOR_US) | (_terms(b) if b else set()), key=len, reverse=True):
        if t and len(t) > 3:
            text = re.sub(r"(?<![\w])" + re.escape(t) + r"(?![\w])", " ", text,
                          flags=0 if t.isupper() else re.I)
    found = {}
    for t in sorted(t for t in terms if t and (len(t) > 3 or (t.isupper() and len(t) == 3))):
        n = len(re.findall(r"(?<![\w])" + re.escape(t) + r"(?![\w])", text, flags=0 if t.isupper() else re.I))
        if n:
            found[t] = n
    return found


def transplant(record: dict, label: str) -> dict:
    names = load()
    a, b = names[record["iso2"]], names[label]
    d = date.fromisoformat(record["forecast_date"])
    speakers = sorted({e["note"].split(";", 1)[1].strip() for e in record["evidence"]
                       if e.get("section") == "speeches" and ";" in e.get("note", "")})
    text, counts = rewrite(record["text"], mapping(a, b, d, speakers),
                           PROTECTED_FOR_US if a.iso2 == "US" else PROTECTED)
    return {"id": f"{record['id']}@{label}", "evidence_id": record["id"], "evidence_iso2": record["iso2"],
            "label_iso2": label, "forecast_date": record["forecast_date"], "text": text,
            "replaced": counts, "leftovers": leftovers(text, a, b),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def transplant_all(dossiers: Path = OUT_DIR / "dossiers" / "dossiers.jsonl", folder: Path = FOLDER) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    lines, manifest = [], {}
    with open(dossiers, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            for label in labels_for(rec["iso2"], date.fromisoformat(rec["forecast_date"])):
                t = transplant(rec, label)
                lines.append(json.dumps(t, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
                manifest[t["id"]] = t["sha256"]
    body = "\n".join(lines) + "\n"
    (folder / "transplants.jsonl").write_text(body, encoding="utf-8", newline="\n")
    summary = {"count": len(manifest), "k": K, "pool": POOL,
               "sha256_jsonl": hashlib.sha256(body.encode("utf-8")).hexdigest(), "transplants": manifest}
    (folder / "manifest.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n",
                                          encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    s = transplant_all()
    print(f"{s['count']} transplants")

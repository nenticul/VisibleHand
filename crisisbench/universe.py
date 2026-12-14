"""The 80-country universe.

Selection rule, fixed on 14 December 2026 before any label or forecast was examined:

1. VisibleHand's 44 seed countries (core/worldstate/registry.py UNIVERSE), kept for
   continuity with the existing platform. They were hand-picked, partly for having
   had crises, so every headline result is also reported on group 2 alone.
2. The 36 largest economies by 1999 GDP in current US dollars among countries that,
   in 1999, had GNI per capita below the World Bank's high-income threshold for
   fiscal 2001 (US$9,266), a population of at least 1 million, and IMF membership.

Rule 2 uses only information available before the panel starts in 2000, so the
universe is not selected on the outcomes it is used to forecast. IMF membership
excludes Cuba and the Federal Republic of Yugoslavia (Serbia, admitted December
2000), whose WEO coverage is missing. The 1999 figures are frozen in
data/wb_1999_snapshot.json so the rule can be re-derived offline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from crisisbench import PACKAGE_DIR

HIGH_INCOME_THRESHOLD_FY2001 = 9266
MIN_POPULATION = 1_000_000
RULE_COUNT = 36
NOT_IMF_MEMBERS_1999 = {"CU", "RS"}

SNAPSHOT_PATH = PACKAGE_DIR / "data" / "wb_1999_snapshot.json"


@dataclass(frozen=True)
class Country:
    iso2: str
    iso3: str
    name: str
    gw: int    # Gleditsch & Ward code (UCDP)
    cow: int   # Correlates of War code (Powell & Thyne)
    group: str  # "visiblehand" or "rule"


# iso2, iso3, name, GW, COW. GW and COW differ only for Germany (260/255) and Yemen (678/679).
_VISIBLEHAND = [
    ("AR", "ARG", "Argentina", 160, 160), ("AU", "AUS", "Australia", 900, 900),
    ("BD", "BGD", "Bangladesh", 771, 771), ("BR", "BRA", "Brazil", 140, 140),
    ("CA", "CAN", "Canada", 20, 20), ("CH", "CHE", "Switzerland", 225, 225),
    ("CL", "CHL", "Chile", 155, 155), ("CN", "CHN", "China", 710, 710),
    ("CO", "COL", "Colombia", 100, 100), ("DE", "DEU", "Germany", 260, 255),
    ("EG", "EGY", "Egypt", 651, 651), ("ES", "ESP", "Spain", 230, 230),
    ("ET", "ETH", "Ethiopia", 530, 530), ("FR", "FRA", "France", 220, 220),
    ("GB", "GBR", "United Kingdom", 200, 200), ("GH", "GHA", "Ghana", 452, 452),
    ("GR", "GRC", "Greece", 350, 350), ("HU", "HUN", "Hungary", 310, 310),
    ("ID", "IDN", "Indonesia", 850, 850), ("IN", "IND", "India", 750, 750),
    ("IT", "ITA", "Italy", 325, 325), ("JP", "JPN", "Japan", 740, 740),
    ("KE", "KEN", "Kenya", 501, 501), ("KR", "KOR", "South Korea", 732, 732),
    ("LB", "LBN", "Lebanon", 660, 660), ("LK", "LKA", "Sri Lanka", 780, 780),
    ("MA", "MAR", "Morocco", 600, 600), ("MX", "MEX", "Mexico", 70, 70),
    ("MY", "MYS", "Malaysia", 820, 820), ("NG", "NGA", "Nigeria", 475, 475),
    ("NL", "NLD", "Netherlands", 210, 210), ("PE", "PER", "Peru", 135, 135),
    ("PH", "PHL", "Philippines", 840, 840), ("PK", "PAK", "Pakistan", 770, 770),
    ("PL", "POL", "Poland", 290, 290), ("RU", "RUS", "Russia", 365, 365),
    ("SA", "SAU", "Saudi Arabia", 670, 670), ("TH", "THA", "Thailand", 800, 800),
    ("TR", "TUR", "Turkey", 640, 640), ("UA", "UKR", "Ukraine", 369, 369),
    ("US", "USA", "United States", 2, 2), ("VE", "VEN", "Venezuela", 101, 101),
    ("VN", "VNM", "Vietnam", 816, 816), ("ZA", "ZAF", "South Africa", 560, 560),
]

_RULE = [
    ("IR", "IRN", "Iran", 630, 630), ("CZ", "CZE", "Czechia", 316, 316),
    ("DZ", "DZA", "Algeria", 615, 615), ("IQ", "IRQ", "Iraq", 645, 645),
    ("LY", "LBY", "Libya", 620, 620), ("RO", "ROU", "Romania", 360, 360),
    ("UY", "URY", "Uruguay", 165, 165), ("HR", "HRV", "Croatia", 344, 344),
    ("TN", "TUN", "Tunisia", 616, 616), ("DO", "DOM", "Dominican Republic", 42, 42),
    ("SK", "SVK", "Slovakia", 317, 317), ("EC", "ECU", "Ecuador", 130, 130),
    ("CI", "CIV", "Cote d'Ivoire", 437, 437), ("GT", "GTM", "Guatemala", 90, 90),
    ("OM", "OMN", "Oman", 698, 698), ("UZ", "UZB", "Uzbekistan", 704, 704),
    ("KZ", "KAZ", "Kazakhstan", 705, 705), ("SY", "SYR", "Syria", 652, 652),
    ("CR", "CRI", "Costa Rica", 94, 94), ("BG", "BGR", "Bulgaria", 355, 355),
    ("TZ", "TZA", "Tanzania", 510, 510), ("BY", "BLR", "Belarus", 370, 370),
    ("PA", "PAN", "Panama", 95, 95), ("CM", "CMR", "Cameroon", 471, 471),
    ("SV", "SLV", "El Salvador", 92, 92), ("LT", "LTU", "Lithuania", 368, 368),
    ("SD", "SDN", "Sudan", 625, 625), ("JM", "JAM", "Jamaica", 51, 51),
    ("PY", "PRY", "Paraguay", 150, 150), ("MM", "MMR", "Myanmar", 775, 775),
    ("BO", "BOL", "Bolivia", 145, 145), ("JO", "JOR", "Jordan", 663, 663),
    ("YE", "YEM", "Yemen", 678, 679), ("LV", "LVA", "Latvia", 367, 367),
    ("ZW", "ZWE", "Zimbabwe", 552, 552), ("TT", "TTO", "Trinidad and Tobago", 52, 52),
]

COUNTRIES: tuple[Country, ...] = tuple(
    [Country(*row, group="visiblehand") for row in _VISIBLEHAND]
    + [Country(*row, group="rule") for row in _RULE]
)
BY_ISO2 = {c.iso2: c for c in COUNTRIES}
BY_GW = {c.gw: c for c in COUNTRIES}
BY_COW = {c.cow: c for c in COUNTRIES}


def derive_rule_countries(exclude: set[str], snapshot_path=SNAPSHOT_PATH) -> list[str]:
    """Re-derive rule 2 from the frozen 1999 snapshot, in descending order of 1999 GDP."""
    snap = json.loads(snapshot_path.read_text(encoding="utf-8"))["countries"]
    eligible = [
        (iso2, row["gdp_1999_usd"])
        for iso2, row in snap.items()
        if iso2 not in exclude
        and iso2 not in NOT_IMF_MEMBERS_1999
        and row["gdp_1999_usd"] is not None
        and row["gni_pc_1999_usd"] is not None
        and row["gni_pc_1999_usd"] < HIGH_INCOME_THRESHOLD_FY2001
        and (row["pop_1999"] or 0) >= MIN_POPULATION
    ]
    eligible.sort(key=lambda kv: -kv[1])
    return [iso2 for iso2, _ in eligible[:RULE_COUNT]]

"""Transplant generator: names swapped as of the date, nothing later inserted, nothing re-replaced."""

from datetime import date

from crisisbench.names import CountryNames, Person
from crisisbench.transforms import transplant as tg

FAR = date(2100, 1, 1)
A = CountryNames("AR", ["Argentina", "Argentine Republic"], ["Argentine", "Argentinian"], "Buenos Aires",
                 ["Córdoba", "Rosario"], ["Central Bank of Argentina"], [(1900, "Argentine peso", "ARS")],
                 [Person("Fernando de la Rúa", "head_of_state", date(1999, 12, 10), date(2001, 12, 21),
                         ["Fernando de la Rúa", "Rúa"]),
                  Person("Néstor Kirchner", "head_of_state", date(2003, 5, 25), date(2007, 12, 10),
                         ["Néstor Kirchner", "Kirchner"]),
                  Person("Javier Milei", "head_of_state", date(2023, 12, 10), FAR, ["Javier Milei", "Milei"])])
B = CountryNames("UY", ["Uruguay"], ["Uruguayan"], "Montevideo", ["Salto"], ["Central Bank of Uruguay"],
                 [(1900, "Uruguayan peso", "UYU")],
                 [Person("Jorge Batlle", "head_of_state", date(2000, 3, 1), date(2005, 3, 1),
                         ["Jorge Batlle", "Batlle"]),
                  Person("Tabaré Vázquez", "head_of_state", date(2005, 3, 1), date(2010, 3, 1),
                         ["Tabaré Vázquez", "Vázquez"])])


def test_names_swapped_as_they_stood_on_the_date():
    text = ("Argentina's economy: the Argentine peso fell; President Néstor Kirchner said Buenos Aires "
            "and Rosario would recover. The Central Bank of Argentina sold pesos. Kirchner resigned.")
    out, counts = tg.rewrite(text, tg.mapping(A, B, date(2008, 1, 1)))
    assert out == ("Uruguay's economy: the Uruguayan peso fell; President Tabaré Vázquez said Montevideo "
                   "and Montevideo would recover. The Central Bank of Uruguay sold pesos. Vázquez resigned.")
    assert counts["person"] == 2 and counts["country"] == 1


def test_no_later_leader_is_inserted_or_needed():
    pairs = tg.mapping(A, B, date(2008, 1, 1))
    # took office after the date: never mapped to one of B's leaders (that would leak B's
    # future), only to a neutral phrase, in case the text names him in another job
    assert dict((t, r) for t, r, _ in pairs)["Javier Milei"] == "a senior politician"
    # de la Rúa (to 2001) maps to Uruguay's president at the middle of his term, not a later one
    assert dict((t, r) for t, r, _ in pairs)["Fernando de la Rúa"] == "Jorge Batlle"


def test_replacements_are_not_replaced_again():
    a = CountryNames("XA", ["Alpha"], [], "", [], [], [], [])
    b = CountryNames("XB", ["Beta"], [], "", [], [], [], [])
    out, _ = tg.rewrite("Alpha and Beta", tg.mapping(a, b, date(2010, 1, 1)) + [("Beta", "Gamma", "country")])
    assert out == "Beta and Gamma"            # the inserted "Beta" is not turned into "Gamma"
    out, _ = tg.rewrite("Alpha and Beta", tg.mapping(a, b, date(2010, 1, 1)))
    assert out == "Beta and Beta"


def test_whole_words_only_and_leftovers_reported():
    out, _ = tg.rewrite("Argentinas pro-Argentina Argentina-born Argentina.", tg.mapping(A, B, date(2010, 1, 1)))
    assert out == "Argentinas pro-Uruguay Uruguay-born Uruguay."
    assert tg.leftovers("still ARGENTINA here", A) == {"Argentina": 1}
    out, _ = tg.rewrite("KENYA, argentina and ARGENTINA; let us see", tg.mapping(A, B, date(2010, 1, 1)))
    assert out == "KENYA, Uruguay and URUGUAY; let us see"


def test_us_dollar_is_never_swapped():
    a = CountryNames("EC", ["Ecuador"], [], "", [], [], [(2000, "US dollar", "USD")], [])
    out, _ = tg.rewrite("Ecuador uses the US dollar.", tg.mapping(a, B, date(2010, 1, 1)))
    assert out == "Uruguay uses the US dollar."


def test_articles_and_the_reference_currency():
    us = CountryNames("US", ["United States", "US"], ["American"], "", [], [], [(1900, "US dollar", "USD")], [])
    nl = CountryNames("NL", ["Netherlands"], ["Dutch"], "", [], [], [(1999, "euro", "EUR")], [])
    out, _ = tg.rewrite("The United States and the US dollar: the United States' US policy.",
                        tg.mapping(us, nl, date(2010, 1, 1)))
    assert out == "The Netherlands and the US dollar: the Netherlands' the Netherlands policy."
    out, _ = tg.rewrite("Argentina's banks", tg.mapping(A, nl, date(2010, 1, 1)))
    assert out == "the Netherlands' banks"


def test_central_bank_acronyms_and_the_fed():
    za = CountryNames("ZA", ["South Africa"], ["South African"], "", [], ["South African Reserve Bank", "Reserve Bank"],
                      [], [], ["SARB"])
    zw = CountryNames("ZW", ["Zimbabwe"], ["Zimbabwean"], "", [], ["Reserve Bank of Zimbabwe"], [], [], ["RBZ"])
    out, _ = tg.rewrite("The SARB and the South African Reserve Bank.", tg.mapping(za, zw, date(2010, 1, 1)))
    assert out == "The RBZ and the Reserve Bank of Zimbabwe."
    assert tg.leftovers(out, za, zw) == {}            # "Reserve Bank" inside B's own bank name
    assert tg.leftovers("SARB said", za, zw) == {"SARB": 1}
    us = CountryNames("US", ["United States"], ["American"], "", [], ["Federal Reserve"], [], [], [])
    pairs = tg.mapping(us, zw, date(2010, 1, 1))
    assert tg.rewrite("the US Federal Reserve", pairs)[0] == "the US Federal Reserve"       # world context
    assert tg.rewrite("the US Federal Reserve", pairs, tg.PROTECTED_FOR_US)[0] == "the Reserve Bank of Zimbabwe"


def test_us_fed_phrases_with_the_article():
    us = CountryNames("US", ["United States", "U.S.", "US"], ["American"], "", [], ["Federal Reserve System",
                      "Federal Reserve"], [], [], [])
    au = CountryNames("AU", ["Australia"], ["Australian"], "", [], ["Reserve Bank of Australia"], [], [], ["RBA"])
    out, _ = tg.rewrite("Board of Governors of the U.S. Federal Reserve System; the U.S. economy.",
                        tg.mapping(us, au, date(2009, 1, 1)), tg.PROTECTED_FOR_US)
    assert out == "Board of Governors of the Reserve Bank of Australia; Australia economy."

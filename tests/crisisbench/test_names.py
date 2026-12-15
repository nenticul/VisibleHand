"""Name tables: Wikidata date precision and label fallbacks."""

from datetime import date

from crisisbench.names import _d
from crisisbench.wikidata_people import _label


def test_year_and_month_precision_dates():
    far = date(2100, 1, 1)
    assert _d("1998-00-00T00:00:00Z", far) == date(1998, 1, 1)
    assert _d("1998-00-00T00:00:00Z", far, end=True) == date(1998, 12, 31)
    assert _d("2000-02-00T00:00:00Z", far, end=True) == date(2000, 2, 29)
    assert _d("2001-05-07T00:00:00Z", far) == date(2001, 5, 7)
    assert _d("", far) == far and _d(None, far, end=True) == far


def test_label_falls_back_to_mul_then_wikipedia_title():
    assert _label({"labels": {"en": {"value": "Gordon Brown"}}}) == "Gordon Brown"
    assert _label({"labels": {"mul": {"value": "Fernando de la Rúa"}}}) == "Fernando de la Rúa"
    assert _label({"labels": {}, "sitelinks": {"enwiki": {"title": "John Smith (politician)"}}}) == "John Smith"
    assert _label({}) == ""

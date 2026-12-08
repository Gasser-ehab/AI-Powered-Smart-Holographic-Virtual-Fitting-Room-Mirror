import pytest

from fashion_nlu.preprocessing.values import ValueNormalizer, words_to_number

N = ValueNormalizer()


@pytest.mark.parametrize("label,surface,expected", [
    ("CATEGORY", "Tees", "t-shirt"),
    ("CATEGORY", "T-Shirts", "t-shirt"),
    ("CATEGORY", "tshirt", "t-shirt"),
    ("CATEGORY", "these jeans", "jeans"),
    ("CATEGORY", "a pair of trainers", "sneakers"),
    ("CATEGORY", "dresses", "dress"),
    ("COLOR", "Gray", "grey"),
    ("COLOR", "dark blue", "navy"),
    ("COLOR", "darker", "darker"),
    ("STYLE", "slim-fit", "slim"),
    ("STYLE", "baggy", "oversized"),
    ("SIZE", "extra large", "XL"),
    ("SIZE", "a size up", "larger"),
    ("SIZE", "size M", "M"),
    ("SIZE", "size 42", "42"),
    ("PRICE_RELATIVE", "cheaper", "lower"),
    ("PRICE_RELATIVE", "pricier", "higher"),
    ("ITEM_REFERENCE", "this one", "current"),
    ("ITEM_REFERENCE", "the other one", "other"),
    ("ITEM_REFERENCE", "these", None),  # deliberately left to the annotator
    ("PREFERENCE", "don't like", "dislike"),
    ("PREFERENCE", "DON’T LIKE", "dislike"),
    ("ATTRIBUTE_TARGET", "this colour", "color"),
    ("SEASON", "fall", "autumn"),
    ("COLOR", "chartreuse", None),
])
def test_categorical_and_relative_values(label, surface, expected):
    assert N.normalize(label, surface) == expected


@pytest.mark.parametrize("surface,expected", [
    ("1000 pounds", {"amount": 1000, "currency": "EGP"}),
    ("1,000 LE", {"amount": 1000, "currency": "EGP"}),
    ("1.5k", {"amount": 1500, "currency": "EGP"}),
    ("$50", {"amount": 50, "currency": "USD"}),
    ("49.99 dollars", {"amount": 49.99, "currency": "USD"}),
    ("five hundred pounds", {"amount": 500, "currency": "EGP"}),
    ("a thousand", {"amount": 1000, "currency": "EGP"}),
    ("300 euros", {"amount": 300, "currency": "EUR"}),
    ("a budget", None),
    ("cheap", None),
])
def test_price_parsing(surface, expected):
    assert N.normalize("PRICE_MAX", surface) == expected


@pytest.mark.parametrize("surface,expected", [
    ("second", 2), ("the 2nd one", 2), ("7th", 7), ("the last one", -1),
    ("number 3", 3), ("#4", 4), ("option two", 2), ("the one", None),
])
def test_ordinal_parsing(surface, expected):
    assert N.normalize("ITEM_POSITION", surface) == expected


def test_words_to_number():
    assert words_to_number("two thousand five hundred".split()) == 2500
    assert words_to_number(["twenty", "five"]) == 25
    assert words_to_number(["purple"]) is None


def test_unknown_label_raises():
    with pytest.raises(KeyError):
        N.normalize("NOT_A_SLOT", "x")


def test_these_those_in_context():
    from fashion_nlu.preprocessing.values import ValueNormalizer
    n = ValueNormalizer()
    t = "what goes with these chinos?"
    assert n.normalize_in_context("ITEM_REFERENCE", t, 15, 20) == "current"
    t = "compare these"
    assert n.normalize_in_context("ITEM_REFERENCE", t, 8, 13) == "all"
    t = "i like those"
    assert n.normalize_in_context("ITEM_REFERENCE", t, 7, 12) == "all"
    assert n.normalize_in_context("COLOR", "a red shirt", 2, 5) == "red"

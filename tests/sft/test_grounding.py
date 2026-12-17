from mas_deepr_eden.sft.grounding import find_in_evidence, normalize, numbers_in


def test_numbers_in() -> None:
    text = "In 1863, 8,491,079 people; see https://x.org/1999 and 3.5 km, 5th."
    assert numbers_in(text) == {"1863", "8491079", "3.5"}


def test_normalize_folds_accents_entities_and_articles() -> None:
    assert normalize("The Chédiak&#039;s  8,491,079!") == "chediak s 8491079"


def test_find_in_evidence() -> None:
    evidence = "Hold That Woman! is a 1940 film directed by Sam Newfield."
    assert find_in_evidence("Sam Newfield", evidence) == "exact"
    assert find_in_evidence("Newfield, Sam", evidence) == "words"
    assert find_in_evidence("Lars von Trier", evidence) is None
    assert find_in_evidence("yes", evidence) is None
    assert find_in_evidence("", evidence) is None

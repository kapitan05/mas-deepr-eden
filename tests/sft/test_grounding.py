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


def test_evidence_numbers_glued_and_id_years() -> None:
    from mas_deepr_eden.sft.grounding import evidence_numbers

    nums = evidence_numbers(
        "aged55-56; doi 10.1029/2018GL079548; 10.5840/beq201222220; jbee20141113"
    )
    assert {"55", "56", "2018", "2012", "2014", "079548"} <= nums
    assert "1222" not in nums  # only a leading year of a longer run


def test_unsupported_numbers_doi_and_year_in_id() -> None:
    from mas_deepr_eden.sft.grounding import unsupported_numbers
    from mas_deepr_eden.sft.schema import SFTRecord

    def rec(evidence: str, finding: str) -> SFTRecord:
        return SFTRecord.model_validate(
            {
                "record_id": "q#s0:regen:browser:0",
                "question_id": "q",
                "source": "s",
                "role": "browser",
                "origin": "regen",
                "teacher_model": "t",
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "find it"},
                    {"role": "tool", "content": evidence, "tool_call_id": "c"},
                    {"role": "assistant", "content": finding},
                ],
            }
        )

    shown = '[{"url": "https://doi.org/10.1007/s10551-006-9026-4", "snippet": "x"}]'
    # year of the paper only inside the shown DOI: fine
    ok = rec(
        '[{"url": "https://doi.org/10.1029/2018GL079548", "snippet": "rain"}]',
        "Rain fell (2018), doi:10.1029/2018GL079548.",
    )
    assert unsupported_numbers(ok) == set()
    # a shown DOI written out in the finding: its digits are fine
    assert unsupported_numbers(rec(shown, "See 10.1007/s10551-006-9026-4.")) == set()
    # a DOI the evidence never showed still counts
    assert unsupported_numbers(rec(shown, "See 10.1007/s10551-007-1111-4.")) == {
        "007",
        "1111",
    }
    # memory facts still count
    assert unsupported_numbers(rec(shown, "WWI ran 1914-1918.")) == {"1914", "1918"}

from mas_deepr_eden.data.extra_sources import (
    bioasq_questions,
    parse_bioasq_answer,
    twowiki_questions,
)


def test_parse_bioasq_answer_shapes() -> None:
    assert parse_bioasq_answer("['spleen tyrosine kinase']") == [
        ["spleen tyrosine kinase"]
    ]
    assert parse_bioasq_answer("[['RA', 'Rheumatoid Arthritis'], ['MS']]") == [
        ["RA", "Rheumatoid Arthritis"],
        ["MS"],
    ]
    assert parse_bioasq_answer("not a list") == []
    assert parse_bioasq_answer(None) == []


def test_bioasq_factoid_and_list() -> None:
    factoid = bioasq_questions(
        [
            {
                "id": "a1",
                "question": "Which enzyme?",
                "answer": "[['SYK', 'spleen tyrosine kinase']]",
            }
        ],
        qtype="factoid",
    )
    assert factoid[0].answer == "SYK"
    assert factoid[0].answer_aliases == ["spleen tyrosine kinase"]
    assert factoid[0].source == "bioasq" and factoid[0].split in ("train", "val")
    listed = bioasq_questions(
        [
            {"id": "b1", "question": "List genes.", "answer": "[['CLOCK'], ['BMAL1']]"},
            {"id": "b2", "question": "Empty?", "answer": "[]"},
        ],
        qtype="list",
    )
    assert [q.answer for q in listed] == ["CLOCK; BMAL1"]


def test_twowiki_drops_yes_no() -> None:
    rows = [
        {"id": "1", "question": "Same country?", "answer": "no", "type": "comparison"},
        {
            "id": "2",
            "question": "Who is the father of X?",
            "answer": "Y",
            "type": "compositional",
        },
    ]
    qs = twowiki_questions(rows)
    assert [q.question_id for q in qs] == ["2wiki-2"]
    assert qs[0].split == "train" and qs[0].metadata["type"] == "compositional"

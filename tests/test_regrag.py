import json

import numpy as np
import pytest

from regrag import audit, corpus, evaluate
from regrag.answer import Claim, Draft, answer, check, prompt
from regrag.corpus import Passage, pack, parse
from regrag.retrieval import BM25, Retriever, fuse

HTML = """<html><body>
<div class="eli-subdivision" id="art_7"><p class="oj-ti-art">Article 7</p>
 <div class="eli-title"><p class="oj-sti-art">Backups</p></div>
 <div id="007.001"><p class="oj-normal">1.\u00a0\u00a0Firms shall keep backups:</p>
  <table><tr><td><p class="oj-normal">(a)</p></td><td><p class="oj-normal">every day;</p></td></tr></table></div>
 <div id="007.002"><p class="oj-normal">2. Backups shall be tested.</p></div></div>
<div class="eli-subdivision" id="art_8"><p class="oj-ti-art">Article 8</p>
 <div class="eli-title"><p class="oj-sti-art">Entry into force</p></div>
 <p class="oj-normal">This Regulation applies from 2025.</p></div>
</body></html>"""


class FakeDense:
    """Returns fixed scores, so the tests need no model download."""

    def __init__(self, scores):
        self.values = np.array(scores, dtype=float)

    def scores(self, query):
        return self.values


@pytest.fixture
def passages():
    return parse("32022R2554", HTML)


def test_parse_keeps_article_paragraph_and_points(passages):
    assert [p.citation for p in passages] == ["DORA, Article 7(1)", "DORA, Article 7(2)", "DORA, Article 8"]
    assert passages[0].text == "Firms shall keep backups: (a) every day;"
    assert passages[0].title == "Backups"
    assert len({p.id for p in passages}) == 3


def test_pack_repeats_the_lead_in_and_loses_nothing():
    parts = ["Firms shall:"] + [f"({i}) " + "word " * 9 + str(i) for i in range(6)]
    packed = pack(parts, max_words=30)
    assert len(packed) > 1
    assert all(p.startswith("Firms shall:") for p in packed)
    assert all(any(part in p for p in packed) for part in parts)


def test_pack_empty():
    assert pack([]) == []


def test_bm25_prefers_the_rarer_term():
    scores = BM25(["data data backup", "data rule", "data law"]).scores("backup data")
    assert scores.argmax() == 0
    assert BM25(["a b"]).scores("missing").tolist() == [0]


def test_fusion_rewards_agreement():
    scores = fuse([np.array([1, 0, 2]), np.array([1, 2, 0])])
    assert scores.argmax() == 1


def test_search_modes(passages):
    retriever = Retriever(passages, dense=FakeDense([0, 0, 1]))
    assert retriever.search("tested", 1, "bm25")[0].paragraph == "2"
    assert retriever.search("tested", 1, "dense")[0].article == "8"
    assert len(retriever.search("tested", 2)) == 2
    with pytest.raises(ValueError):
        retriever.search("tested", mode="magic")


def test_true_quote_is_kept_and_cited(passages):
    draft = Draft(answerable=True, claims=[Claim(text="Test them.", passage=2, quote="Backups  shall be TESTED.")])
    result = check(draft, passages)
    assert result.status == "answered"
    assert result.claims[0][1] == "DORA, Article 7(2)"


@pytest.mark.parametrize("number, quote", [
    (2, "Backups shall be tested weekly."),  # invented wording
    (1, "Backups shall be tested."),         # real wording, wrong passage
    (9, "Backups shall be tested."),         # passage does not exist
    (0, "Backups shall be tested."),
    (2, "Backups"),                          # too short to prove anything
])
def test_bad_quotes_are_rejected(passages, number, quote):
    result = check(Draft(answerable=True, claims=[Claim(text="x", passage=number, quote=quote)]), passages)
    assert (result.status, result.claims, result.rejected) == ("rejected", [], ["x"])


def test_unanswerable_question_returns_nothing(passages):
    result = answer("Who won the match?", passages, generate=lambda q, p: Draft(answerable=False, claims=[]))
    assert result.status == "not_found"


def test_prompt_numbers_match_the_passages(passages):
    text = prompt("Why?", passages)
    assert "[2] DORA, Article 7(2) (Backups)" in text and text.endswith("Question: Why?")


def test_audit_chain_detects_changes(tmp_path):
    log = tmp_path / "log.jsonl"
    for i in range(3):
        audit.append(log, {"question": f"é {i}"})
    assert audit.verify(log) is None
    lines = log.read_text(encoding="utf-8").splitlines()

    edited = json.loads(lines[1])
    edited["event"]["question"] = "changed"
    log.write_text("\n".join([lines[0], json.dumps(edited), lines[2]]), encoding="utf-8")
    assert audit.verify(log) == 2

    log.write_text("\n".join([lines[0], lines[2]]), encoding="utf-8")  # a record removed
    assert audit.verify(log) == 2


def test_evaluate_counts_ranks(passages):
    retriever = Retriever(passages, dense=FakeDense([3, 2, 1]))
    questions = [
        {"question": "a", "law": "DORA", "articles": ["7"]},
        {"question": "b", "law": "DORA", "articles": ["8"]},
        {"question": "c", "law": "GDPR", "articles": ["7"]},
    ]
    result = evaluate.evaluate(retriever, questions, "dense", k=3)
    assert result["hit@1"] == pytest.approx(1 / 3)
    assert result["hit@3"] == pytest.approx(2 / 3)
    assert result["MRR"] == pytest.approx((1 + 1 / 3) / 3)
    assert result["missed"] == ["c"]


def test_passages_survive_saving(tmp_path, passages, monkeypatch):
    monkeypatch.setattr(corpus, "LAWS", {"32022R2554": "DORA"})
    monkeypatch.setattr(corpus, "download", lambda celex, folder: HTML)
    assert corpus.build(tmp_path) == passages == corpus.load(tmp_path)
    assert isinstance(passages[0], Passage)

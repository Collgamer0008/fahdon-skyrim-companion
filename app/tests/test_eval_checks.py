"""Unit tests for the rule-based answer checks used by the evals and the fine-tune dataset filter."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.evals.checks import check_answer, cited_tags, is_refusal, unsupported_names  # noqa: E402

EVIDENCE = "[L1] [Book \"Dwarves, v1\"]\nThe Dwemer vanished during the Battle of Red Mountain. Kagrenac built tools."


def test_citation_styles():
    assert cited_tags("They vanished [L1]. Tools too [L1, F2].") == ["L1", "F2"]
    assert cited_tags("They vanished【L5】 and [ L2].") == ["L5", "L2"]          # gpt-oss styles
    assert cited_tags("No tags here.") == []


def test_refusals_in_fahdon_voice():
    assert is_refusal("I’m not sure what the Dwemer ate for breakfast.")          # curly apostrophe
    assert is_refusal("The books I have don't say, friend.")
    assert is_refusal("I only know Skyrim and your journey, so I can't tell you about France.")
    assert not is_refusal("The Dwemer vanished during the Battle of Red Mountain [L1].")


def test_unsupported_names_flags_inventions_only():
    good = "The Dwemer vanished at the Battle of Red Mountain [L1]. Scholars still argue about it."
    bad = "The Dwemer vanished when Lord Vivec and Sotha Sil stopped Kagrenac [L1]."
    assert unsupported_names(good, EVIDENCE) == []
    assert unsupported_names(bad, EVIDENCE) == ["Lord Vivec", "Sotha Sil"]
    assert unsupported_names("Kagrenac's tools were strange [L1].", EVIDENCE) == []   # possessive


def test_check_answer_rules():
    r = check_answer("**Dwemer**: gone [L7]. According to the evidence they vanished.", valid_tags={"L1"},
                     evidence=EVIDENCE, must_include=[["Red Mountain", "vanished"]], must_not=["Vivec"])
    assert r.invalid_tags == ["L7"] and r.markdown and r.banned_phrases == ["according to the evidence"]
    assert not r.must_include_missing and not r.must_not_hits


def test_refusal_phrasings_seen_in_the_answer_eval():
    assert is_refusal("I don't see Lydia's favorite color mentioned in the records of your journey.")
    assert is_refusal("I don't have any records of what the Dwemer ate for breakfast.")
    assert is_refusal("I don’t see a population figure for Whiterun in 4E 201 in the data I have.")
    assert not is_refusal("I don't see why not: the Dwemer built Blackreach [L1].")

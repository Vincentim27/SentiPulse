"""
tests/test_preprocessing.py
===========================
Unit tests for backend.core.preprocessing.clean_text.
"""
from __future__ import annotations

from backend.core.preprocessing import clean_text


def test_negations_kept() -> None:
    assert "not" in clean_text("This is not good").split()
    assert "no" in clean_text("There is no reason").split()
    assert "never" in clean_text("It never works").split()
    assert "without" in clean_text("Broken without warning").split()
    assert "nor" in clean_text("Neither fast nor reliable").split()


def test_contractions_expanded() -> None:
    tokens_dont = clean_text("I don't love it").split()
    assert "not" in tokens_dont
    assert "love" in tokens_dont

    tokens_cant = clean_text("I can't stand this").split()
    assert "not" in tokens_cant
    assert "stand" in tokens_cant

    tokens_wont = clean_text("It won't start").split()
    assert "not" in tokens_wont
    assert "start" in tokens_wont

    tokens_didnt = clean_text("It didn't help").split()
    assert "not" in tokens_didnt
    assert "help" in tokens_didnt


def test_urls_stripped() -> None:
    cleaned = clean_text("Check https://example.com/foo and www.test.org/bar now")
    assert "http" not in cleaned
    assert "example" not in cleaned
    assert "test" not in cleaned
    assert "check" in cleaned.split()


def test_mentions_and_reddit_refs_stripped() -> None:
    cleaned = clean_text("Hey @user_123 look at r/python and u/dev_guy")
    assert "user" not in cleaned
    assert "python" not in cleaned
    assert "dev" not in cleaned
    assert "hey" in cleaned.split()
    assert "look" in cleaned.split()


def test_empty_and_whitespace() -> None:
    assert clean_text("") == ""
    assert clean_text("    \t\n  ") == ""
    assert clean_text("a b c") == ""


def test_non_ascii_does_not_crash() -> None:
    res = clean_text("Café résumé naïve 🚀🔥 not bad! 日本語")
    assert isinstance(res, str)
    tokens = res.split()
    assert "not" in tokens
    assert "bad" in tokens

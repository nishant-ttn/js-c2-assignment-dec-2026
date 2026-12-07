"""Tokenizer behaviour used by BM25 and the keyword relevance gate."""

from app.retrieval.search import tokenize


def test_related_word_forms_share_a_token():
    assert tokenize("approve") == tokenize("approval")
    assert tokenize("classified") == tokenize("classification")
    assert tokenize("purchase") == tokenize("purchases")


def test_stopwords_are_dropped_and_numbers_are_kept():
    assert tokenize("How many days of 7,500 USD") == ["many", "days", "7", "500", "usd"]


def test_unrelated_words_do_not_match():
    assert not set(tokenize("annual leave")) & set(tokenize("learning budget"))

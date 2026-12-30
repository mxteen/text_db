"""Text normalization and morphological analysis for sparse retrieval."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import List

import pymorphy3
import snowballstemmer

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[0-9a-zа-я]+")
_CYRILLIC_RE = re.compile(r"[а-я]")

_RU_STOPWORDS = frozenset("""
без более больше будет будто бы был была были было быть в вам вас вдруг ведь во вот
впрочем все всё всегда всего всех всю вы где да даже для до другой его ее её ей ему
если есть еще ещё же за зачем здесь и из или им иногда их к кажется как какая какой
когда конечно которая которые который куда ли лучше между меня мне много может можно
мой моя мы на над надо наконец нас не него нее неё ней нельзя нет ни нибудь никогда
ним них ничего но ну о об однако он она они оно опять от перед по под после потом
потому почти при про просто раз разве с сам сама сами само сейчас со совсем так такая
такой там тебя тем теперь то тогда того тоже только том тот ту туда тут ты у уж уже
хорошо хоть чего чем через что чтоб чтобы чуть эта эти этого этой этом этот эту я
""".split())

_EN_STOPWORDS = frozenset("""
a an and are as at be been being but by can could did do does doing for from had has
have having he her here hers him his how i if in into is it its itself just me more most
my no nor not of off on once only or other our ours out over own same she should so some
such than that the their theirs them then there these they this those through to too
under until up very was we were what when where which while who whom why will with would
you your yours
""".split())

_STOPWORDS = _RU_STOPWORDS | _EN_STOPWORDS
_STOP_LEMMAS = frozenset({
    "быть", "весь", "какой", "который", "мочь", "свой", "такой", "тот", "это", "этот",
})


@lru_cache(maxsize=1)
def _get_morph_analyzer() -> pymorphy3.MorphAnalyzer:
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=1)
def _get_english_stemmer():
    return snowballstemmer.stemmer("english")


def normalize_text(text: str) -> str:
    """Unicode-normalize text and collapse whitespace, preserving case."""
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = _CONTROL_RE.sub(" ", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def normalize_query(query: str) -> str:
    """Normalize a query before embedding and cache lookup."""
    return normalize_text(query)


def dedup_key(text: str) -> str:
    """Key used for exact duplicate detection across results."""
    return normalize_text(text).casefold()


def _normalize_sparse(text: str) -> str:
    return normalize_text(text).lower().replace("ё", "е")


@lru_cache(maxsize=65536)
def _cyrillic_lemmavariants(token: str) -> tuple[str, ...]:
    """Return up to three most likely normal forms for a Russian token.

    Context-free analysis is ambiguous: for example, "стали" is usually parsed
    as the verb "стать", while in a metallurgy corpus it often means "сталь".
    Indexing and querying with a few top variants preserves exact "сталь"
    matches without needing a domain-specific disambiguator.
    """
    try:
        parses = _get_morph_analyzer().parse(token)
    except Exception:
        return (token,)

    variants: List[str] = []
    for parse in parses:
        normal_form = parse.normal_form
        if normal_form not in variants:
            variants.append(normal_form)
        if len(variants) >= 3:
            break
    return tuple(variants or [token])


@lru_cache(maxsize=65536)
def lemmatize_token(token: str) -> str:
    """Return the most likely normalized form for a single lowercase token."""
    if not token:
        return token

    # Keep grades and designations such as 09Г2С, 316L, X80 intact.
    if any(ch.isdigit() for ch in token):
        return token

    if _CYRILLIC_RE.search(token):
        return _cyrillic_lemmavariants(token)[0]

    if token.isascii() and token.isalpha():
        return _get_english_stemmer().stemWord(token)

    return token


def _token_variants(token: str) -> tuple[str, ...]:
    if not any(ch.isdigit() for ch in token) and _CYRILLIC_RE.search(token):
        return _cyrillic_lemmavariants(token)
    return (lemmatize_token(token),)


def analyze(text: str) -> List[str]:
    """Tokenize, remove stop words and lemmatize text for BM25."""
    tokens = _TOKEN_RE.findall(_normalize_sparse(text))

    lemmas: List[str] = []
    for token in tokens:
        if token in _STOPWORDS:
            continue

        for lemma in _token_variants(token):
            if not lemma or lemma in _STOPWORDS or lemma in _STOP_LEMMAS:
                continue
            lemmas.append(lemma)

    return lemmas

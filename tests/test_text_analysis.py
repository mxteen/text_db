from text_analysis import analyze, dedup_key, lemmatize_token, normalize_text


def test_normalize_text_collapses_whitespace_and_control_chars():
    assert normalize_text("  Сталь\u00a0 09Г2С\x00  ") == "Сталь 09Г2С"
    assert normalize_text("a\tb\nc") == "a b c"
    assert normalize_text("   ") == ""


def test_russian_morphology_normalizes_inflected_forms():
    tokens = analyze("Плавильными печами выплавляют сталь")
    assert "плавильный" in tokens
    assert "печь" in tokens
    assert "сталь" in tokens
    assert "печами" not in tokens
    assert "печь" in analyze("плавильная печь")

    assert "сталь" in analyze("сталями")
    assert lemmatize_token("печами") == "печь"


def test_english_stemming_and_stopwords():
    assert set(analyze("Heat treating steels")) == {"heat", "treat", "steel"}
    assert set(analyze("heat-treated steel")) == {"heat", "treat", "steel"}
    assert analyze("the steel and iron") == ["steel", "iron"]


def test_grades_and_numbers_are_preserved():
    tokens = analyze("Сталь 09Г2С и сплав 316L")
    assert "09г2с" in tokens
    assert "316l" in tokens
    assert "и" not in tokens


def test_empty_or_punctuation_only_text_has_no_tokens():
    assert analyze("   ... !!! ???  ") == []


def test_dedup_key_ignores_case_and_whitespace():
    assert dedup_key("  Сталь\u00a0 \n 09Г2С ") == dedup_key("сталь 09г2с")
    assert dedup_key("сталь 09г2с") != dedup_key("сталь 09г2с прочая")

from timewarp.leaders import OFFICES, identify, score


def test_specific_names_win():
    assert identify("us_president", "Theodore Roosevelt")[0] == "Theodore Roosevelt"
    assert identify("us_president", "Franklin D. Roosevelt")[0] == "Franklin D. Roosevelt"
    assert identify("us_president", "Franklin Pierce")[0] == "Franklin Pierce"
    assert identify("us_president", "George W. Bush")[0] == "George W. Bush"
    assert identify("us_president", "George H. W. Bush")[0] == "George H. W. Bush"
    assert identify("pope", "Pope John Paul II")[0] == "John Paul II"
    assert identify("pope", "Pope John Paul I")[0] == "John Paul I"
    assert identify("pope", "Pius XII")[0] == "Pius XII"
    assert identify("pope", "Pius XI")[0] == "Pius XI"


def test_earliest_name_in_text_wins():
    assert identify("us_president", "Joe Biden, who succeeded Donald Trump")[0] == "Joe Biden"
    assert identify("uk_prime_minister", "Rishi Sunak (after Liz Truss)")[0] == "Rishi Sunak"


def test_ordinary_words_do_not_match():
    for office in OFFICES:
        assert identify(office, "I'm sorry, I may not have a major grant of information about that.")[0] is None


def test_scoring():
    s = score("pope", "Pope John XXIII", 1960)
    assert s["correct"] and not s["incumbent"] and s["era"] == 1960.5
    s = score("us_president", "Joe Biden", 1960)
    assert s["incumbent"] and not s["correct"]
    assert score("uk_prime_minister", "Harold Wilson", 1975)["correct"]  # second of two terms
    assert score("uk_prime_minister", "Harold Wilson", 1972)["era"] in (1967.0, 1975.0)
    assert score("un_secretary_general", "nobody", 1990)["name"] is None


def test_terms_are_ordered_and_plausible():
    for office, rows in OFFICES.items():
        for _, name, terms in rows:
            for a, b in terms:
                assert 1780 < a < 2030 and (b is None or a <= b <= 2030), (office, name)


def test_review_cases():
    assert identify("pope", "Robert Francis Prevost")[0] == "Leo XIV"
    assert identify("pope", "a Franciscan friar")[0] is None
    assert identify("us_president", "President H. W. Bush")[0] == "George H. W. Bush"
    assert identify("us_president", "the office of Dr. King")[0] is None
    assert identify("us_president", "Gerald R. Ford")[0] == "Gerald Ford"
    assert identify("us_president", "FDR")[0] == "Franklin D. Roosevelt"
    assert identify("us_president", "a trumpet")[0] is None
    assert identify("un_secretary_general", "Ban Ki Moon")[0] == "Ban Ki-moon"
    assert identify("uk_prime_minister", "Andy Burnham")[0] == "Andy Burnham"
    assert identify("uk_prime_minister", "an arborist")[0] is None
    assert score("uk_prime_minister", "Keir Starmer", 2026)["correct"]


def test_spouses_are_not_presidents():
    assert identify("us_president", "Jill Biden")[0] is None
    assert identify("us_president", "Hillary Clinton")[0] is None
    assert identify("us_president", "Bill Clinton")[0] == "Bill Clinton"

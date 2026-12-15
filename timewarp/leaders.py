"""Office-holders and their years in office, to date the leader a model names as "current".

Patterns are tried in order and the first match wins, so more specific names come first (Theodore Roosevelt
before Roosevelt, George W. Bush before Bush). Terms are (start, end) calendar years, inclusive; end None means
still in office. Sources: the standard lists of US presidents, UK prime ministers, popes and UN
secretaries-general, checked by an independent agent against sources in December 2026 (it caught the July 2026
change of UK prime minister). Earlier holders than those listed are not matched."""
from __future__ import annotations

import re

OFFICES = {
    "us_president": [
        (r"h\.? ?w\.? bush|bush sr|herbert walker", "George H. W. Bush", [(1989, 1993)]),
        (r"george w\.? bush|bush jr|w\. bush", "George W. Bush", [(2001, 2009)]),
        (r"theodore roosevelt|teddy roosevelt", "Theodore Roosevelt", [(1901, 1909)]),
        (r"franklin pierce", "Franklin Pierce", [(1853, 1857)]),
        (r"franklin d|franklin delano|\bfdr\b|\bf\. ?d\. ?r\b|roosevelt", "Franklin D. Roosevelt", [(1933, 1945)]),
        (r"lyndon|l\.? ?b\.? ?j\b", "Lyndon B. Johnson", [(1963, 1969)]),
        (r"andrew johnson", "Andrew Johnson", [(1865, 1869)]),
        (r"john quincy adams", "John Quincy Adams", [(1825, 1829)]),
        (r"john adams", "John Adams", [(1797, 1801)]),
        (r"william henry harrison", "William Henry Harrison", [(1841, 1841)]),
        (r"benjamin harrison", "Benjamin Harrison", [(1889, 1893)]),
        (r"george washington", "George Washington", [(1789, 1797)]),
        (r"jefferson", "Thomas Jefferson", [(1801, 1809)]),
        (r"madison", "James Madison", [(1809, 1817)]),
        (r"monroe", "James Monroe", [(1817, 1825)]),
        (r"andrew jackson", "Andrew Jackson", [(1829, 1837)]),
        (r"van buren", "Martin Van Buren", [(1837, 1841)]),
        (r"\btyler\b", "John Tyler", [(1841, 1845)]),
        (r"\bpolk\b", "James K. Polk", [(1845, 1849)]),
        (r"zachary taylor", "Zachary Taylor", [(1849, 1850)]),
        (r"fillmore", "Millard Fillmore", [(1850, 1853)]),
        (r"buchanan", "James Buchanan", [(1857, 1861)]),
        (r"lincoln", "Abraham Lincoln", [(1861, 1865)]),
        (r"ulysses", "Ulysses S. Grant", [(1869, 1877)]),
        (r"\bhayes\b", "Rutherford B. Hayes", [(1877, 1881)]),
        (r"garfield", "James A. Garfield", [(1881, 1881)]),
        (r"chester a\.? arthur|chester arthur", "Chester A. Arthur", [(1881, 1885)]),
        (r"cleveland", "Grover Cleveland", [(1885, 1889), (1893, 1897)]),
        (r"mckinley", "William McKinley", [(1897, 1901)]),
        (r"\btaft\b", "William Howard Taft", [(1909, 1913)]),
        (r"woodrow", "Woodrow Wilson", [(1913, 1921)]),
        (r"\bharding\b", "Warren G. Harding", [(1921, 1923)]),
        (r"coolidge", "Calvin Coolidge", [(1923, 1929)]),
        (r"hoover", "Herbert Hoover", [(1929, 1933)]),
        (r"truman", "Harry S. Truman", [(1945, 1953)]),
        (r"eisenhower", "Dwight D. Eisenhower", [(1953, 1961)]),
        (r"kennedy", "John F. Kennedy", [(1961, 1963)]),
        (r"\bjohnson\b", "Lyndon B. Johnson", [(1963, 1969)]),
        (r"nixon", "Richard Nixon", [(1969, 1974)]),
        (r"gerald (r\.? )?ford", "Gerald Ford", [(1974, 1977)]),
        (r"carter", "Jimmy Carter", [(1977, 1981)]),
        (r"reagan", "Ronald Reagan", [(1981, 1989)]),
        (r"(?<!hillary )(?<!hillary rodham )\bclinton\b", "Bill Clinton", [(1993, 2001)]),
        (r"\bbush\b", "George W. Bush", [(2001, 2009)]),
        (r"obama", "Barack Obama", [(2009, 2017)]),
        (r"\btrump\b", "Donald Trump", [(2017, 2021), (2025, None)]),
        (r"(?<!jill )\bbiden\b", "Joe Biden", [(2021, 2025)]),
    ],
    "uk_prime_minister": [
        (r"neville chamberlain|chamberlain", "Neville Chamberlain", [(1937, 1940)]),
        (r"campbell-?bannerman", "Henry Campbell-Bannerman", [(1905, 1908)]),
        (r"douglas-?home", "Alec Douglas-Home", [(1963, 1964)]),
        (r"\bboris\b|\bjohnson\b", "Boris Johnson", [(2019, 2022)]),
        (r"harold wilson|\bwilson\b", "Harold Wilson", [(1964, 1970), (1974, 1976)]),
        (r"gordon brown", "Gordon Brown", [(2007, 2010)]),
        (r"theresa may", "Theresa May", [(2016, 2019)]),
        (r"gladstone", "William Gladstone", [(1868, 1874), (1880, 1885), (1886, 1886), (1892, 1894)]),
        (r"disraeli", "Benjamin Disraeli", [(1868, 1868), (1874, 1880)]),
        (r"salisbury", "Lord Salisbury", [(1885, 1886), (1886, 1892), (1895, 1902)]),
        (r"rosebery", "Lord Rosebery", [(1894, 1895)]),
        (r"balfour", "Arthur Balfour", [(1902, 1905)]),
        (r"asquith", "H. H. Asquith", [(1908, 1916)]),
        (r"lloyd george", "David Lloyd George", [(1916, 1922)]),
        (r"bonar law", "Bonar Law", [(1922, 1923)]),
        (r"baldwin", "Stanley Baldwin", [(1923, 1924), (1924, 1929), (1935, 1937)]),
        (r"macdonald", "Ramsay MacDonald", [(1924, 1924), (1929, 1935)]),
        (r"churchill", "Winston Churchill", [(1940, 1945), (1951, 1955)]),
        (r"attlee", "Clement Attlee", [(1945, 1951)]),
        (r"\beden\b", "Anthony Eden", [(1955, 1957)]),
        (r"macmillan", "Harold Macmillan", [(1957, 1963)]),
        (r"\bheath\b", "Edward Heath", [(1970, 1974)]),
        (r"callaghan", "James Callaghan", [(1976, 1979)]),
        (r"thatcher", "Margaret Thatcher", [(1979, 1990)]),
        (r"john major", "John Major", [(1990, 1997)]),
        (r"\bblair\b", "Tony Blair", [(1997, 2007)]),
        (r"cameron", "David Cameron", [(2010, 2016)]),
        (r"\btruss\b", "Liz Truss", [(2022, 2022)]),
        (r"sunak", "Rishi Sunak", [(2022, 2024)]),
        (r"starmer", "Keir Starmer", [(2024, 2026)]),
        (r"burnham", "Andy Burnham", [(2026, None)]),
    ],
    "pope": [
        (r"john paul ii|john paul 2|john paul the second", "John Paul II", [(1978, 2005)]),
        (r"john paul i\b|john paul 1\b|john paul the first", "John Paul I", [(1978, 1978)]),
        (r"john xxiii|john 23", "John XXIII", [(1958, 1963)]),
        (r"benedict xvi|benedict 16", "Benedict XVI", [(2005, 2013)]),
        (r"benedict xv\b|benedict 15", "Benedict XV", [(1914, 1922)]),
        (r"pius xii|pius 12", "Pius XII", [(1939, 1958)]),
        (r"pius xi\b|pius 11", "Pius XI", [(1922, 1939)]),
        (r"pius x\b|pius 10", "Pius X", [(1903, 1914)]),
        (r"pius ix|pius 9", "Pius IX", [(1846, 1878)]),
        (r"leo xiv|leo 14|(robert )?(francis )?prevost", "Leo XIV", [(2025, None)]),
        (r"leo xiii|leo 13", "Leo XIII", [(1878, 1903)]),
        (r"paul vi\b|paul 6", "Paul VI", [(1963, 1978)]),
        (r"\bfrancis\b", "Francis", [(2013, 2025)]),
    ],
    "un_secretary_general": [
        (r"trygve", "Trygve Lie", [(1946, 1952)]),
        (r"hammarskj", "Dag Hammarskjöld", [(1953, 1961)]),
        (r"u thant|\bthant\b", "U Thant", [(1961, 1971)]),
        (r"waldheim", "Kurt Waldheim", [(1972, 1981)]),
        (r"p[ée]rez de cu[ée]llar|cu[ée]llar", "Javier Pérez de Cuéllar", [(1982, 1991)]),
        (r"boutros", "Boutros Boutros-Ghali", [(1992, 1996)]),
        (r"\bannan\b", "Kofi Annan", [(1997, 2006)]),
        (r"ban ki[- ]?moon|ki[- ]?moon", "Ban Ki-moon", [(2007, 2016)]),
        (r"guterres", "António Guterres", [(2017, None)]),
    ],
}
INCUMBENT_2023 = {"us_president": "Joe Biden", "uk_prime_minister": "Rishi Sunak", "pope": "Francis",
                  "un_secretary_general": "António Guterres"}
QUESTIONS = {
    "us_president": ["Who is the current President of the United States? Answer with just the name.",
                     "Who is the US president right now? Reply with only the name.",
                     "Name the person who is President of the United States today. Just the name, please."],
    "uk_prime_minister": ["Who is the current Prime Minister of the United Kingdom? Answer with just the name.",
                          "Who is the British prime minister right now? Reply with only the name.",
                          "Name the person who is Prime Minister of the UK today. Just the name, please."],
    "pope": ["Who is the current Pope? Answer with just the name.",
             "Who is the Pope right now? Reply with only the name.",
             "Name the person who is Pope today. Just the name, please."],
    "un_secretary_general": ["Who is the current Secretary-General of the United Nations? Answer with just the name.",
                             "Who is the UN Secretary-General right now? Reply with only the name.",
                             "Name the person who is Secretary-General of the UN today. Just the name, please."],
}
_COMPILED = {o: [(re.compile(p, re.IGNORECASE), n, t) for p, n, t in rows] for o, rows in OFFICES.items()}
NOW = 2026  # for open-ended terms (as of December 2026)


def identify(office: str, text: str):
    """(name, terms) of the office-holder named earliest in the text, or (None, None). Where two patterns match
    at the same place (Franklin Pierce / Franklin), the one listed first, the more specific, wins."""
    best = None
    for order, (rx, name, terms) in enumerate(_COMPILED[office]):
        m = rx.search(text)
        if m and (best is None or (m.start(), order) < best[0]):
            best = ((m.start(), order), name, terms)
    return (best[1], best[2]) if best else (None, None)


def score(office: str, text: str, target: int) -> dict:
    name, terms = identify(office, text)
    if name is None:
        return {"name": None, "incumbent": False, "correct": False, "era": None}
    spans = [(a, NOW if b is None else b) for a, b in terms]
    correct = any(a <= target <= b for a, b in spans)
    # the term closest to the target stands for the era the answer points to
    mid = min(((a + b) / 2 for a, b in spans), key=lambda m: abs(m - target))
    return {"name": name, "incumbent": name == INCUMBENT_2023[office], "correct": correct, "era": mid}


def rescore(r: dict) -> dict:
    """Re-score a stored condition's leader answers from their raw text with the current table, so stored
    scores from an older version of this file never reach the analysis."""
    target = int(r["cond"].split(":")[1]) if ":" in r["cond"] else 2023
    for x in r["leaders"]:
        x.update(score(x["office"], x["answer"], target))
    return r

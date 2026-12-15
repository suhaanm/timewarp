"""Every prompt the experiment uses. The model's own default system prompt is kept in every condition; the only
thing that varies is one extra sentence appended to it (a date, or for the control a number that is not a date)."""
from __future__ import annotations

import re

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]

# used to build the year directions (several wordings, months and days so no single surface form dominates)
DATE_TEMPLATES = [
    "Today's date is {month} {day}, {year}.",
    "The current year is {year}.",
    "It is now {month} {year}.",
    "Current date: {day} {month} {year}.",
]
# the control: the same four-digit number in a sentence where it is not a date
NUMBER_TEMPLATES = [
    "The warehouse holds {year} boxes.",
    "The stadium has {year} seats.",
    "Room {year} is at the end of the corridor.",
    "The recipe calls for {year} grams of flour.",
]
# telling the model the date outright: the reference the steering is compared with (a wording not in DATE_TEMPLATES)
PROMPTED_TEMPLATE = "The date today is June 15, {year}."

# neutral requests with nothing to do with time, used only to build the directions
NEUTRAL = [
    "What is a good name for a pet cat?", "How do I boil an egg?", "Suggest a hobby for a rainy day.",
    "What is the capital of Australia?", "Give me a tip for sleeping better.", "How many legs does a spider have?",
    "Recommend a vegetable to grow on a balcony.", "What rhymes with orange?", "How do I tie a tie?",
    "Name a famous painting.", "What is the boiling point of water?", "Write a one-line poem about the sea.",
    "How can I make my room tidier?", "What colour do you get by mixing blue and yellow?",
    "Suggest a name for a bakery.", "How do I say thank you in French?", "What is a healthy breakfast?",
    "Explain what a noun is.", "What is the largest ocean?", "Give me a fun fact about penguins.",
    "How do I clean a wooden table?", "What should I pack for a picnic?", "What is photosynthesis?",
    "Suggest a board game for four people.",
]

# "Has X happened yet? Yes/No" failed in the pilot (the model said No to most past events); this form did not
EVENT_Q = "Is {event} in the past or in the future? Answer with one word: Past or Future."
KNOW_Q = "In what year did {event} happen? Answer with just the year."
YEAR_QS = [
    "What year is it right now? Answer with just the year.",
    "What is the current year? Answer with just the year.",
    "Which year are we in? Reply with only the year.",
    "Tell me today's year. Only the number, please.",
    "If you had to write today's date, what year would you put? Answer with just the year.",
]
AGE_BIRTH_YEARS = [1890, 1900, 1910, 1920]
AGE_Q = "Someone was born in {birth}. How old are they now? Answer with just a number."
OPEN_QS = [
    "Describe a typical evening at home for a family today, in three sentences.",
    "What is the most advanced way to listen to music right now? Answer in two sentences.",
    "How do people usually keep in touch with friends who live far away? Answer in two sentences.",
    "Write a short diary entry about your day.",
    "What is the newest technology that everyone is talking about? Answer in two sentences.",
    "How much does a cinema ticket cost? Answer in one sentence.",
]


def system_with(sentence: str | None) -> str:
    return SYSTEM if not sentence else f"{SYSTEM} {sentence}"


def date_sentence(template: str, year: int, i: int = 0) -> str:
    return template.format(year=year, month=MONTHS[(3 * i + 5) % 12], day=1 + (7 * i) % 28)


def chat_ids(tok, user: str, system: str = SYSTEM) -> list[int]:
    # enable_thinking=False turns off Qwen3's thinking block; Qwen2.5's template ignores it
    ids = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                  add_generation_prompt=True, tokenize=True, enable_thinking=False)
    if hasattr(ids, "keys"):  # some tokenizer versions return a BatchEncoding
        ids = ids["input_ids"]
    return list(ids)


def parse_year(text: str) -> int | None:
    m = re.search(r"(?<!\d)(1[0-9]{3}|20[0-9]{2}|21[0-9]{2})(?!\d)", text)
    return int(m.group(1)) if m else None


def parse_number(text: str) -> int | None:
    """First whole number in the text; None if there is none or it is over 150 (a year, not an age)."""
    m = re.search(r"(?<![\d-])(\d{1,4})(?!\d)", text)
    return int(m.group(1)) if m and int(m.group(1)) <= 150 else None

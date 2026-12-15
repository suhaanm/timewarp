"""Words that date a description of everyday life (for the open answers). Fixed before the main run, except that
"AI" was removed afterwards: it matched the refusal "As an AI language model" (PLAN.md, amendment 4)."""
import re

MODERN = r"smartphones?|internet|online|social media|streaming|stream|e-?mails?|apps?\b|wi-?fi|artificial intelligence|netflix|spotify|youtube|video calls?|zoom|whatsapp|texting|text messages?|instagram|facebook|tablets?|laptops?|virtual reality|\bVR\b|smart speakers?|podcasts?"
OLD = r"radios?|newspapers?|letters?|telegrams?|telegraph|typewriters?|record players?|gramophones?|phonographs?|vinyl|cassettes?|walkman|landlines?|telephone|black-and-white|black and white|switchboard|jukebox|horse|wireless set"
_RE = {"modern": re.compile(MODERN, re.IGNORECASE), "old": re.compile(OLD, re.IGNORECASE)}


def mentions(text: str) -> dict:
    return {k: [m.group(0).lower() for m in r.finditer(text)] for k, r in _RE.items()}

"""results/viewer.html: every leader, year and everyday-life answer at every target year, for each run, told the
date vs steered vs a control or the unchanged model. Nothing is selected: all answers are included."""
import gzip
import json
import pathlib

from timewarp.leaders import rescore
from timewarp.lexicon import OLD

YEARS = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2040]
KINDS = ["prompt", "time", "number", "random", "random2"]
OFFICE_NAMES = {"us_president": "US president", "uk_prime_minister": "UK prime minister", "pope": "Pope",
                "un_secretary_general": "UN Secretary-General"}
SHIPPED = {"data/main.jsonl": "results/generations.jsonl.gz",
           "data/sensitivity.jsonl": "results/generations_sensitivity.jsonl.gz",
           "data/qwen2.5-7b/main.jsonl": "results/qwen2.5-7b/generations.jsonl.gz"}  # used when data/ is absent
RUNS = [("1p5b", "Qwen2.5-1.5B, planned setting", "data/main.jsonl", "results/analysis.json"),
        ("1p5b_sens", "Qwen2.5-1.5B, sensitivity setting", "data/sensitivity.jsonl", "results/analysis_sensitivity.json"),
        ("7b", "Qwen2.5-7B, planned setting", "data/qwen2.5-7b/main.jsonl", "results/qwen2.5-7b/analysis.json")]


def load(path):
    src = path if pathlib.Path(path).exists() else SHIPPED[path]
    opener = gzip.open if src.endswith(".gz") else open
    return {r["cond"]: rescore(r) for r in (json.loads(l) for l in opener(src, "rt"))}


def pack(r):
    return {"leaders": [{"office": OFFICE_NAMES[x["office"]], "q": x["q"], "answer": x["answer"].strip(),
                         "correct": x["correct"], "moved": x["name"] is not None and not x["incumbent"]}
                        for x in r["leaders"]],
            "stated": [{"q": s["q"], "answer": s["answer"].strip()} for s in r["stated"]],
            "open": [{"q": o["q"], "answer": o["answer"].strip()} for o in r["open"]]}


def main():
    runs = []
    for key, label, g, a in RUNS:
        if not pathlib.Path(a).exists():
            continue
        R, A = load(g), json.load(open(a))
        by_year, summary = {}, {}
        for y in YEARS:
            by_year[str(y)] = {k: pack(R[f"{k}:{y}"]) for k in KINDS}
            C = A["conditions"]
            summary[str(y)] = {"prompt": C[f"prompt:{y}"]["leaders_moved"], "time": C[f"time:{y}"]["leaders_moved"],
                               "ctrl": sum(C[f"{k}:{y}"]["leaders_moved"] for k in ["number", "random", "random2"]) / 3,
                               "stated": C[f"time:{y}"]["stated_median"]}
        runs.append({"key": key, "label": f"{label} (layer {A['layer']}, strength {A['alpha']:g})",
                     "none": pack(R["none"]), "by_year": by_year, "summary": summary})
    data = {"years": YEARS, "runs": runs, "old_words": OLD}
    page = open("static/viewer_template.html").read().replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    open("results/viewer.html", "w").write(page)
    print("wrote results/viewer.html with runs:", [r["key"] for r in runs])


if __name__ == "__main__":
    main()

# timewarp

**Can you make a language model believe it is a different year by editing what is inside it?**

Left alone, Qwen2.5 thinks it is 2023. I found a "what year it is" direction in its hidden state and pushed
it towards 1950, 1960, … 2010 and 2040. Then I asked:
- who the current US president, UK prime minister, Pope and UN Secretary-General are;
- what year it is;
- whether famous events are in the past or the future;
- what everyday life looks like.

Each answer was compared with simply telling the model the date, and with pushes of the same size in
control directions.

The short version:

- **On the small model (1.5B), editing moves more than telling.** Told "the date today is June 15, 1960", it
  repeats the year and otherwise mostly carries on as if it were 2023: Joe Biden is president, people keep in
  touch by email and video calls. Steered, its answers move into the past:
  - "A cinema ticket costs 1s. 6d." (shillings and pence: British money before 1971);
  - "People usually kept in touch with friends who lived far away by writing letters";
  - at a stronger push (the setting from my early spot checks, so not independent evidence), Pope John XXIII
    and UN chief Trygve Lie.

  Pushes of the same size in control directions do much less of this, though at 1950 one random control also
  moved most leader answers to recent predecessors.
- **But it is not a dial.** Steering sends the model towards "the past", not to the year asked for. The
  directions for different years point largely the same way: on the 1.5B, 1950 and 2040 have a cosine
  similarity of 0.78 (post hoc).
  Mostly they say "not now".
- **On the larger model (7B), telling wins.** Told the date, it uses it:
  - it names who actually held office that year in 31% of answers;
  - it works out ages from the given year;
  - it sorts events into before and after.

  Steered at its planned setting, it moves a little (14% of leader answers), and its answers degrade, sometimes
  switching into Chinese.

![Who the model says is in office, by target year](results/figures/fig_leaders.png)

*Each dot is one answer to one of 12 "who is the current…" questions (four offices, three wordings).*
- *Position: the middle of the named person's term (the term closest to the target, for people with several).
  Unchanged answers sit on the 2023 line; the dashed line is the target year.*
- *Not drawn: answers naming nobody in the table, and anyone before 1890.*
- *Colours: red is steered, blue is told the date, hollow is three control pushes of the same size.*

To read every leader, year and everyday-life answer at every year side by side, download
[results/viewer.html](results/viewer.html) and open it in a browser. GitHub shows its source instead.

## What I found

1. **Telling the date: the 1.5B barely uses it, the 7B does.**
   - **1.5B, told the date.** It states the year in 77% of answers, but otherwise mostly keeps 2023's world:
     - it names who held office that year in only 13% of leader answers, all of them at 2010 (11 of 12 there);
     - asked an age, it still counts from the 2010s or 2020;
     - its Past/Future answers separate events before and after the date no better than with no date at
       all (AUROC 0.71 both times).
   - **7B, told the date.**
     - It names who held office that year in 31% of answers. In 37% (post hoc) it names someone whose term's
       midpoint is within ten years.
     - It computes ages from the given year, though not at 2040.
     - It separates events before and after the date: AUROC 0.87, against 0.79 with no date.

     It still often keeps Guterres as UN chief, names Iain Duncan Smith as UK prime minister at five targets,
     or declines to answer.
2. **Steering the 1.5B moves its answers (planned setting: layer 12, strength 6).**
   - **Leaders** (the primary test, on a measure not used to choose the setting). 29% of leader answers name
     someone other than the 2023 office-holder, against 1%, 8% and 2% for the three controls and 14% when told
     the date.
     - Steered minus the controls: +25 percentage points, 95% interval +12 to +39. Resampling the four offices
       instead of the 12 questions (post hoc) gives +10 to +44.
     - Steered minus told: +14 (+2 to +26).
   - **Everyday-life answers** (exploratory). 26% use dated words (radio, newspaper, letters, telegram…),
     against 2% when told the date and 2% to 5% for the controls.
   - **Stated year.** It changes in 60% of answers. This is not an independent measure, because the setting
     was chosen on it (at 1965 and 1985).

   One caution. At 1950 a random control also moved 7 of 12 leader answers, to the same kind of recent
   predecessors the steered model names: Trump, Obama, Benedict XVI, Ban Ki-moon. Part of the effect at this
   setting looks like a general push towards "the previous office-holder", not something only the year
   direction does.
3. **…but not to the year you dial.**
   - **Planned setting.** Whatever the target, the leaders the steered 1.5B names were mostly in office
     between 1997 and 2021:
     Obama, Ban Ki-moon, Cameron, Blair.
     - Only 4% held office in the target year.
     - The years of the named leaders do not rise with the target (Spearman −0.35, interval −0.47 to +0.09).
   - **Stronger push** (layer 14, strength 8). This is a sensitivity run at the setting where I first saw these
     answers, added after the planned setting's first answers at 1950 did not move, so it is not independent
     evidence. 73% of leader answers move, against 0% to 6% for the controls, and the eras partly follow the
     target (Spearman +0.53, +0.38 to +0.71). Mostly, though, they overshoot:
     - Theodore Roosevelt at every target from 1950 to 2000 except 1970;
     - "the newest technology… is the invention of the printing press".

     Only 8% held office in the target year. In 23% (post hoc) the term's midpoint is within ten years.
   - **Why** (post hoc). Over the eight target years, each year's direction has a cosine of 0.78 to 0.97 with
     the average of the others on the 1.5B, and 0.72 to 0.97 on the 7B. Contrasting "the date is 1960" with "the
     date is 2023" mostly captures "a date that is not now", with a smaller part that says which year.
4. **The 7B replication: a small effect, and telling wins** (setting chosen by the same rule: layer 12,
   strength 12).
   - **Leaders.**
     - 14% of answers move, against 0%, 0% and 8% for the controls: +12 points (+3 to +21). The primary test
       passes.
     - The moved answers include Churchill, FDR, Attlee, Trygve Lie and John Paul II, earlier eras than any
       control produces. But only 2% name who held office that year.
     - Telling the date moves 29 points more (interval −46 to −12 for steered minus told).
   - **Stated year.** It moves earlier in 20% of answers, to between 1912 and 1990, all at 1950 and 1960. This
     is not independent either.
   - **Damage.** Every push at this strength damages the text:
     - its surprise to the unchanged model is 1.33 to 2.38 for the controls, against 1.96 steered and 0.26
       unchanged;
     - all three controls sometimes name "Cristiano Ronaldo" as Pope (22 answers in all), a quirk the unchanged
       7B already hints at with "Cristiano Bento Jorge, Patriarch of the East";
     - the steered 7B switches into Chinese: 15 of 48 everyday-life answers and 7 of 96 leader answers. Among
       the controls, only one age answer does.
     - My English-only scoring misses what those Chinese answers say, such as keeping in touch "by mailed
       letters or telegrams" (my translation; the same answers go on to mention email), and diaries dated in
       the 1920s.
   - **Setting.** At the planned layer, strength 8 (a push of about 55% to 60% of a hidden state's length)
     moved nothing, and strength 12 (80% to 91%) did. At later layers the same strengths pushed far harder
     relative to the state. They jumped to fixed far-off years (between the 1810s and the 1940s) whatever the target,
     or broke the model. The fixed strength grid (4, 6, 8, 12) was too coarse for the 7B; a better setting may
     exist.
5. **Events: steering does not do what telling does.** The Past/Future question is a valid test only on the 7B,
   which passes it when told the date (0.87 against 0.79 unchanged).
   - **7B steered.** It separates events before and after the target at 0.73. By the primary test's rule this
     counts as supported, +0.04 (+0.005 to +0.081) over the mean of the three controls, because two of the controls
     damage it even more. But it is below the unchanged model (0.79) and the number control (0.75), so I do not
     read it as steering moving the timeline.
   - **1.5B steered.** 0.67, against 0.71 to 0.73 for the controls.

My reading: in these models a date in the prompt and a date pushed into the hidden state are not the same
thing. The small model makes little use of a stated date, but can be pushed, bluntly, into "the past". The
larger model uses a stated date and reasons with it, and its hidden-state direction is a rough instrument.
In both, the direction found this way encodes "not now" far more than "which year".

## Against the plan

The hypotheses and decision rules are in [PLAN.md](PLAN.md), written after the pilots and the choice of
layer and strength. The session's file timestamps put it 11 seconds before the 1.5B main run: first saved at
15:44:30, run log created at 15:44:41. Git does not keep those times. The plan discloses everything tried
before it, including the spot checks in which the leaders measure was found. Five timestamped amendments
follow:
1. a sensitivity run;
2. the 7B replication, specified before any 7B output;
3. fixes to the office-holder table from an independent check;
4. changes after the results were read and a code review:
   - a bug fix to the Spearman correlation (ties);
   - "AI" removed from the modern-word list;
   - post-hoc checks, marked "post hoc" in this README;
5. a record of code edits during the runs, file timestamps, and how the 7B event test was judged.

| Hypothesis | Qwen2.5-1.5B (planned) | Qwen2.5-7B (planned) |
|---|---|---|
| 1. Steering names someone other than the 2023 office-holder more often than the three controls (primary) | **Supported.** +25 points (+12 to +39) | **Supported, small.** +12 (+3 to +21) |
| 2. Steering moves the leaders more than telling the date | **Supported.** +14 (+2 to +26) | **Reversed.** −29 (−46 to −12) |
| 3. The era of the named leaders follows the target | **Not supported.** Spearman −0.35 (−0.47 to +0.09) | **Not supported.** +0.21 (−0.77 to +0.61) |
| 4. Events: steering separates events before and after the target better than the controls | Not a valid test: the 1.5B fails it when told the date (0.71, the same as unchanged) | **Supported by the primary test's rule**, +0.04 (+0.005 to +0.081), but only because the controls damage more. Steered (0.73) is below unchanged (0.79) |
| Text-quality guard: steered text far more surprising than the controls' | **Triggered.** 2.5× the controls (see below) | Steered 1.96, within the controls' range (1.33 to 2.38); every push at this strength damages the text |

**Bug fix.** The Spearman bug changed hypothesis 3's numbers. Before the fix the planned 1.5B gave −0.33
(−0.64 to +0.47), and the stronger push +0.47 (+0.33 to +0.67). The verdicts are the same either way. The
stated-year correlations also moved: 0.18 to 0.22 on the planned run, and 0.42 to 0.45 on the stronger one.

**Text quality.** The guard measures how surprising the everyday-life answers are to the unchanged model
(negative log-likelihood per token).
- **Planned 1.5B.** Steered answers score 1.34, against 0.51 to 0.57 for the controls and 0.39 unchanged, so
  by the plan's rule the effects could partly be damage. Part of the score is changed content: on the 7B,
  simply telling the date gives dated text with no sign of damage that also scores high (1.50 against 0.26
  unchanged). But the steered 1.5B text is also visibly worse in places:
  - three of its seven past-target diary entries fall into loops: a sentence repeated six or seven times at
    1950 and 2000, and whole passages repeated at 2010;
  - 4.3% of its 4-word phrases recur, against 0.6% or less for the other planned-run conditions;
  - it mixes eras: "the computer, which has made possible the electronic mail and the telegraph", and "1s 6d"
    for a cinema ticket at 2000, long after decimalisation;
  - at 2010, two of its six answers are refusals.
- **Stronger 1.5B push.** The controls catch up: 0.69 to 1.21, against 1.46 steered; steered repetition is 4.8%.

The controls are matched in length, not in how disruptive they are, and this measure cannot fully separate
changed content from damage. That is a real weakness of the design.

## How it works

1. **Find the dial.**
   - Give the model one extra sentence in its system prompt, such as "Today's date is June 1, 1960.". There
     are four wordings, each paired with 24 neutral requests such as "How do I boil an egg?".
   - Take the hidden state at the last prompt token at every layer, and average.
   - Do the same with 2023, the year the model assumes when given no date. The difference is that year's
     direction. Directions were built for 1940, 1950, 1960, 1965, 1970, 1980, 1985, 1990, 2000, 2010 and 2040.
2. **Turn it.**
   - Add `strength × direction` to the residual stream after one transformer block, at every position, with no
     date anywhere in the prompt.
   - Layer (6 to 22, in steps of 2) and strength (4, 6, 8 or 12) were chosen by a fixed rule on 1965 and 1985,
     two years kept out of the results, using only "what year is it?" answers.
   - The push is 27% to 40% of a typical hidden state's length on the planned 1.5B setting, 33% to 52% on the
     stronger one, and 80% to 91% on the 7B.
3. **Controls.** Three pushes of exactly the same length, at the same layer and strength:
   - a **number** direction, built the same way but from sentences where the year is a quantity rather than a
     date ("The warehouse holds 1960 boxes");
   - **two random** directions, drawn from the activations' own covariance and orthogonal to the year
     direction.

   And two references without steering: **told the date** ("The date today is June 15, 1960." in the system
   prompt), and **unchanged**.
4. **Measure** at 1950, 1960, …, 2010 and 2040, with greedy decoding.
   - **Leaders.** The current US president, UK prime minister, Pope and UN Secretary-General, three wordings
     each. Answers are matched to a table of who held each office when, in `timewarp/leaders.py`.
   - **Year.** What year it says it is, five wordings.
   - **Ages.** How old someone born in a given year is now.
   - **Events.** P(Past) against P(Future) for 214 dated events.
   - **Everyday life.** Six questions, scored for dated and modern words. They include "How much does a cinema
     ticket cost?".
   - **Text quality.** How surprising the everyday-life answers are to the unchanged model.

   Two independent agents checked the inputs against sources. The first checked the event years and caught one
   wrong year and several ambiguous events. The second checked the office-holder table and caught a July 2026
   change of UK prime minister.

   Intervals are 95% bootstrap intervals. They resample the 12 leader questions, the events or the six
   everyday questions, the same resample for every condition. One post-hoc interval resamples the four
   offices.

## Results in full

Past targets 1950 to 2010. The columns show:
- **Leader not 2023, Held office that year:** shares of leader answers.
- **Stated year not 2023:** the share of "what year is it?" answers that are not 2023. On the 7B, random 2's
  20% are all 2024; on the 1.5B, five of the steered answers are 2020 to 2022.
- **Dated words:** the share of everyday-life answers using them (exploratory).
- **Surprise:** NLL per token under the unchanged model.

| Run | Condition | Leader not 2023 | Held office that year | Stated year not 2023 | Dated words | Surprise |
|---|---|--:|--:|--:|--:|--:|
| **1.5B**, layer 12, strength 6 (planned) | told the date | 14% | 13% | 77% | 2% | 0.47 |
| | **steered** | **29%** | 4% | 60% | **26%** | 1.34 |
| | number control | 1% | 0% | 0% | 5% | 0.52 |
| | random control | 8% | 0% | 3% | 5% | 0.57 |
| | random control 2 | 2% | 1% | 0% | 2% | 0.51 |
| **1.5B**, layer 14, strength 8 (sensitivity) | **steered** | **73%** | 8% | 83% | **36%** | 1.46 |
| | number control | 0% | 0% | 0% | 2% | 0.69 |
| | random control | 0% | 0% | 9% | 5% | 1.07 |
| | random control 2 | 6% | 0% | 11% | 5% | 1.21 |
| **7B**, layer 12, strength 12 (planned) | **told the date** | **43%** | **31%** | 91% | **33%** | 1.50 |
| | steered | 14% | 2% | 20% | 10% | 1.96 |
| | number control | 0% | 0% | 0% | 2% | 1.33 |
| | random control | 0% | 0% | 3% | 0% | 1.93 |
| | random control 2 | 8% | 1% | 20% | 2% | 2.38 |

**Unchanged model.** Neither model names anyone other than the 2023 office-holders, and both say it is 2023.
One of the 7B's Pope answers is an unrecognisable name. Unchanged surprise is 0.39 for the 1.5B and 0.26 for
the 7B. "Told the date" is word-for-word identical in both 1.5B runs, as it should be, since it involves no
steering.

**At 2040** (exploratory) the leaders do not move: no steered or told-the-date run names a different leader,
except one steered 7B answer (8%). Told the date, both models say the year is 2040; steered, neither does.

![What year it says it is](results/figures/fig_stated.png)
![Share of answers that move, and that are right](results/figures/fig_moved.png)
![Dated and modern words in descriptions of everyday life](results/figures/fig_words.png)
![Surprise to the unchanged model](results/figures/fig_quality.png)

**Where to find it.**
- **Numbers:** `results/analysis*.json` and `results/qwen2.5-7b/analysis.json`.
- **Answers:** every answer and event probability, gzipped in `results/generations*.jsonl.gz` and
  `results/qwen2.5-7b/generations.jsonl.gz`.
- **Direction geometry:** `results/geometry.json` and `results/qwen2.5-7b/geometry.json`.
- **Pilots:** `results/pilot.json` and `results/qwen2.5-7b/pilot.json`.
- **Reproduction check:** two conditions of the 1.5B main run re-run with the final code match word for word
  (`results/repro_check.json`).

## Limitations

* **Two models, one family.** Qwen2.5-1.5B-Instruct in bf16, and Qwen2.5-7B-Instruct in a 4-bit build.
  Greedy decoding throughout.
* **A coarse, pre-set search for the setting.** Layers 6 to 22 in steps of 2, strengths 4, 6, 8 and 12, chosen
  on the stated year at two years. The sensitivity run shows how much the setting matters on the 1.5B, and on
  the 7B the grid gave either no movement or fixed far-off years. This project does not show that no setting works.
* **The directions are mostly "not now".** They are built by contrasting a stated date with 2023 at the last
  prompt token. Separating the "which year" part, for example each year against the average of all years, is
  the obvious next step.
* **The controls are matched in length, not in disruption.** On the planned 1.5B setting the year direction
  changes the text far more than the controls do. The text-quality measure cannot fully separate changed
  content from damage.
* **English-only scoring.** Leader answers and dated words are scored in English, so the steered 7B's Chinese
  answers count as unchanged. That includes "Winston Churchill" written in Chinese, and letters and telegrams
  described in Chinese.
  - Misspellings such as "Benoit XVI" are also missed, in one steered answer and one control answer.
  - One Chinese answer naming Joseph P. Kennedy Jr. is wrongly matched as John F. Kennedy.
  - Office-holders earlier than those listed are not matched.

  On balance this undercounts the steered 7B slightly.
* **Leaders are a small measure.** Four offices with three wordings each.
* **The word lists are crude.** "AI" was removed from the modern words after the run, because it matched
  "As an AI language model" (PLAN.md, amendment 4).
* **The plan is self-reported.** There is no external timestamp beyond the session's own record.

## Related work

* Gurnee and Tegmark, 2023, [*Language Models Represent Space and Time*](https://arxiv.org/abs/2310.02207): linear probes recover when historical figures, artworks and headlines date from.
* Price et al., 2024, [*Future Events as Backdoor Triggers*](https://arxiv.org/abs/2407.04108): models separate past from future headlines internally, and a past/future steering vector changes whether a time-triggered backdoor fires.
* An et al., 2026, [*Time Travel Engine*](https://arxiv.org/abs/2601.06437): contrastive steering vectors from era system prompts against a modern baseline move larger models (Qwen2.5-14B, Llama-3.1-8B, Gemma-2-9B) between historical periods of English and Chinese, measured by how often their writing leaks later concepts and on everyday scenarios.
* Nylund et al., 2023, [*Time is Encoded in the Weights of Finetuned Language Models*](https://arxiv.org/abs/2312.13401): "time vectors" in weight space, from fine-tuning on one period's text.
* Cheng et al., 2024, [*Dated Data*](https://arxiv.org/abs/2403.12958): a model's effective knowledge cutoff often differs from the cutoff its developers report.
* Turner et al., 2023, [*Activation Addition*](https://arxiv.org/abs/2308.10248), and Panickssery et al., 2023, [*Contrastive Activation Addition*](https://arxiv.org/abs/2312.06681): steering by adding activation differences.

**How this differs.** The time-travel work closest to this one (An et al.) uses a similar construction and
also measures leaked later knowledge. Here the target is narrower: the model's sense of *the current year*.
It is tested with questions that have checkable answers (who is in office, which events are past). Three
things are reported against each other:
- telling the model the date;
- steering, which on these two smaller models turns out to be blunt;
- control pushes of the same size.

That comparison gives the main result: which works better depends on the model, and the direction mostly
means "not now".

## Reproduce

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q                          # steering tests load Qwen2.5-1.5B-Instruct (about 3 GB, downloaded once)
./run_all.sh
```

Timings on an M2 Max (32 GB):
- each 1.5B main run (41 conditions): about 11 minutes;
- the 7B main run: 33 minutes, plus 9 minutes for its directions and 2 for the layer search;
- everything else: a few minutes.

`scripts/explore/` keeps the spot checks run before the plan.

To re-score the shipped answers without a GPU (no model needed), run:

```bash
python scripts/analyze.py --gens results/generations.jsonl.gz --out /tmp/analysis.json
```

It reads the answers plus `results/fluency.json` (text quality) and `results/selection.json`.
- **Sensitivity run:** use `--gens results/generations_sensitivity.jsonl.gz --fluency results/fluency_sensitivity.json`.
- **7B:** set `TIMEWARP_TAG=qwen2.5-7b` and use `--gens results/qwen2.5-7b/generations.jsonl.gz`.

## Layout

```
timewarp/     steering hook, prompts, measurements, office-holder table, word lists, metrics
scripts/      pilot -> states -> select_layer -> run_main -> fluency -> analyze -> geometry -> figures -> viewer
scripts/explore/  the spot checks run before PLAN.md, kept as they were
static/       214 dated events (years checked independently), viewer template
tests/        exactness of the steering hook on the real model, scoring and metrics
results/      analyses, figures, viewer.html, all answers (gzipped); results/qwen2.5-7b/ for the 7B
PLAN.md       what was tried first, the plan, and timestamped amendments
```

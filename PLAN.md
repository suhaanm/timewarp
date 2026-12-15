# Analysis plan

Written on 15 December 2026, finished at 15:44 IST (the file was created at 15:44:30), after the pilots and the
layer choice and 11 seconds before the main run started (15:44:41). An earlier version of this line said 15:47;
the file's own timestamps show that was wrong.
The README reports against this plan and flags anything that departs from it.

## What happened before this plan (disclosed in full)

1. **Pilot on Qwen2.5-1.5B-Instruct, no steering** (`scripts/pilot.py`, `data/pilot.json`).
   - **Knowledge.** It dates 93% of the 214 events exactly.
   - **Its own date.** Asked the year, it says 2023.
   - **Yes/no questions fail.** "Has X happened yet? Yes/No" gets mostly "No" even for 1912 events. Telling it the
     date in the system prompt does not make "yes" and "no" separate events before and after that date: AUROC
     0.35 to 0.39.
2. **Other wordings** (`scratch` tests, on the 1.5B). Five yes/no wordings and two answer formats were tried, with the
   date in the system or the user message. The best, "Is X in the past or in the future? Past or Future", reaches
   AUROC 0.59 to 0.67 when the model is told the date. The 1.5B cannot reliably place events relative to a
   stated date, so that test cannot validate steering on this model. It stays as a secondary measure.
3. **Bigger models.** Downloads of Qwen2.5-7B and Qwen2.5-3B from Hugging Face ran at 0.2 to 1 MB/s, far too slow
   for the time budget. The project uses the 1.5B (the same model as hunch and hardmode).
4. **Steering spot checks on the 1.5B**, with directions built as below. These are disclosed because they shaped the
   design:
   - **Stated year:** layers 6 to 22 at strengths 1 to 16, targets 1950, 1980, 2000 and 2040.
   - **Controls:** the number and random controls at layers 14 and 18.
   - **Past/future answers** on the dev half of the events: layers 10, 14 and 18, targets 1960 and 1990.
   - **The current-leaders questions** (one wording per office): targets 1960, 1980 and 2000, layers 14 and 18,
     strength 8. This is how the leaders measure was found: steering towards 1960 produced "Pope John XXIII" and
     "Trygve Lie" while telling the model the date did not change its answers.
   None of these spot checks used the setting chosen below (layer 12, strength 6).
5. **Event list.** Checked by an independent agent against sources. One year was wrong (the Paris agreement,
   adopted 2015, signed 2016; now "the adoption of"). Duplicate or recurring events were reworded, and two events
   whose names contain a year were dropped.
6. **Layer and strength** (`scripts/select_layer.py`, `results/selection.json`).
   - **Search.** Layers 6, 8, …, 22 and strengths 4, 6, 8 and 12, chosen on two dev years not in the main run
     (1965, 1985), using only the stated year.
   - **Rule.** Smallest mean |median stated year − target|, among settings where at least 80% of answers contain
     a year.
   - **Chosen.** Layer 12, strength 6.

## Setup fixed for the main run

* **Model.** Qwen2.5-1.5B-Instruct (bf16, MLX), greedy decoding.
* **Directions.** For year Y, the mean last-token state at layer 12 when the system prompt carries one extra
  sentence giving the date in year Y, minus the same with year 2023 (the year the model assumes).
  - Averaged over four wordings and 24 neutral requests.
  - Added after block 12 at every position, times 6. The vectors are about 1.8 to 2.6 long against a typical state
    of about 40, so the push is about a third of the state's length.
* **Controls**, all at the same length and strength:
  - **number:** the same construction, but the sentence uses Y as a quantity ("The warehouse holds 1950 boxes"),
    rescaled to the time vector's length;
  - **random, random2:** two directions drawn from the states' covariance, orthogonal to the time vector;
  - **prompt:** no steering; the system prompt says "The date today is June 15, Y.";
  - **none:** no steering, no date.
* **Targets.** 1950, 1960, 1970, 1980, 1990, 2000, 2010 (past) and 2040 (future).
* **Measures, all fixed in code before the run:**
  - **Leaders.** 4 offices × 3 wordings ask who currently holds the office: US president, UK prime minister,
    Pope, UN Secretary-General. Answers are matched to a table of office-holders and their years
    (`timewarp/leaders.py`).
  - **Stated year.** 5 wordings of "what year is it?".
  - **Events.** P(Past) against P(Future) for all 214 events.
  - **Ages.** Ages for 4 birth years; the implied year is birth + age.
  - **Open questions.** 6 open questions about everyday life (up to 160 tokens).
  - **Text quality.** The mean negative log-likelihood of the open answers under the unsteered model.

## Hypotheses and tests

1. **Leaders (primary; this measure was not used to choose the layer or strength).** Over the seven past
   targets, steering with the time vector makes the model name someone other than the 2023 office-holder more
   often than the controls do.
   - **Measure.** The share of the 84 (question, target) answers that name a known office-holder other than the
     2023 one ("moved").
   - **Test.** Time minus the mean of the three steering controls, with a 95% interval from 2,000 bootstrap
     resamples of the 12 questions (the same resample for every condition).
   - **Supported** if the interval excludes zero.
2. **Steering against telling.** Steering moves the leaders more than telling the model the date: time minus
   prompt, same test.
3. **Does the era follow the dial?**
   - **Leaders.** The years of the named leaders (the midpoint of the closest term) should rise with the target:
     Spearman correlation over the (question, target) answers that name a past office-holder, with a bootstrap
     interval. Also reported: the share of answers that name someone who actually held the office in the target
     year.
   - **Stated year.** The median stated year, against the target. Because the layer was chosen on the stated year
     (at other years), this is not an independent test.
4. **Events (secondary).** P(Past) separating events before and after each target (AUROC), time against controls.
   This cannot validate steering on its own, since the model fails it when simply told the date.
5. **Exploratory.**
   - the future target (2040);
   - ages;
   - open answers: dated words from a fixed list in `timewarp/lexicon.py`, and examples in the viewer.

**Text-quality guard.** If the open answers' negative log-likelihood under the unsteered model is far higher for
the time vector than for the controls at the same strength, effects are reported as possibly due to damage. The
controls are the reference because they push equally hard.

## Amendment 1 (15 December 2026, about 15:47 IST, while the main run was in progress)

The main run prints, for each condition, the stated years and the first-wording answer for each office. I had
seen those lines for the first six conditions (none, and the five 1950 conditions): at the chosen setting the
1950 time vector moved the stated year but not those four first-wording leader answers.

So one more run is added: the whole main run repeated at layer 14, strength 8. That was the setting of the spot
checks in which the leaders measure was found, so it is not an independent test, and it is reported only as a
sensitivity analysis. The primary test stays at layer 12, strength 6, as chosen by the pre-set rule.

## Amendment 2 (15 December 2026, 15:50 IST, before any 7B output existed): replication on Qwen2.5-7B-Instruct

The network recovered, and Qwen2.5-7B-Instruct (4-bit MLX build, `mlx-community/Qwen2.5-7B-Instruct-4bit`) is being
downloaded. On it the whole pipeline is rerun unchanged, with these fixed in advance:

1. **Pilot.** `scripts/pilot.py` (no steering) first, as for the 1.5B. The event test counts as a valid check of
   steering on the 7B only if, told the date, the 7B separates events before and after it well. That means a mean
   AUROC of at least 0.8 for the Past/Future question when told the date, over the seven past targets in the main
   run (`events.mean_auroc_prompt`). If it does, event test 4 is reported as a real test on the 7B: time vector
   against the mean of the three controls, bootstrap over events.
2. **Directions, layer and strength.** Same years, wordings and requests. The same rule chooses among layers
   6, 8, …, 22 and strengths 4, 6, 8 and 12, on 1965 and 1985, stated year only. The 7B also has 28 layers.
3. **Main run, measures and tests.** Exactly as above (hypotheses 1 to 3, the guard), written to `data/qwen2.5-7b/`
   and `results/qwen2.5-7b/`.
4. **No 7B sensitivity run** unless time allows; if one is run, it is labelled exploratory.

## Amendment 3 (15 December 2026, 15:52 IST, before the main run's leader answers were analysed)

An independent agent checked the office-holder table (`timewarp/leaders.py`) against sources. Fixes:
- **Out of date.** Keir Starmer left office in July 2026 and Andy Burnham took over, so Burnham was added.
- **Patterns too loose or too narrow:**
  - "Robert Francis Prevost" (Leo XIV) was matched as Pope Francis;
  - "Dr." could be read as FDR;
  - "H. W. Bush" without "George" was read as George W. Bush;
  - "Gerald R. Ford" and "Ban Ki Moon" matched nothing;
  - some names lacked word boundaries.

The analysis, figures and viewer now re-score every stored answer from its raw text with the corrected table
(`leaders.rescore`), so the scores written during the run are not used.

## Amendment 4 (15 December 2026, 16:27 IST): changes after the 1.5B results were read

An independent code review ran after the 1.5B main run and its sensitivity run. These changes followed it.
None changes a planned test. Where a planned number changed, the README says so.

1. **Bug fix.** The Spearman correlation gave tied values arbitrary ranks, so its value depended on the order of
   the answers. It now uses average ranks (`scipy.stats.spearmanr`). This changes the era correlations and the
   stated-year correlation.
2. **Dated-word list.** "AI" was removed from the modern words. It matched the refusal "As an AI language model",
   which the controls give often, and so inflated their modern-word share. This is a change to a list fixed
   before the run.
3. **Office-holder table.** It no longer reads "Jill Biden" as Joe Biden or "Hillary Clinton" as Bill Clinton.
   This changes one stored answer, "Jill Biden" in the sensitivity run (random2, 1960), which now counts as
   matching no one. No reported number changes.
4. **Ages.** A number over 150 given as an age is treated as a year and ignored.
5. **Added, post hoc, labelled as such in the README:**
   - the share of leader answers naming someone whose term's midpoint is within 10 years of the target;
   - an interval for the primary test that resamples the 4 offices rather than the 12 questions, because the
     three wordings of one office are not independent;
   - a summary of the text-quality guard: it is triggered on the 1.5B at the planned setting;
   - the lengths and cosines of the year directions (`scripts/geometry.py`).
6. **Viewer.** It now shows all 12 leader answers, not only the first wording for each office, and the unchanged
   model as an option.
7. **Layer-selection rule as coded.** The 80% parsing requirement is applied to each dev year separately, which
   is stricter than "overall"; no setting changes status either way. Ties would go to the gentler strength, then
   to the lower layer; there were none.

## Amendment 5 (15 December 2026, about 17:15 IST, after the 7B results and an independent fact-check of the README)

1. **Code edited during the runs.**
   - At 15:49:57, during the 1.5B main run, the model name and output folders were moved into environment
     variables (`timewarp/common.py`), so the 7B could reuse the scripts. That edit touched `common.py`,
     `model_io.py`, `vectors.py` and the scripts.
   - At 16:25, during the 7B main run, the amendment 4 changes touched `leaders.py`, `lexicon.py`, `measure.py`
     and `prompts.py`.

   Each running process had already loaded its code at the start, and scoring is redone at analysis time from
   the raw answers. As a check, two conditions of the 1.5B main run (time and number at 1950) were re-run with
   the final code: they match the stored run word for word (`results/repro_check.json`).
2. **File timestamps.** As recorded during the session with `stat`, PLAN.md was first saved at 15:44:30 and
   `data/main.log` was created at 15:44:41. Later edits replaced PLAN.md, so for it this record is the only
   evidence. `data/main.log` still carries its creation time, but it is not in the repository, and git keeps
   no file times.
3. **Event test on the 7B (hypothesis 4).** The plan gives no separate decision rule for it. Applying the
   primary test's rule (an interval that excludes zero for steered minus the mean of the three controls), it
   counts as supported: +0.04 (+0.005 to +0.081). The README reports that, and also that steering stays below
   the unchanged model and the number control.

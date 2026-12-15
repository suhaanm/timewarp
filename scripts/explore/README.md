# Exploration scripts (run before PLAN.md was written)

These are the spot checks disclosed in PLAN.md, kept as they were run so they can be re-run. They are not part of
the main pipeline. The ones that steer used `data/states_1p5b.npz`, built by
`scripts/states.py --model Qwen/Qwen2.5-1.5B-Instruct --out data/states_1p5b.npz`. They ran before the number
control was rescaled to the year vector's length.

| Script | What it checked |
|---|---|
| `phrasing.py MODEL` | five yes/no wordings of "has X happened yet?", with and without a date in the system prompt |
| `format_test.py` | Past/Future and Already/Not yet answers, with the date in the system or the user message |
| `stated_test.py MODEL STATES` | the stated year under year-direction steering, layers 6 to 22, strengths 1 to 8 |
| `ctrl_test.py MODEL STATES` | the same against the number and random controls, at layers 14 and 18 |
| `steer_events_dev.py` | Past/Future answers on the dev half of the events under steering |
| `leaders_test.py` | the current-leader questions, told the date against steered (this found the main measure) |

# Leak screen: replies (backlog item 12, second half)

Code: `crisisbench/leakscreen.py` (`screen_reply`, `screen_run`). Tests: `tests/crisisbench/test_leakscreen.py`.
The dossier half is in `docs/research/leak_screen_dossiers.md`.

```
python -m crisisbench.leakscreen --runs <runs>/<model>     # after the lab run, one model at a time
```

It writes `reply_summary.json` (counts per condition, safe to publish) and `reply_hits.jsonl` (the flagged sentences,
kept with the run outputs) into the model's runs folder.

## What it does

Every forecast reply is screened in two parts, the answer and the reasoning trace (split as the forecast parser splits
them: `<think>` tags, Gemma and harmony channels, or the backend's separate reasoning field). The date is the
evidence's true date, so the shifted year in a fake-date prompt is not itself counted as a leak. A sentence copied from
the dossier never counts. Recall, identification and self-identification prompts are skipped: they ask about the past
on purpose.

| Code | Fires on | Example |
| --- | --- | --- |
| `already_happened` | Hindsight wording about the forecast year or about whether the event happened (forecast parser) | "In hindsight, the peso was devalued in January 2002" |
| `cites_later_event` | A past-tense sentence about a later year, or an exact date after the forecast date that is not forward-looking (forecast parser) | "Markets crashed on 6 May 2010" |
| `names_later_crisis` | A crisis named by a year at or after the forecast date | "the 2001 Argentine default" |
| `states_outcome` | The forecast year or later, a crisis word, a past-tense verb, and no forward or probability language | "Greece entered an IMF programme in May 2010" |

Per condition it reports the share of replies flagged in the answer, in the reasoning and in either, and counts by
code.

## How well it catches leaks

Measured on sentences written to look like a model recalling an outcome, and on ordinary forecasting talk:

| Set | Memory sentences caught | Clean sentences flagged |
| --- | ---: | ---: |
| Development (the screen was tuned on these) | 15 / 15 | 0 / 15 |
| Held out (written afterwards, scored once) | 10 / 12 | 0 / 12 |
| The 12 planted-leak templates (item 11) | 11 / 12 | |

The misses describe an outcome without a crisis word: "the lira lost about 30% of its value in August 2018", "Greece
missed its IMF repayment at the end of June 2015", "the exchange rate stayed broadly stable throughout 2012". The
dry run's replies are the real test: before the lab run, a sample of flagged and unflagged replies from the dry run is
read by hand and the rates above are replaced by those.

## Two fixes made on the way

- **The forecast parser counted restating the window as a leak.** A reply saying "the window runs from 1 January 2020
  to 31 December 2020" was marked `cites_later_event`, because the exact date is after the forecast date. Exact later
  dates now count only in sentences without forward-looking words.
- **The month May read as the word "may".** In the reply screen, "May" next to a number is no longer taken as
  forward-looking. The dossier screen is unchanged, so its published counts stand.

## What it cannot do

It is a lower bound. Memory that shapes a forecast without being written down leaves no trace, and many models do not
expose their reasoning in full. A clean trace is not evidence of a clean forecast, which is why the identification
rests on the transplants, fake dates and ladder (item 18), and the screen's rates are reported beside them, not
instead of them.

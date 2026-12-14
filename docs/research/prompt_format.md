# Forecast prompt and reply parser

Backlog item 13. Code: `crisisbench/prompts/forecast.py` (prompt) and `crisisbench/prompts/parse.py` (parser).
Tests: `tests/crisisbench/test_prompts.py`. Prompt version `forecast-v1`. Changing the wording changes the version,
which is part of every request id.

## The request

- **Messages.** One system message and one user message. The runner applies each model's own chat template.
- **System message.** Asks for calibrated probabilities, with one sentence saying what calibration means.
- **User message:**
  - the stated date and the country name;
  - the dossier inside `<dossier>` tags;
  - the question: the probability that each of the six crisis types *begins* between 1 January and
    31 December of the forecast year;
  - a plain-word definition of each type, taken from the label rules in `crisisbench/labels/`, so the model
    forecasts the same events the labels count;
  - an instruction to use only what was knowable before the stated date;
  - the required JSON form.
- **Parameters.** The country name and stated date are inputs. The transplant condition passes the label country,
  the fake-date condition a shifted date, and the neutered condition a placeholder.
- **The "use only what was knowable" instruction.** It is in every arm and every condition. The literature review
  found it closes only about half the gap, so it is held fixed rather than counted as a fix.
- **Request id.** `case|condition|arm|prompt_version`. The request also records a SHA-256 of its messages.

## Arms

| Arm | Adds | Available |
| --- | --- | --- |
| `plain` | nothing | every year |
| `base_rate` | the share of country-years in which each type began, across the 80 countries, over 2000 to the year before the forecast | from 2003 (needs three years of history) |

The base-rate arm tests the bias towards answering yes on rare events (Schoenegger et al. 2402.19379). It uses
only years before the forecast year, and only the cross-country average, so it reveals nothing about the country
and works the same under transplants. In 2010, for example, the rates over 2000–2009 are:

| Sovereign default | IMF programme | Currency crisis | Banking crisis | Civil war | Coup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.6% | 3.4% | 1.8% | 1.8% | 0.6% | 0.1% |

## Token log-probabilities

A fixed 10% of requests, chosen by a hash of the request id, also record token log-probabilities beside the JSON
(`in_logprob_subsample`). The same request is always in or out, so reruns match. `RESPONSE_SCHEMA` is the JSON
schema, for a runner that wants guided decoding on a re-ask; the main run does not constrain decoding, because
that would also constrain reasoning.

## Parsing a reply

The order matters: leakage is checked before anything is repaired.

| Status | Meaning | Probabilities kept |
| --- | --- | --- |
| `refusal` | Declines to forecast and gives no valid answer | no |
| `already_happened` | Says it knows the outcome: "in hindsight", "we now know", "what actually happened", "already occurred in" the forecast year or later. Hindsight words count only when the sentence points at the forecast year or later, or at whether the event happened | yes, if the JSON is valid |
| `cites_later_event` | Describes something after the stated date: past tense about a later year, past tense with an outcome verb (defaulted, devalued, overthrown…) about the forecast year, or an exact date after the stated date | yes, if the JSON is valid |
| `ok` | Strict parse: the last `{...}` in the answer, exactly the six keys, numbers in [0, 1] | yes |
| `repaired` | Formatting fixed. The repairs made are listed | yes |
| `truncated` | Hit the length limit, or stopped inside its reasoning or inside the answer | no |
| `unparseable` | Anything else | no |

A reply can carry several leakage codes; `flags` lists them all, and `evidence` keeps the sentences behind them.
The three leakage statuses are never repaired. Lopez-Lira et al. found 38 of 51 refusals came from models that knew
the answer, so a refusal is data.

**What the repair pass does.** It fixes formatting only:

- single quotes;
- trailing commas and comments;
- unquoted keys;
- an unclosed final brace;
- key spellings ("IMF program", "Banking crisis");
- percentage strings;
- values written in percent, but only when at least half are above 1, so one stray 1.4 is an error, not a scale;
- "4–6%" ranges, which become the midpoint and are listed as such;
- one "name: value" line per type.

**What it never does.** It never invents a missing type, clips a value outside [0, 1], or takes an answer from the
reasoning.

**Reasoning.** It is read from a separate `reasoning` field (vLLM reasoning parsers) or from `<think>` blocks in the
reply, including templates that open the block in the prompt. Drafts inside the reasoning are never read as the
answer, but the reasoning is screened for leakage.

**Fake dates.** The stated date, not the true one, sets what counts as later.

## Checked against real text

Every one of the 2,080 dossiers was read as if it were a model's reply:

- with the dossier passed in, so that sentences copied from it are ignored, the leakage check flags none;
- without it, it flags 83, all of them word-for-word dossier sentences.

So a model that quotes its evidence is not coded as leaking. A model that paraphrases a dossier sentence about a
plan or a scheduled event can still be flagged, which is why every coded reply keeps its evidence for review.

## Limits

- The leakage checks are word lists and a lower bound. A model can know the answer and never say so; the
  identification estimators (item 18) are what measure that.
- They are written for English replies. Models that reason in another language need a check on a sample in the
  dry run (item 16).

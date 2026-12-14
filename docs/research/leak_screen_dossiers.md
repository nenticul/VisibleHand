# Leak screen: dossiers

Run on 14 December 2026 over all 2,080 dossiers (`python -m crisisbench.leakscreen`; backlog item 12,
dossier half). Counts are in `data/crisisbench/leakscreen/summary.json`. The flagged sentences are in
`dossier_hits.jsonl` next to it, which stays out of git because it quotes third-party text.

## Hard checks: 0 failures

Every dated part of every dossier is before its forecast date:

- the evidence ledger;
- Wikipedia revision dates;
- speech delivery dates;
- GDELT months, including the comparison-average window;
- WGI years;
- the WEO edition;
- the first year the WEO table marks as an estimate.

Tests plant one late item of each kind in a dossier and check the screen catches it
(`tests/crisisbench/test_leakscreen.py`).

## Free-text screen: no leak found

Wikipedia and speech sentences that mention the forecast year or a later year:

| Section | Forward-looking | Other | Suspect (past tense, no forward word) | Exact date on or after the forecast date |
| --- | --- | --- | --- | --- |
| Wikipedia | 1,507 | 288 | 63 | 58 |
| Speeches | 311 | 86 | 5 | 11 |

I read all 68 suspect sentences and all 69 exact-date sentences. None reports an outcome after the forecast date.

**Suspect sentences.** They fall into four groups:

- agreements signed earlier that take effect later: Germany's nuclear phase-out, Morocco's and Thailand's trade deals, a Dutch plant closure date;
- terms of office and UN Security Council terms;
- IMF projections phrased in the past tense;
- report and event names that carry a year: Doing Business 2020, a 2020 conference.

There is also one false hit: "Resolution 2099" is a regulation number, not a year.

**Exact dates.** These are scheduled events:

- EU accessions;
- euro changeovers;
- elections;
- programme start dates;
- a central bank governor's end of term.

**Closest cases.** Five Wikipedia revisions saved on 31 December describe a 1 January event as already done:

- Romania joining the EU, 2007;
- Bulgaria joining the EU, 2007;
- Slovakia adopting the euro, 2009;
- Latvia adopting the euro, 2014;
- Croatia adopting the euro, 2023.

Lithuania's 2015 euro adoption reads the same way. Each was fixed by treaty or Council decision months ahead, none
is one of the six crisis types, and the revision itself predates the forecast date. They stay in the dossiers.

## Limits

- The screen only sees sentences with a year in them. A later event described without a year
  ("after the default") would pass. The hard checks cover the dated sources; for Wikipedia the guarantee is the
  revision date, which these checks confirm.
- The classification uses word lists, so it is tuned for recall on past-tense descriptions and will flag
  harmless sentences. It is a screen for a person to read, not a filter.
- The other half of item 12, scanning model replies and reasoning for events after the forecast date, comes with
  the runner. It reuses `screen_text`.

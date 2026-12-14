# Dossier format (backlog item 7)

Built by `crisisbench/dossier/build.py`. One dossier per country and forecast date: 80 countries × 1 January 2000–2025 = 2,080 for the backtest, and one per country for the forward run on 1 January 2027 (built after that date).

## Sections, in this order, each with a fixed character budget

| # | Section | Source | Window | Budget (chars) |
| --- | --- | --- | --- | ---: |
| 1 | IMF World Economic Outlook | The edition public on the date (April from 1 May, October from 1 November) | Five years before the edition's year to two years after | 4,000 |
| 2 | Worldwide Governance Indicators | Data years released before the date (year y counts from 31 December y+1) | Last five released years | 1,500 |
| 3 | News event counts | GDELT 1.0, events located in the country | The 12 complete months before the date, plus the average of the 12 before those | 2,500 |
| 4 | Central bank speeches | BIS archive, public from the later of delivery and posting | Six most recent in the 365 days before the date, 1,900 chars each | 12,000 |
| 5 | Wikipedia | Country and economy articles, last revision saved before the date, redirects followed as they stood | Country article: lead, then economy, politics and history sections; economy article: from the top | 20,000 |

Total cap 40,400 characters including the header, about 11,500 tokens at 3.5 characters a token. Real token counts per model are measured in the dry run (item 16).

## Decisions

- **Budgets are not redistributed.** A section with no data says so in one line, and its budget is not given to another section. So a dossier's composition does not depend on which other sources happen to be thin. The cost is that dossier length varies with the era: 1,900 characters for Argentina 2000 (no Wikipedia, no speeches) and 34,000 for Argentina 2010. Length is therefore a weak signal of the date, which the fake-date and neutered conditions (items 8 and 9) must take into account.
- **WEO fiscal and labour rows appear only where an as-published figure exists.** Before the April 2023 edition the archive holds growth, inflation and the current account only. Debt, deficit, end-of-period inflation and unemployment appear from the 2024 forecast date onward. Using today's revised figures to fill the earlier years would leak hindsight.
- **Syria 2014–2023:** the IMF published no figures for Syria in those editions, so the latest earlier edition is shown and the dossier says so.
- **WGI values are revised.** Only the current release is available by year, so earlier values may differ slightly from those first published; the dossier says so.
- **GDELT before April 2013** was coded later from the news archive, so an event counts in the month it happened. From April 2013 an event counts in the month GDELT published it.
- **Speeches:** 1,257 of the 2,080 country-years (60%) have no speech by the country's central bank in the BIS archive in the prior year. This is mostly frontier economies and early years.
- **Determinism:** text is NFC-normalised with Unix newlines and single spaces. Ties are broken by title and URL. Records are written as sorted-key JSON. The tests check that the same inputs give the same bytes.

## Output

- `data/crisisbench/dossiers/dossiers.jsonl` is not committed because it holds third-party text. Each record holds the text, its SHA-256, the character count and an evidence ledger (source, title, public date, URL) for the leak screen.
- `data/crisisbench/dossiers/manifest.json` is committed. It holds the SHA-256 of each dossier and one hash over the set, published before the lab run (item 21).

# Crisis label audit

Audit of `core/calibration/crisis_dataset.py` (99 entries: 79 crisis events, 20 stable controls), 14 December 2026.
It is step one of the sovereign crisis forecasting benchmark. The hand-curated list is to be replaced by a full
country-year panel rebuilt from primary sources. Until then, this file records what is wrong with it.

Event-level items under "Flags to verify" are from a desk review, not yet checked against the primary sources.
Each one must be confirmed against the source named in the rebuild before it is changed.

## Fixed on this branch

| Entry | Was | Now | Effect of the error |
| --- | --- | --- | --- |
| Belize standstill | `BD` (Bangladesh) | `BZ` | Bangladesh is in the 44-country universe, so the backtest scored Bangladesh 2003 as a sovereign default |
| Sri Lanka default, 2022 | `SL` (Sierra Leone) | `LK` | Sri Lanka is in the universe; its default fell out of the live panel |
| Sri Lanka EFF, 2023 | `SL` | `LK` | Same |
| Module docstring | "~220 crisis events" | 79 events, 67 distinct country-years, 20 controls | Overstated sample size |

## Method problems (not fixed here: each changes published validation numbers)

1. **The "no-skill" crisis-type prior leaks the label.** Only the stable controls have type `none`, so
   P(crisis | type) is 1 for every crisis type and 0 for `none`. `baseline_results(ALL_EVENTS)` returns
   AUC 1.0 [1.0, 1.0] for this baseline. It is shown on `/validation` as a floor a sceptic should accept.
   It is not meaningful on this dataset; remove it, or define it on a country-year panel where the type is
   a target, not an attribute.
2. **Repeated country-years are scored more than once.** 79 crisis entries cover 67 distinct country-years.
   The evaluation iterates over entries, so Ukraine 2014 and Turkey 2001 (three types each) enter the AUC
   and bootstrap three times with identical scores. This inflates n and narrows confidence intervals.
3. **Publication-lag leak.** `panel.py` keeps any figure whose observation year is before the crisis year.
   On 1 January of year T, most figures for year T-1 are not yet published.
4. **Revision leak.** `core/ingestion/imf.py` overwrites each value with its latest revision, so historical
   scores read today's revised data, not the data available at the time.
5. **Mixed definitions.** "Default" mixes onsets with continuation years (Argentina 2002, Greece 2011 and
   2012, Venezuela 2018); "civil war" mixes intrastate onsets with an interstate war (Ukraine 2022); the
   docstring says coups are successful, but Turkey 2016 failed.

## Flags to verify against primary sources

| Entry | Flag | Check against |
| --- | --- | --- |
| Belize 2003, default | Belize's first restructuring is usually dated 2006-07; a 2003 standstill needs a source | BoC-BoE sovereign default database |
| Zimbabwe 2000, default | Note says "hyperinflation onset"; hyperinflation peaked 2007-08. Arrears date to about 2000 | BoC-BoE; IMF arrears records |
| Argentina 2002, default | Continuation of the December 2001 default, not an onset | BoC-BoE |
| Greece 2010, default | 2010 was a bailout (already labelled as IMF programme); the restructuring was 2012 | BoC-BoE; Laeven & Valencia |
| Greece 2011, default | Continuation year | Same |
| Venezuela 2018, default | Continuation of the late-2017 default | Same |
| Turkey 2001, IMF programme | The 1999 SBA was augmented in 2001; the new SBA was 2002 | IMF arrangements records |
| South Africa 2015, currency | Rand fell about 25%; below the 30% rule stated in the docstring | Recompute from IMF exchange rates |
| United States 2008, banking | Laeven & Valencia date the onset to 2007 | Laeven & Valencia (2018) |
| Turkey 2001, banking | Laeven & Valencia date the onset to 2000 | Same |
| Greece 2015, banking | Capital controls, not a new onset; the systemic crisis starts 2008 | Same |
| India 2018, banking | IL&FS is not listed as a systemic banking crisis | Same |
| Ukraine 2022, civil war | Interstate war; does not fit a civil-war definition | UCDP/PRIO conflict type |
| Yemen 2015, Myanmar 2021, civil war | Escalations of conflicts active since before 2000; not onsets under a 25-death rule | UCDP/PRIO |
| Turkey 2016, coup | Failed attempt; the stated definition is successful coups | Powell & Thyne (records attempts and successes) |

## Coverage gaps (examples, not a full list)

- Defaults: Uruguay 2003, Dominican Republic 2005, Grenada 2004 and 2013, Argentina 2014 and 2020,
  Ukraine 2015, Mozambique 2016, Barbados 2018, Ecuador 2020, Suriname 2020, Russia 2022, Belarus 2022.
- Currency: Iceland 2008, Russia 2014, Ukraine 2014, Kazakhstan 2015, Angola 2016, Pakistan 2023.
- Coups: Thailand 2006, Fiji 2006, Mauritania 2008, Honduras 2009, Madagascar 2009, Niger 2010,
  Sudan 2021, Chad 2021, Mali 2021.
- Banking: Cyprus 2013 and other euro-area cases that Laeven & Valencia list from 2008.

The rebuild replaces hand-picking with rules applied to every country-year, which removes this class of gap.

## Decisions for the 80-country panel (14 December 2026)

Fixed while building `crisisbench/labels/`, before any forecast exists:

- **Coups** (Powell & Thyne, version 29 August 2026): only successful coups are onsets. Failed attempts, such as Turkey 2016, are kept as a separate series.
- **Civil war** (UCDP/PRIO ACD 25.1): onset when an intrastate conflict on the government's side reaches 1,000 battle deaths in a year after two years without one. Interstate wars do not count (Ukraine 2022). UCDP conflict 418, United States vs al-Qaida, is excluded as transnational terrorism. UCDP 25.1 ends in 2024, so 2025 is coded by hand.
- **Currency** (Laeven & Valencia rule on World Bank annual average rates): years before a currency switch are converted at the fixed rate (euro adoptions, Ecuador and El Salvador dollarisation), otherwise each switch would look like a crash. Zimbabwe 2025 is left for hand-coding. Four onsets are official-rate unifications rather than market collapses and need a decision before freezing: Iran 2002, Myanmar 2012, Uzbekistan 2017, Lebanon 2023.
- **Five-year window:** the rule keeps only the first crisis in any five years, so Argentina 2018 is absorbed by Argentina 2014. The 2026 Laeven & Valencia update covers banking crises only, so there is no newer official list to check these currency dates against. The 2020 edition's currency list (to 2017) could be used as a partial cross-check.
- VisibleHand's hand-curated list included 11 events in countries outside the 80-country universe (for example Mali 2012 and Guinea 2021). They stay out of the panel.

- **Sovereign defaults** (BoC-BoE 2026 edition, data to 2025): onset when defaulted debt on bonds, bank loans and local-currency debt rises by at least US$100m and by at least half the previous year's stock, first year per 5-year window. Arrears to official creditors (which include rescheduling and rollover deals) and to suppliers and oil companies (Egypt 2012) are left out. They are listed by `boc_boe.review_list()`. Countries missing from the database never defaulted and are coded 0. Flag: Venezuela 2016 is a US$255m local-currency default that absorbs the US$17bn bond default of 2017.
- **Banking crises** (Laeven & Valencia 2026, Table A1, read from the PDF): crisis start years. The paper marks seven cases in the universe as borderline: Switzerland, France, Hungary, Kazakhstan and Russia in 2008, Vietnam 2022 and Sri Lanka 2023. These are not onsets by default, pending a decision.
- **IMF programmes** (MONA): approval of a new non-precautionary lending arrangement with none in effect in the previous 12 months. Flexible and precautionary credit lines and non-lending instruments are left out. MONA lacks arrangements approved before about mid-2002 (for example Turkey's of February 2002 and Argentina's of March 2000), so 2000-2001 are unlabelled. Onsets in 2002-2006 are flagged: at least Argentina 2003, Uruguay 2002 and Turkey 2005 are known successors of programmes missing from MONA and should become 0 once checked.

Comparison with the old list: `docs/research/label_compare.md`. Coverage: `docs/research/label_coverage.md`.

## Decisions taken 14 December 2026

1. **Borderline banking crises are not onsets.** The seven borderline cases in the universe (Switzerland, France, Hungary, Kazakhstan and Russia in 2008; Vietnam 2022; Sri Lanka 2023) stay out of the main label, because the paper says they did not meet its definition. `laeven_valencia.onsets(include_borderline=True)` gives the robustness variant.
2. **Official exchange-rate unifications are not currency crises.** Iran 2002, Myanmar 2012, Uzbekistan 2017 and Lebanon 2023 are removed before the 5-year window is applied (`currency_rule.UNIFICATIONS`). Lebanon's real collapse is hand-coded as 2020 in `data/crisisbench/hand_coded.csv`, from the parallel-market rate.
3. **Arrears to official creditors are not defaults in the main label.** `boc_boe.onsets(include_official=True)` is the robustness variant. It adds 64 onsets and drops 12, including Mexico 2017, China 2010 and South Africa 2007, which shows how noisy official-arrears data are as a crisis signal.

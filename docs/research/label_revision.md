# Outcome review, 15 December 2026

This revision adds 255 observed outcomes. It leaves 42 of 12,480 cells unresolved and retains 183 onsets. Rebuild with the labels.build_panel and labels.compare modules after restoring the inputs below alongside the original sources. Use the isolated interpreter in [the reproduction notes](ec27/README.md). Rebuild all label-dependent requests and scores together. Never substitute a later release under the same freeze.

## IMF programme history

The historical MONA page denied access. We used the [IMF Monitor programme series](https://imfmonitor.org/programs/index.html) through 30 September 2026 as a supplement. Keep the [workbook](https://imfmonitor.org/files/programs/IMFMonitor_Programs_Raw.xlsx) at data/raw/crisisbench/history.xlsx outside the MONA directory. Its SHA-256 is a3a7a11558c2ab61dc54e644425245c7f5461f4326eec898e12c9d6a86beecc6. The loader rejects other versions.

Take SBA, ECF and EFF spells approved through 2002 that ended in 1999 or later. Give MONA priority when approvals differ by at most seven days (Côte d’Ivoire and Tanzania). Use the original precautionary designation from [IMF Table A1](https://www.imf.org/-/media/websites/imf/imported-full-text-pdf/external/np/pp/eng/2006/_032306p.pdf#page=33) even if borrowers subsequently drew funds. The supplement uses a country and approval-year crosswalk. Review that crosswalk before changing sources. Require 365 days since the end of every preceding eligible spell.

| Decision | Cases and evidence |
|---|---|
| Fill all 160 early cells | New onsets in Ecuador and Kenya in 2000, Ethiopia, Sri Lanka and Vietnam in 2001 |
| Remove five apparent starts | Prior programmes ended in Ghana on 2002-11-30, Kenya on 2003-08-03 and Sri Lanka on 2002-09-19 before 2003 approvals, and Cameroon on 2004-12-20 and Turkey on 2005-02-03 before 2005 approvals |
| Keep starts after review | Argentina 2003 and Uruguay 2002 had precautionary predecessors. Ecuador 2003 and Côte d’Ivoire 2002 pass the gap rule. Bangladesh and Dominican Republic 2003 have no qualifying predecessors |

## War, currency and default

The [UCDP/PRIO 26.1 release](https://ucdp.uu.se/downloads/) adds all 80 observations in 2025, none positive, and revises Yemen’s onset from 2011 to 2009. Keep [the archive](https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-261-csv.zip) at data/raw/crisisbench/ucdp/ucdp-prio-acd-261-csv.zip. Its SHA-256 is 5f951743222964674a446e32a5a871077b29bd13349588d85fc59953d89c878a.

The currency rule resolves 15 negatives using the five-year exclusion following an observed onset or observed depreciation below 30% even when acceleration cannot be computed. It does not interpolate rates. The following WDI gaps still prevent classification under the chosen rule.

| Country | Years | Country | Years |
|---|---|---|---|
| IQ | 2003–04 | IR | 2024–25 |
| MM | 2021–25 | SD | 2023–25 |
| TZ | 2025 | UZ | 2002–13 |
| VE | 2021–25 | VN | 2025 |
| YE | 2024–25 | ZW | 2013–21 |

Exclude the unresolved observations and report their distribution. This can underrepresent severe distress. The [evaluation sensitivity table](ec27/generated/rankings.tex) excludes currency entirely and restricts currency to countries with complete series.

Keep the documented Lebanon 2020 parallel-rate exception. Keep Venezuela 2016 at the first qualifying increase ($255 million), despite the larger 2017 default. The [refits](ec27/generated/refits.tex) drop Lebanon’s exception and move Venezuela to 2017 separately, recomputing histories, buffers and comparisons in memory. Both leave the oracle threshold at seven. The primary panel is unchanged.

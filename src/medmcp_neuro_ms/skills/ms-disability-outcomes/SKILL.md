---
name: ms-disability-outcomes
description: MS disability outcomes from a long EDSS visits table — baseline EDSS, follow-up per subject, time to an EDSS milestone, confirmed disability accrual (CDA), PIRA and RAW through the R package msprog — as one row per subject for a survival analysis
license: Apache-2.0
compatibility: Requires the medmcp-neuro-ms MCP server (console script medmcp-neuro-ms); cda=True needs R and msprog, which the image has.
---

# MS disability outcomes (EDSS milestone, CDA, PIRA/RAW)

One tool, `ms_disability_events`, turns a long EDSS table (one row per visit: subject,
date, EDSS) into one row per subject: baseline EDSS, follow-up, and the outcomes asked
for. It computes no statistics; the CSV goes to a survival analysis.

## When to use

- "Time to EDSS 6.0", "time to first confirmed disability accrual / progression",
  "PIRA", "RAW", "who has enough EDSS follow-up", "baseline EDSS at the baseline scan".
- Not for lesion load: that is `segment_ms_lesions` / `segment_ms_lesions_batch`.

## Steps

1. **Look at the tables first.** Name the subject, date and EDSS columns. CSV or TSV;
   `;` separators, decimal commas (`1,5`) and `dd.mm.yyyy` dates are read as such. Other
   date styles (`01/02/2020`) need `date_format` (ask the user which order it is).
2. **Baseline.** With a baseline date per subject (e.g. the baseline MRI) pass
   `baseline_path` + `baseline_date_column`; the baseline EDSS is the visit nearest that
   date within `baseline_window_days` (or the last before / first after:
   `baseline_visit`). Without it each subject's first visit is the baseline.
3. **Follow-up rules** from the study: `min_followup_visits`, `max_gap_days` (730 = "a
   visit at least every two years"), `min_followup_days`, `min_visits_apart_days` (182 =
   "two EDSS visits six months apart"). Nobody is dropped: `eligible` and
   `excluded_reason` say who fails which rule.
4. **Outcomes, only those asked for:**
   - EDSS milestone: `milestone_edss` (e.g. 6.0). The event is the first visit at or
     above it, not confirmed; say so. `milestone_eligible` also requires EDSS below the
     milestone at baseline.
   - CDA: `cda=True`. Add `relapses_path` + `relapse_date_column` for PIRA/RAW. Defaults:
     roving baseline (also re-baselined after a confirmed improvement), confirmation at
     least 182 days later with no upper limit, a visit from 30 days before to 90 days
     after a relapse onset is relapse-associated. Put the study's own numbers in the
     arguments and say which defaults you kept. `cda_eligible` uses the follow-up rules
     only; the milestone plays no part in it.
5. **Report** `tell_the_user`: subjects, eligible, events per outcome, visit rows left
   out. Report `cda_type` "undefined" (only the confirmation visit is near a relapse) as
   its own count; do not fold it into RAW or PIRA.
6. **Hand off** the CSV to a survival analysis: `milestone_time_days` /
   `milestone_event` with `milestone_eligible == 1`, or `cda_time_days` / `cda_event`
   (`pira_*`, `raw_*`) with `cda_eligible == 1`. Join covariates (e.g. baseline lesion
   volume from `segment_ms_lesions_batch`'s `lesion_volumes.csv`) by subject first.

## Study-specific rules

The tool has only the established, general settings. A rule of one study (leave out
visits within 30 days after a steroid course, an EDSS only from certain raters, a
different subject id format) is applied to the input tables first: a short script or a
table tool that writes a filtered visits table, which is then passed here. Say what it
removed.

## Gotchas

- Never show subject identifiers, dates or row values; counts only.
- One baseline date per subject: the tool refuses a subject twice in the baseline table.
- msprog writes its version and every argument it was given to the table's `.json` sidecar;
  cite msprog (Montobbio et al., Mult Scler J 2026, doi:10.1177/13524585261478492) when
  CDA/PIRA/RAW is reported.
- `cda=True` outside the image (no Rscript) fails with a message saying so; do not try
  to install R.

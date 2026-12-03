# Study R1, dated version of 2026-12-03: the blind panel rating of the synthetic patient

Status: APPROVED by the owner on 2026-12-03.

Adopts docs/proposals/BLIND_RATING_PROTOCOL_DRAFT.md, SHA-256
33160aef80390e317180744b8bc2834cc56cba6ae8e3a1638f2ab7e41b658dc9, as committed at MD_FM 3f06f02 ("the protocol"),
sections 1 to 6 and 8 to 10 and appendix A, with the scripts it names at that commit: scripts/blind_rating_kit.py
(SHA-256 f3f242ffb5363169348ee18906def76f8e11b83d877506f494e921961563fe0b), scripts/blind_rating_score.py (SHA-256
f61a2b652573b1a793a520c9c5d7ff5673aed2882eb5f40817b33b3819e8d225) and scripts/blind_rating_panel.py (SHA-256
60d0ba178aeff16594227ec17b63c23cde5e48a8a5ab813f9afc5ddb9b45a6cc). The protocol's section 7 (PROPOSALS) is replaced by
section 2 below; where this file and the protocol disagree, this file governs. Written on 2026-12-03:
the owner accepted the recommended lines (the protocol's proposals, the grade line read on the
lower bound of its interval) and the dropping of the timing step. English, no em-dashes.

How it becomes binding. The owner reads this file and approves it in writing; the registration is then run, from D:\MD_FM\mdfm
with PYTHONDONTWRITEBYTECODE=1, `C:/Users/vasqu/anaconda3/envs/mdfm/python.exe scripts/register_dated_rule.py --gate R1
--path docs/rules/R1_PANEL_RULE_2026-12-03.md --expect <the SHA-256 prefix given with the text> --approved-on
YYYY-MM-DD`, which changes only the status line above and records the file's SHA-256. No final kit is built before
that, and no rating is scored before the final kit's record is committed.

## 1. Design (the protocol's section 10.1, fixed)

- The primary panel: three movement-disorder neurologists, coded neurologue_1, neurologue_2 and neurologue_3 (codes,
  never names, in the tree and in the results). None has seen the captioned skeleton catalogue, the catalogue draft or
  any captioned clip, and none is the collaborating neurologist of catalogue 5.1; the owner states it when scoring
  (--raters-not-exposed). No secondary panel in R1.
- One final kit for the three, built once by:
  `scripts/blind_rating_kit.py --n-items 120 --n-sessions 3 --n-ladders 18 --reference-folder
  F:/MD_FM/synth_viewer/references_open --references ref_R1_seated,ref_R2_standing,ref_R3_walking`, its seed drawn at
  random by the kit, the kit's own refusals applying (at least 60 A3 items, the reference check under 0.10, the kit
  script equal to HEAD). Its record reports/synth/blind/key_sha256.json is committed before the rater's folder leaves.
  The three raters receive the same rater's folder; the key's folder never leaves the owner's machine.
- Timing: the instructions announce three sessions of 40 items of about 80 minutes each (two minutes an item, the
  clinical review's estimate); the protocol's step 8.2 (the owner times ten items) is dropped, since every rater
  records the start and end of each session and the scorer reports the real time.
- Scales: the form reproduces no scale text; each rater names the scale item from clinical practice (appendix A).

## 2. Decision lines (replace the protocol's section 7)

The panel's readings are those of the protocol's section 10.2 (scripts/blind_rating_panel.py). R1 reads GO (the clips
carry their sign and grade well enough to report, and to go to the photoreal layer) when all of L1 to L5 hold.

- L1, phenomenology: P2 (the share of first showings a strict majority of the panel labels right) at least 0.70, and
  the lower bound of its series cluster bootstrap interval at least 0.55.
- L2, grades: the lower bound of P1's 95 percent series bootstrap interval (the quadratic-weighted kappa between the
  intended grade and the panel's median grade on the A3 items) at least 0.60, and the absolute mean signed difference
  (rated minus intended) at most 0.5 grade for at least two of the three raters.
- L3, normal detection: for at least two of the three raters, at least 0.70 of the normal items without a partner in
  the kit rated normal, and at most 0.15 of the symptom items whose intended grade is above 1 rated normal.
- L4, severity order: for at least two of the three raters, at least 0.70 of the rated symptom pairs of a series
  concordant (concordant over concordant, discordant and tied, the protocol's A4).
- L5, realism: for at least two of the three raters, a median realism of at least 3, for the symptom items and for
  the normal items.

Reported beside the lines, without a line: the inter-rater ceilings (ICC(2,1) of the grades, Fleiss' kappa of the
labels) and the reading "P1 at or above the ICC's lower bound" (the clips carry their grade as well as the raters
agree with one another); every rater's own readings A1 to A7; the test-retest A6; the time per item.

Outcomes.
- GO: L1 to L5 hold.
- REWORK: a line fails while P2 and P1 (their points) stay at or above 0.40. The groups the protocol's section 7 flags
  (fewer than half recognised by the panel's majority, median realism 2 or below, more discordant than concordant
  pairs, a named rendering artefact) are reworked, a new kit is built with a new seed and rated by the same raters
  after at least four weeks; the second reading is reported with the first, never instead of it.
- BACK TO DESIGN: P2 or P1 (its point) below 0.40; the skeleton layer goes back to design before any family is
  reworked.
A failed R1 is reported as such in the flagship paper.

## 3. What is fixed before any rating

This file's SHA-256 in docs/rules/gate_rule_hashes.csv (gate R1); the final kit's record (the key's SHA-256, the
seed, the HEAD) committed; the scorers at the SHA-256 above. Adjudication follows the protocol's section 6 (from the
intended item, the rater's text and comment only, never from the grades) and is kept beside the results.

# Adaptives Lernen HS26 (Pilot)

Open module 11, "Adaptiver Kompetenztest", in FLAPS. Module 10 is a separate IRT teaching laboratory with simulated data and no Supabase persistence. The first nine modules remain unchanged. The local practice mode works without a database, with session-only scores. The separate original competence test (including its open case studies) is not copied into FLAPS. This additional mode contains 110 single-choice items with five answer alternatives, eleven per lecture, including 20 additional exercises after peer review. New attempts use course_items_hs26_v3.json. Both preceding banks (50 four-option items and 90 five-option items) remain unchanged for resuming earlier attempts.
The bank is a pilot draft; expert beta values are not empirical parameters.

## Setup (before exposing the course to students)

1. Use a dedicated Supabase project, preferably an institutionally approved EU
   region. In SQL Editor run supabase/setup_course_cat.sql once. The tables
   use a tt_cat_ prefix. Do not run destructive migrations on existing data.
2. Before deploying main, run supabase/course_cat_v24.sql once after the base setup. For older four-option databases, also run supabase/allow_five_options.sql once. Also run supabase/course_cat_delete_attempt.sql once for per-attempt deletion. All these migrations have already been applied to the FLAPS project.
3. Add these Streamlit secrets via the app settings, never commit them:

    SUPABASE_URL = "https://YOUR-PROJECT.supabase.co"
    SUPABASE_SERVER_KEY = "YOUR_SERVER_ONLY_SECRET_KEY"
    TT_CAT_COURSE_CODE = "LONG_RANDOM_COURSE_CODE"
    TT_CAT_ADMIN_CODE = "DIFFERENT_LONG_RANDOM_ADMIN_CODE"
    TT_CAT_CALIBRATION_VERSION = "expert-v1"
    TT_CAT_ROUND = "HS26-Runde-1"

A legacy service_role JWT also works, but keep it server-only. No client-side
access to the database tables is granted. Do not use a service key from a
project containing unrelated sensitive data. No OpenAI key is needed.

## Student experience

- Optional nickname, generated fallback pseudonym and recovery code. No names,
  email addresses or student IDs. Administrators can erase the nickname and hide
  the profile from the leaderboard without deleting response data.
- Local practice: all 110 items, without repetition in a single pass. Restart
  any time; no persistent data. Connected practice: all 110 items, saved progress
  and immediate feedback. Existing shorter attempts retain their original length.
- Competition: 20 adaptive items (two per lecture), feedback at the end, repeat
  attempts allowed. The best score per participant is displayed within the
  current bank/calibration/round. Previously seen items are preferred less, not
  excluded. Scores may reflect practice and memorisation, not just ability.
- Optional calibration round: 20 randomly selected previously unseen items
  (two per lecture), once per bank per participant; no individual solutions.
  Prefer this round before practice. Participation and response storage are
  voluntary. Each response and pending item are persisted server-side.
- EAP with N(0,1) prior. Parameters and test length remain fixed within attempts.
  Score = round(500 + 100 * EAP), not a grade or validated norm.

## Calibration

In module 11 select Dozierendenbereich directly and enter TT_CAT_ADMIN_CODE (no participant profile required). The dashboard refreshes
automatically every 60 seconds during the active authenticated admin session
and whenever opened. New data trigger a regularized 1PL MML re-estimation
using the accumulated sample; no background worker runs when the admin
session is closed. An explicit refresh is also available.

Choose dedicated calibration rounds (recommended), or first ranked attempts
(exploratory). The estimator excludes repeated exposures and uses only the
first eligible attempt per participant, with prior answered equivalents from
older banks excluded. The model uses a fixed N(0,1) latent distribution and
a weak penalty towards expert beta values. Missing-by-design entries contribute
no likelihood. Provisional estimates are shown as soon as suitable data exist;
unobserved items retain expert values. No provisional estimates are activated
automatically.

A version can be saved only when each item has at least 30 eligible answers
including at least five correct and five incorrect, and the incidence design
is connected. These are pilot safeguards, not proof of psychometric adequacy.
Review dimensionality, item/model fit, local dependence, DIF, uncertainty,
sampling and scale linking outside this preliminary estimator before approval.
The lecturer can then save and activate a new version in the app. Active
versions are stored per bank in Supabase; no secrets edit is required.
Each new calibration gets a separate leaderboard and existing attempts retain
their original version. The Rasch CML test in module 10 is a separate simulation.

## Live item analysis and test-data deletion

Module 11 has separate Live-Itemanalyse and Dozierendenbereich entries.
Modules 5 and 10 offer empirical course data as an alternative to simulation.
Students use the course code or existing course session; no administration
code or new participant profile is required. Only aggregate first-response
statistics are displayed: item-specific results require at least 10 profiles;
exploratory item-rest correlations require 20 eligible complete 20-item
attempts; distractor frequencies require at least 20 responses, 10 wrong
answers, and no nonempty cell below 3. Distractors are sorted without stable
option labels. Wilson intervals concern proportions, not beta uncertainty.
The displayed 1PL curves are model-implied, not empirical fit diagnostics.
The aggregate cache expires after 60 seconds. The admin can refresh manually.

Under Testdaten löschen, filter and select a single attempt, inspect its
response count and confirm deletion. The database deletes that attempt and
dependent responses atomically. Other attempts and the participant profile
remain intact. The current session invalidates candidate caches and the shared
aggregate cache. Previously saved/activated calibrations are immutable and
must be re-estimated if deleted data influenced them. An open attempt deleted
by an administrator cannot save further responses because its foreign key is
no longer valid. No ordinary student has a deletion control.

## Security and deployment limitations

This is an educational low-stakes prototype. A course access code does not
verify student identity or prevent multiple pseudonyms. Public source code
includes the pilot bank and answer keys: do not use it for a high-stakes
assessment or a prize competition. For stronger integrity, move the bank
to private server-side storage and use institutional authentication.
Before launch, review institutional data-protection requirements, retention,
deletion and consent/participation procedures, recovery-code handling, rate
limiting, operational logs and concurrent-session behaviour. No personal data should be collected before these checks and an integration test.
Local practice is not persisted or used for calibration; the public bank makes ranking a low-stakes exercise.

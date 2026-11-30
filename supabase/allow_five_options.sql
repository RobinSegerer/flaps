-- Existing installations only. Already applied to the FLAPS project.
BEGIN;
ALTER TABLE public.tt_cat_responses DROP CONSTRAINT tt_cat_responses_selected_key_check,
  ADD CONSTRAINT tt_cat_responses_selected_key_check CHECK (selected_key IN ('A','B','C','D','E'));
COMMIT;

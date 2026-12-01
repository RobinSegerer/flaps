alter table public.tt_cat_responses drop constraint tt_cat_responses_attempt_id_fkey, add constraint tt_cat_responses_attempt_id_fkey foreign key (attempt_id) references public.tt_cat_attempts(id) on delete cascade;
grant delete on public.tt_cat_attempts to service_role;

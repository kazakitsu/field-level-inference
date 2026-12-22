"""fli.runner: one chain from its initial state through the warmup to committed draws,
resumable at every step (design 3.4, 5.3, 6).

Modules: `context` (static context of a run), `datafiles` (data files, fingerprints, job
record), `init` (initial state), `target` (target density and saved outputs), `batches` (the two
compiled loops), `tuning` (the tuning file), `budget` (time budget and signals), `chain` (the
state machine, `advance`, and the warmup and sampling phases), `commands` (`fli bench`,
`fli mock`, `fli status`, `fli export-state`).
"""

"""fli.io: run directory, checkpoints and draw parts (design 6.2-6.4).

Plain Python + numpy; nothing here imports jax.  Headers are JSON-serializable dicts and states
are dicts of numpy arrays.
"""

from fli.io.atomic import (
    SCHEMA_VERSION,
    append_jsonl,
    array_checksum,
    remove_stale_tmp,
    write_bytes_atomic,
    write_json_atomic,
    write_npz_atomic,
)
from fli.io.checkpoint import (
    KEEP_CHECKPOINTS,
    CheckpointError,
    load_checkpoint,
    load_latest,
    load_sidecar,
    save_checkpoint,
)
from fli.io.draws import chain_numbers, commit, load_chain, load_chains, recover, write_part
from fli.io.rundir import (
    ChainBusyError,
    ChainLock,
    chain_dir,
    init_run,
    log_event,
    read_events,
    read_run,
    write_env,
)

__all__ = [
    "KEEP_CHECKPOINTS",
    "SCHEMA_VERSION",
    "ChainBusyError",
    "ChainLock",
    "CheckpointError",
    "append_jsonl",
    "array_checksum",
    "chain_dir",
    "chain_numbers",
    "commit",
    "init_run",
    "load_chain",
    "load_chains",
    "load_checkpoint",
    "load_latest",
    "load_sidecar",
    "log_event",
    "read_events",
    "read_run",
    "recover",
    "remove_stale_tmp",
    "save_checkpoint",
    "write_bytes_atomic",
    "write_env",
    "write_json_atomic",
    "write_npz_atomic",
    "write_part",
]

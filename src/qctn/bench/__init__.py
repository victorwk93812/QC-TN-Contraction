"""An open benchmark of contraction plans: three record types in plain JSON-lines files.

`network` (what is contracted), `plan` (one run of a plan generator on a network) and `timing` (one timed
execution of a plan), linked by content hashes. `records` holds the schema, the hashes, the validator and the
loader; `provenance` what a run records about its machine and software; `protocol` the order in which a
circuit's plans are timed, with the MinFill plan as a control at the start, middle and end. The format and how
to add a generator, a backend or a machine: `src/notes/ext-benchmark.md`.
"""
from qctn.bench.records import (FORMAT, Dataset, check, digest, from_ssa, make, network_hash, plan_hash,
                                read_jsonl, stats, to_ssa, validate, write_jsonl)

__all__ = ["FORMAT", "Dataset", "check", "digest", "from_ssa", "make", "network_hash", "plan_hash", "read_jsonl",
           "stats", "to_ssa", "validate", "write_jsonl"]

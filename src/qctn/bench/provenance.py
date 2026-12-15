"""What a benchmark run records about the software and the machine it ran on.

Machines are named by class (CPU model, number of CPUs the process may use, whether it is a scheduler job), not
by hostname. Timings do carry the node name and GPU index: a device is part of what was measured.
"""
from __future__ import annotations

import os
import platform
import re
import socket
import subprocess
from functools import lru_cache
from pathlib import Path

from qctn import builders

REPO = Path(__file__).resolve().parents[3]
# solver directory under external/solvers (as scripts/setup_solvers.sh fetches it) per generator
SOLVER_DIR = {"fc": "flow-cutter-pace17", "tamaki": "PACE2017-TrackA", "jdrasil": "Jdrasil",
              "minfill_mrs": "minfill_mrs", "minfillbg_mrs": "minfillbg_mrs"}
# seeds the solvers run with when `qctn.plans.pace.command` gets none (see that module)
DEFAULT_SEED = {"fc": 0, "tamaki": 42, "jdrasil": 42}


def _run(cmd: list[str], cwd=None) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, cwd=cwd).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance never stops a run
        return ""


@lru_cache(maxsize=None)
def code_version() -> str:
    """`qctn@<commit>` of the checkout this module is in, with `+dirty` if `src/qctn` has uncommitted changes."""
    here = Path(__file__).parent
    sha = _run(["git", "rev-parse", "--short", "HEAD"], cwd=here)
    if not sha:
        return "qctn@unknown"
    dirty = _run(["git", "status", "--porcelain", "--", str(REPO / "src" / "qctn")], cwd=here)
    return f"qctn@{sha}" + ("+dirty" if dirty else "")


def builder_version() -> str:
    return f"qctn.builders/{builders.BUILDER_VERSION}"


@lru_cache(maxsize=None)
def solver_commits() -> dict[str, str]:
    """{solver directory: pinned commit} from `scripts/setup_solvers.sh` (`fetch <dir> <url> <commit>`)."""
    f = REPO / "scripts" / "setup_solvers.sh"
    if not f.exists():
        return {}
    return {m[1]: m[2] for m in re.finditer(r"^fetch\s+(\S+)\s+\S+\s+([0-9a-f]{7,40})\s*$", f.read_text(), re.M)}


@lru_cache(maxsize=None)
def java_version() -> str:
    from qctn.plans.pace import java

    try:
        out = subprocess.run([java(), "-version"], capture_output=True, text=True, timeout=30).stderr
    except Exception:  # noqa: BLE001
        return "unknown"
    m = re.search(r'version "([^"]+)"', out)
    return m[1] if m else "unknown"


def generator_version(generator: str) -> str:
    """Solver repository and commit (and the JVM for the Java solvers), or this code's commit."""
    d = SOLVER_DIR.get(generator)
    if d is None:
        return code_version()
    v = f"{d}@{solver_commits().get(d, 'unknown')[:7]}"
    if generator in ("tamaki", "jdrasil"):
        v += f"; java {java_version()}"
    return f"{v}; {code_version()}"


def effective_seed(generator: str, seed: int | None = None) -> int | None:
    """The seed the generator runs with; None for the deterministic ones."""
    if generator not in DEFAULT_SEED:
        return None
    return DEFAULT_SEED[generator] if seed is None else seed


@lru_cache(maxsize=None)
def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return " ".join(line.split(":", 1)[1].split())
    except OSError:
        pass
    return platform.processor() or platform.machine()


def host_class() -> str:
    """CPU model, CPUs available to this process, and whether it runs inside a Slurm job."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 0
    kind = "slurm job" if os.environ.get("SLURM_JOB_ID") else "interactive"
    return f"{cpu_model()}; {n} cpus; {kind}"


def node_name() -> str:
    return os.environ.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0]


def library_versions(backend: str = "cupy") -> dict:
    import numpy as np

    v = dict(python=platform.python_version(), numpy=np.__version__, qctn=code_version())
    if backend == "cupy":
        import cupy

        v.update(cupy=cupy.__version__, cuda_runtime=cupy.cuda.runtime.runtimeGetVersion(),
                 cuda_driver=cupy.cuda.runtime.driverGetVersion())
    return v


def device_state() -> dict:
    """The visible GPU right now, from `nvidia-smi`: utilisation (%), memory in use (MiB), temperature (C),
    clock (MHz), and the compute processes on it that are not this one (`others`, `others_mib`). A GPU another
    process is using is not a clean place to time; an idle one sits at a low clock. Empty without `nvidia-smi`."""
    q = "utilization.gpu,memory.used,temperature.gpu,clocks.sm"
    out = _run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"])
    v = [x.strip() for x in out.splitlines()[0].split(",")] if out else []
    if len(v) != 4:
        return {}
    num = [int(x) if x.lstrip("-").isdigit() else None for x in v]
    d = dict(util=num[0], mem_mib=num[1], temp=num[2], clock_mhz=num[3], others=0, others_mib=0)
    apps = _run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
    for line in apps.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 2 and p[0].isdigit() and int(p[0]) != os.getpid():
            d["others"] += 1
            d["others_mib"] += int(p[1]) if p[1].isdigit() else 0
    return d


def slurm_gpu_index() -> int | str | None:
    """The node's index of the GPU Slurm gave this job (`scontrol show job -d`: `GRES=gpu:...(IDX:k)`), or None.
    Inside a job that is confined to its GPU, `nvidia-smi` and CUDA number the visible device 0 whichever it is."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    m = re.search(r"GRES=\S*\(IDX:([0-9,-]+)\)", _run(["scontrol", "show", "job", "-d", job]))
    if not m:
        return None
    return int(m[1]) if m[1].isdigit() else m[1]


def device(backend: str = "cupy") -> dict:
    """`model`, `index`, `uuid`, `pci_bus` and `memory_gb` of the device the process uses (the CPU model for
    numpy). `index` is the node's index of the GPU: Slurm's inside a job, `nvidia-smi`'s otherwise."""
    if backend != "cupy":
        return dict(model=cpu_model(), index=None, uuid=None, memory_gb=None)
    import cupy

    p = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)
    d = dict(model=p["name"].decode(), index=None, uuid=None, pci_bus=None,
             memory_gb=round(p["totalGlobalMem"] / 2**30, 1))
    out = _run(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader,nounits"])
    if out:
        v = [x.strip() for x in out.splitlines()[0].split(",")]
        if len(v) == 3:
            d.update(index=int(v[0]) if v[0].isdigit() else v[0], uuid=v[1], pci_bus=v[2])
    s = slurm_gpu_index()
    if s is not None:
        d.update(index=s, index_from="slurm")
    return d

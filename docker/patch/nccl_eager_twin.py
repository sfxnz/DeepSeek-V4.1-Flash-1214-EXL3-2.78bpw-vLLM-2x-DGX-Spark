# SPDX-License-Identifier: MIT
# Adapted from sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark (MIT).
"""NCCL graph mixing off, made safe by an eager-only twin communicator.

DSV41_NCCL_EAGER_TWIN=1 in run.sh. The patch stays off when unset.

Why: With NCCL's default NCCL_GRAPH_MIXING_SUPPORT=1 every collective captured into a
CUDA graph carries external serialEvent wait/record nodes on NCCL's device and host
strong streams (graphUsageMode=2), and an eager launch on a communicator that owns
graph plans can be queued behind graph host nodes. Splitting captured collectives onto
the stock communicator (graphUsageMode=0) and non-captured collectives onto an eager
twin communicator removes mixing overhead while keeping eager logits/embed collectives
safe.

Safety & anchor gating:
  - Validates NCCL version against VALIDATED_NCCL ("2.30.7", "2.31.2") with exact
    version-matched ncclConfig_t struct layouts (`_NcclConfig23007`, `_NcclConfig23100`).
  - Validates CudaCommunicator.__init__ anchors and every public PyNcclCommunicator
    method against ROUTED / FAN_OUT / PASS / REFUSED / IGNORED before patching.
  - Any mismatch disarms cleanly and resets NCCL_GRAPH_MIXING_SUPPORT=1 so graph mixing
    stays enabled safely.

Top-level imports are stdlib-only.
"""
from __future__ import annotations

import ctypes
import inspect
import os

LOG_ENGAGED = "dsv41: nccl eager twin engaged"
LOG_DISARMED = ("dsv41: nccl eager twin DISARMED", "dsv41: nccl eager twin REFUSED")

ENV = "DSV41_NCCL_EAGER_TWIN"
ENV_GRAPH_CTAS = "DSV41_NCCL_GRAPH_MAX_CTAS"
MIXING_ENV = "NCCL_GRAPH_MIXING_SUPPORT"

ROUTED = (
    "all_reduce",
    "all_gather",
    "all_gatherv",
    "reduce_scatter",
    "reduce_scatterv",
    "reduce",
    "scatter",
    "send",
    "recv",
    "broadcast",
    "batch_isend_irecv",
)
FAN_OUT = ("destroy", "suspend", "resume")
PASS = ("group_start", "group_end")
REFUSED = (
    "register_comm_window",
    "register_comm_window_raw",
    "deregister_comm_window",
)
# Some PyNccl versions also expose a stream binding API. The pinned 0909
# implementation does not. Binding one communicator would bypass routing.
OPTIONAL_REFUSED = ("bind_stream",)
IGNORED = ("from_unique_id_bytes",)

INIT_ANCHORS = (
    "self.pynccl_comm = PyNcclCommunicator(",
    "group=self.cpu_group if tcp_store_group is None else tcp_store_group",
)
INIT_PARAMS = ("cpu_group", "device", "unique_name", "tcp_store_group")
VALIDATED_NCCL = ("2.30.7", "2.31.2")


def lever_on(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0") == "1"


def nccl_version() -> str:
    """Version of the NCCL library vLLM's PyNccl loads."""
    from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary

    return NCCLLibrary().ncclGetVersion()


def check_nccl_version(version: str) -> None:
    if version not in VALIDATED_NCCL:
        raise RuntimeError(
            f"NCCL {version} is not validated for {MIXING_ENV}=0 "
            f"(validated: {', '.join(VALIDATED_NCCL)})"
        )


def group_kind(unique_name: str) -> str:
    """'tp' for vLLM's TP group ('tp:0'), else the name's prefix."""
    return (unique_name or "").split(":", 1)[0]


def stream_positions(pynccl_cls) -> dict[str, int]:
    """Positional index (self excluded) of each routed method's 'stream' parameter."""
    out = {}
    for name in ROUTED:
        params = list(inspect.signature(getattr(pynccl_cls, name)).parameters)
        if "stream" not in params:
            raise TypeError(f"PyNcclCommunicator.{name} has no stream parameter")
        out[name] = params.index("stream") - 1
    return out


def check_anchors(comm_cls, pynccl_cls) -> None:
    """Raise if CudaCommunicator/PyNcclCommunicator differ from what the router covers."""
    init = comm_cls.__init__
    src = inspect.getsource(init)
    for anchor in INIT_ANCHORS:
        if anchor not in src:
            raise RuntimeError(f"CudaCommunicator.__init__ anchor missing: {anchor!r}")
    params = inspect.signature(init).parameters
    for name in INIT_PARAMS:
        if name not in params:
            raise RuntimeError(f"CudaCommunicator.__init__ has no {name!r} parameter")
    public = {
        n
        for klass in pynccl_cls.__mro__[:-1]
        for n, v in vars(klass).items()
        if not n.startswith("_") and (callable(v) or isinstance(v, (classmethod, staticmethod)))
    }
    known = set(ROUTED) | set(FAN_OUT) | set(PASS) | set(REFUSED) | set(OPTIONAL_REFUSED) | set(IGNORED)
    missing = sorted((set(ROUTED) | set(FAN_OUT) | set(PASS)) - public)
    unknown = sorted(public - known)
    if missing or unknown:
        raise RuntimeError(f"PyNcclCommunicator API changed: missing {missing}, unrouted {unknown}")
    stream_positions(pynccl_cls)


class GraphEagerRouter:
    """Stands in for CudaCommunicator.pynccl_comm."""

    def __init__(self, graph, eager, capturing, name: str, positions: dict[str, int], log=print):
        d = self.__dict__
        d["_graph"], d["_eager"], d["_capturing"] = graph, eager, capturing
        d["_name"], d["_positions"], d["_log"] = name, positions, log
        d["_n_graph"], d["_n_eager"], d["_reported"] = 0, 0, False

    def _pick(self, method: str, args, kwargs):
        stream = kwargs.get("stream")
        pos = self._positions[method]
        if stream is None and len(args) > pos:
            stream = args[pos]
        d = self.__dict__
        if self._capturing(stream):
            if self._eager is None:
                raise RuntimeError(
                    f"dsv41: nccl eager twin REFUSED: {method} on group {self._name} was captured into a "
                    f"CUDA graph, but {MIXING_ENV}=0 is only safe for communicators with an "
                    f"eager twin (tp). Set {ENV}=0 or add a twin for this group."
                )
            d["_n_graph"] += 1
            return self._graph
        d["_n_eager"] += 1
        if self._eager is None:
            return self._graph
        if not self._reported and self._n_graph:
            d["_reported"] = True
            self._log(
                f"dsv41: nccl eager twin routing on {self._name}: {self._n_graph} captured "
                f"calls on the graph comm, eager calls on the twin ({self._n_eager} so far)",
            )
        return self._eager

    def __getattr__(self, name):
        if name in REFUSED or name in OPTIONAL_REFUSED:
            raise RuntimeError(f"dsv41: nccl eager twin REFUSED: {name} is not routed by {ENV}")
        return getattr(self._graph, name)

    def __setattr__(self, name, value):
        raise AttributeError(f"GraphEagerRouter is read-only ({name})")


def _routed(method: str):
    def call(self, *args, **kwargs):
        return getattr(self._pick(method, args, kwargs), method)(*args, **kwargs)

    call.__name__ = method
    return call


def _fan_out(method: str):
    def call(self, *args, **kwargs):
        out = getattr(self._graph, method)(*args, **kwargs)
        if self._eager is not None:
            getattr(self._eager, method)(*args, **kwargs)
        return out

    call.__name__ = method
    return call


def _passed(method: str):
    def call(self, *args, **kwargs):
        return getattr(self._graph, method)(*args, **kwargs)

    call.__name__ = method
    return call


for _m in ROUTED:
    setattr(GraphEagerRouter, _m, _routed(_m))
for _m in FAN_OUT:
    setattr(GraphEagerRouter, _m, _fan_out(_m))
for _m in PASS:
    setattr(GraphEagerRouter, _m, _passed(_m))
del _m


def stream_is_capturing(stream=None) -> bool:
    """Whether the stream PyNccl will launch on (explicit, else vLLM's current) is capturing."""
    import torch
    from vllm.utils.torch_utils import current_stream

    s = current_stream() if stream is None else stream
    with torch.cuda.stream(s):
        return bool(torch.cuda.is_current_stream_capturing())


def _graph_max_ctas(env=None) -> int:
    env = os.environ if env is None else env
    raw = (env.get(ENV_GRAPH_CTAS, "0") or "0").strip()
    return max(0, int(raw))


_COMMON_NCCL_CONFIG_FIELDS = [
    ("size", ctypes.c_size_t),
    ("magic", ctypes.c_uint),
    ("version", ctypes.c_uint),
    ("blocking", ctypes.c_int),
    ("cgaClusterSize", ctypes.c_int),
    ("minCTAs", ctypes.c_int),
    ("maxCTAs", ctypes.c_int),
    ("netName", ctypes.c_char_p),
    ("splitShare", ctypes.c_int),
    ("trafficClass", ctypes.c_int),
    ("commName", ctypes.c_char_p),
    ("collnetEnable", ctypes.c_int),
    ("CTAPolicy", ctypes.c_int),
    ("shrinkShare", ctypes.c_int),
    ("nvlsCTAs", ctypes.c_int),
    ("nChannelsPerNetPeer", ctypes.c_int),
    ("nvlinkCentricSched", ctypes.c_int),
    ("graphUsageMode", ctypes.c_int),
    ("numRmaCtx", ctypes.c_int),
    ("maxP2pPeers", ctypes.c_int),
    ("graphStreamOrdering", ctypes.c_int),
]


class _NcclConfig23007(ctypes.Structure):
    """Exact ncclConfig_v23000 struct layout for NCCL 2.30.7."""

    _fields_ = _COMMON_NCCL_CONFIG_FIELDS


class _NcclConfig23100(ctypes.Structure):
    """Exact ncclConfig_v23100 struct layout for NCCL 2.31.2."""

    _fields_ = _COMMON_NCCL_CONFIG_FIELDS + [
        ("launchOrderImplicit", ctypes.c_int),
        ("numRmaSig", ctypes.c_int),
        ("rmaEagerInit", ctypes.c_int),
        ("hostCftMode", ctypes.c_int),
    ]


def _nccl_config_spec(ver: str) -> tuple[type[ctypes.Structure], int]:
    if ver == "2.30.7":
        return _NcclConfig23007, 23007
    if ver == "2.31.2":
        return _NcclConfig23100, 23102
    raise RuntimeError(f"Unsupported NCCL config layout for version {ver}")


def _reinit_comm_ctas(comm, cpu_group, max_ctas: int, ver: str) -> None:
    """Re-initialize graph communicator with minCTAs=maxCTAs=max_ctas via ncclCommInitRankConfig."""
    import torch
    import torch.distributed as dist
    from vllm.distributed.device_communicators.pynccl_wrapper import (
        ncclComm_t,
        ncclResult_t,
        ncclUniqueId,
    )

    cfg_cls, cfg_ver = _nccl_config_spec(ver)
    fn = comm.nccl.lib.ncclCommInitRankConfig
    fn.restype = ncclResult_t
    fn.argtypes = [
        ctypes.POINTER(ncclComm_t),
        ctypes.c_int,
        ncclUniqueId,
        ctypes.c_int,
        ctypes.POINTER(cfg_cls),
    ]
    uid = comm.nccl.ncclGetUniqueId() if comm.rank == 0 else ncclUniqueId()
    uid_t = torch.tensor(list(uid.internal), dtype=torch.uint8)
    dist.broadcast(uid_t, src=0, group=cpu_group)
    for i, b in enumerate(uid_t.tolist()):
        uid.internal[i] = b
    cfg = cfg_cls()
    cfg.size = ctypes.sizeof(cfg_cls)
    cfg.magic = 0xCAFEBEEF
    cfg.version = cfg_ver
    int_min = -2147483648
    for fname, _ in cfg_cls._fields_[3:]:
        setattr(cfg, fname, None if fname in ("netName", "commName") else int_min)
    cfg.minCTAs = max_ctas
    cfg.maxCTAs = max_ctas
    cfg.graphUsageMode = 0
    new_comm = ncclComm_t()
    rc = fn(ctypes.byref(new_comm), comm.world_size, uid, comm.rank, ctypes.byref(cfg))
    if rc != 0:
        raise RuntimeError(f"ncclCommInitRankConfig(maxCTAs={max_ctas}) failed rc={rc}")
    old_comm = comm.comm
    comm.comm = new_comm
    comm.nccl.ncclCommDestroy(old_comm)


def wrap_init(orig_init, pynccl_cls, capturing, log=print):
    """CudaCommunicator.__init__ that installs the router after the stock init."""
    sig = inspect.signature(orig_init)
    positions = stream_positions(pynccl_cls)

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        comm = getattr(self, "pynccl_comm", None)
        if isinstance(comm, GraphEagerRouter):
            return
        name = getattr(self, "unique_name", "") or "?"
        if comm is None or getattr(comm, "disabled", True):
            world = int(getattr(self, "world_size", 1) or 1)
            if world > 1:
                raise RuntimeError(
                    f"dsv41: nccl eager twin REFUSED: group {name} has {world} ranks but no working PyNccl "
                    f"communicator, so {MIXING_ENV}=0 would reach torch.distributed without a twin. "
                    f"Set {ENV}=0."
                )
            return
        try:
            ver = comm.nccl.ncclGetVersion()
            check_nccl_version(ver)
        except Exception as exc:
            raise RuntimeError(f"dsv41: nccl eager twin REFUSED: group {name}: {exc}. Set {ENV}=0.") from exc
        if group_kind(name) != "tp":
            self.pynccl_comm = GraphEagerRouter(comm, None, capturing, name, positions, log)
            log(f"dsv41: nccl eager twin guard on {name}: eager-only, a captured call raises")
            return
        tcp = sig.bind(self, *args, **kwargs).arguments.get("tcp_store_group")
        grp = self.cpu_group if tcp is None else tcp
        twin = pynccl_cls(group=grp, device=self.device)
        if getattr(twin, "disabled", True):
            raise RuntimeError(f"dsv41: nccl eager twin DISARMED: eager twin for {name} came up disabled")
        ctas = _graph_max_ctas()
        ctas_note = ""
        if ctas > 0:
            _reinit_comm_ctas(comm, grp, ctas, ver)
            ctas_note = f", graph maxCTAs={ctas}"
        self.pynccl_comm = GraphEagerRouter(comm, twin, capturing, name, positions, log)
        log(
            f"dsv41: nccl eager twin engaged on {name}: captured collectives -> stock comm{ctas_note}, "
            f"eager -> twin; {MIXING_ENV}={os.environ.get(MIXING_ENV)} (nccl={ver})"
        )

    __init__._dsv41_eager_twin = True
    __init__.__wrapped__ = orig_init
    return __init__


def install(env=None, log=print, version=None) -> str:
    """'off' | 'armed' | 'disarmed'. Sets NCCL_GRAPH_MIXING_SUPPORT=0 only when armed."""
    env = os.environ if env is None else env

    def say(msg):
        log(msg, flush=True) if log is print else log(msg)

    if not lever_on(env):
        if env.get(MIXING_ENV) == "0":
            env[MIXING_ENV] = "1"
            say(f"dsv41: nccl eager twin REFUSED: {MIXING_ENV}=0 without {ENV}=1 is unsafe here; reset to 1")
        return "off"
    try:
        check_nccl_version((nccl_version if version is None else version)())
        from vllm.distributed.device_communicators import cuda_communicator as cc
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        init = cc.CudaCommunicator.__init__
        if not getattr(init, "_dsv41_eager_twin", False):
            check_anchors(cc.CudaCommunicator, PyNcclCommunicator)
            cc.CudaCommunicator.__init__ = wrap_init(init, PyNcclCommunicator, stream_is_capturing, say)
    except Exception as exc:
        if env.get(MIXING_ENV) == "0":
            env[MIXING_ENV] = "1"
        say(f"dsv41: nccl eager twin DISARMED: {exc!r}; NCCL graph mixing stays on")
        return "disarmed"
    env[MIXING_ENV] = "0"
    return "armed"

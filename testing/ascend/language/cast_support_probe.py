"""Support probe for the ``T.cast`` dtype matrix on the Ascend backend.

This is a *diagnostic* driver, not a pytest gate: it enumerates the dtype
pairs that are currently reported as unsupported, compiles and runs each one
on both Ascend cast paths, and prints one row per (target, src, dst) so the
failure mode (compile error / crash / precision diff / ok) is visible.

The two paths exercised by ``T.cast`` are:

* ``target="pto"``    -> Verify/Vectorize -> ``PlanValueCast`` -> VMI vcvt
* ``target="ascend"`` -> ``AscendSimdVFLowerParallel`` -> simd_inst::vcvt

Both are reached through the same kernel shape (``T.cast`` inside a
``T.Parallel`` body of a ``T.SimdVF`` region), so a single kernel is used for
both targets.

Run on an NPU host from the repository root::

    python testing/ascend/language/cast_support_probe.py

Each case runs in its own subprocess, because a backend failure can crash the
interpreter (bisheng segfault, division by zero in register-width math).  A
case that produces no result line is reported as ``no-result`` (i.e. crashed).

Pass ``--only-target pto`` / ``--only-target ascend`` to restrict the run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# dtype tables
# ---------------------------------------------------------------------------
E4 = "float8_e4m3fn"
E5 = "float8_e5m2"

DTYPE_BITS = {
    "bool": 8,  # a bool element occupies one byte in UB storage
    "int8": 8,
    "uint8": 8,
    E4: 8,
    E5: 8,
    "int16": 16,
    "uint16": 16,
    "float16": 16,
    "bfloat16": 16,
    "int32": 32,
    "uint32": 32,
    "float32": 32,
    "int64": 64,
    "uint64": 64,
}

# The pairs from the task description.
MISSING_PAIRS = [
    # integers -> bf16 / e4 / e5 / bool
    ("uint8", "bfloat16"), ("uint8", E4), ("uint8", E5), ("uint8", "bool"),
    ("int8", "bfloat16"), ("int8", E4), ("int8", E5), ("int8", "bool"),
    ("uint16", "bfloat16"), ("uint16", E4), ("uint16", E5), ("uint16", "bool"),
    ("int16", "bfloat16"), ("int16", E4), ("int16", E5), ("int16", "bool"),
    ("uint32", "bfloat16"), ("uint32", E4), ("uint32", E5), ("uint32", "bool"),
    ("int32", "bfloat16"), ("int32", E4), ("int32", E5), ("int32", "bool"),
    ("uint64", "bfloat16"), ("uint64", E4), ("uint64", E5), ("uint64", "bool"),
    ("int64", "bfloat16"), ("int64", E4), ("int64", E5), ("int64", "bool"),
    # f16 ->
    ("float16", "uint32"), ("float16", "uint64"), ("float16", "bfloat16"),
    ("float16", E4), ("float16", E5), ("float16", "bool"),
    # f32 ->
    ("float32", "bfloat16"), ("float32", E4), ("float32", E5), ("float32", "bool"),
    # bf16 ->
    ("bfloat16", "uint8"), ("bfloat16", "int8"), ("bfloat16", "uint16"),
    ("bfloat16", "int16"), ("bfloat16", "uint32"), ("bfloat16", "int32"),
    ("bfloat16", "uint64"), ("bfloat16", "int64"), ("bfloat16", "float16"),
    ("bfloat16", "float32"), ("bfloat16", E4), ("bfloat16", E5), ("bfloat16", "bool"),
    # e4 ->
    (E4, "uint8"), (E4, "int8"), (E4, "uint16"), (E4, "int16"),
    (E4, "uint32"), (E4, "int32"), (E4, "uint64"), (E4, "int64"),
    (E4, "float16"), (E4, "float32"), (E4, "bfloat16"), (E4, E5), (E4, "bool"),
    # e5 ->
    (E5, "uint8"), (E5, "int8"), (E5, "uint16"), (E5, "int16"),
    (E5, "uint32"), (E5, "int32"), (E5, "uint64"), (E5, "int64"),
    (E5, "float16"), (E5, "float32"), (E5, "bfloat16"), (E5, E4), (E5, "bool"),
    # bool ->
    ("bool", "bfloat16"), ("bool", E4), ("bool", E5),
]

PROBE_EXTENT = 256  # divisible by every VReg width (8/16/32/64-bit elements)
PTO_LANES = 128


# ---------------------------------------------------------------------------
# shared helpers (used by the worker subprocess)
# ---------------------------------------------------------------------------
def _bits(dtype: str) -> int:
    return DTYPE_BITS[dtype]


def _physical_lanes(dtype: str) -> int:
    """Physical VMI vector width in elements (256-byte vectors)."""
    return 256 * 8 // _bits(dtype)


def _storage_len(dtype: str, lanes: int, extent: int) -> int:
    """Readable storage for the real continuous-vload footprint (PTO path)."""
    padded = ((extent + lanes - 1) // lanes) * lanes
    return max(padded, padded - lanes + _physical_lanes(dtype))


def build_cast_kernel(T, src: str, dst: str, lanes: int, extent: int):
    storage = _storage_len(src, lanes, extent)

    @T.prim_func
    def main(A: T.Buffer((storage,), src), C: T.Buffer((storage,), dst)):
        with T.Kernel(1):
            a = T.alloc_shared((storage,), src)
            c = T.alloc_shared((storage,), dst)
            T.copy(A, a)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(extent):
                    c[i] = T.cast(a[i], dst)
            T.copy(c, C)

    return main


def make_input(torch, src: str, n: int):
    """Representative source values covering sign / boundary / fractional cases."""
    if src == "bool":
        x = (torch.arange(n) % 3 == 0)
        return x
    if src in ("float16", "bfloat16", "float32", E4, E5):
        # integers and half-integers: exactly representable, but still exercise
        # rounding for the small-mantissa destinations.
        base = (torch.arange(n, dtype=torch.float64) - n // 2) * 0.5
        return base.to(_torch_dtype(torch, src))
    if src.startswith("uint"):
        x = torch.arange(n, dtype=torch.int64) * 7
        return _from_int64(torch, x, src)
    x = torch.arange(n, dtype=torch.int64) - n // 2
    return _from_int64(torch, x, src)


def _torch_dtype(torch, name: str) -> "object":
    if name == E4:
        return torch.float8_e4m3fn
    if name == E5:
        return torch.float8_e5m2
    return getattr(torch, name)


def _from_int64(torch, x_int64, name: str):
    return x_int64.to(_torch_dtype(torch, name))


_INT_DESTS = ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64")


def reference_convert(torch, x_cpu, src: str, dst: str):
    """Best-effort reference via torch; returns None when torch cannot express it.

    The float->int direction uses round-half-to-even, matching the ``ROUND_R``
    default of the vector convert instructions, rather than torch's native
    truncation toward zero.
    """
    if dst == "bool":
        return (x_cpu != 0)
    float_src = src in ("float16", "bfloat16", "float32", E4, E5)
    base = x_cpu.to(torch.float64) if float_src else x_cpu.to(torch.int64)
    try:
        if dst in _INT_DESTS:
            return base.round() if float_src else base
        return base.to(_torch_dtype(torch, dst))
    except Exception:
        return None


def _comparable(torch, tensor):
    if tensor.dtype == torch.bool:
        return tensor.to(torch.uint8)
    if tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return tensor.view(torch.uint8)
    if tensor.dtype in (torch.uint16, torch.uint32, torch.uint64):
        return tensor.to(torch.int64).to(torch.float64)
    return tensor.to(torch.float64)


def _first(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return text[0] if text else repr(exc)


# ---------------------------------------------------------------------------
# worker: build + compile + run one case
# ---------------------------------------------------------------------------
def _worker(src: str, dst: str, target: str) -> int:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    os.environ.setdefault("TILELANG_DISABLE_DATA_RACE_CHECK", "1")

    result: dict = {"src": src, "dst": dst, "target": target}

    def emit(stage: str, ok: bool, info: str = "") -> int:
        result["stage"] = stage
        result["ok"] = ok
        result["info"] = info
        print("RESULT " + json.dumps(result), flush=True)
        return 0 if ok else 1

    try:
        import torch
        import torch_npu  # noqa: F401  (must precede tilelang)
        import tilelang
        import tilelang.ascend.language as T
    except Exception as exc:  # pragma: no cover - environment problem
        return emit("import", False, f"{type(exc).__name__}: {exc}")

    n = PROBE_EXTENT
    try:
        func = build_cast_kernel(T, src, dst, PTO_LANES, n)
    except Exception as exc:
        return emit("build", False, f"{type(exc).__name__}: {_first(exc)}")

    try:
        kernel = tilelang.compile(func, target=target, out_idx=-1)
    except Exception as exc:
        return emit("compile", False, f"{type(exc).__name__}: {_first(exc)}")

    try:
        x_cpu = make_input(torch, src, n)
        out = kernel(x_cpu.to("npu"))
        torch.npu.synchronize()
        got = out.cpu().reshape(-1)[:n]
    except Exception as exc:
        return emit("run", False, f"{type(exc).__name__}: {_first(exc)}")

    try:
        ref = reference_convert(torch, x_cpu, src, dst)
    except Exception as exc:
        result["ref_error"] = f"{type(exc).__name__}: {exc}"
        ref = None

    if ref is None:
        result["sample"] = got[:8].tolist()
        return emit("ran", True, "ran (no reference comparison)")

    got_cmp = _comparable(torch, got)
    ref_cmp = _comparable(torch, ref)
    if got_cmp.shape != ref_cmp.shape:
        return emit("compare", False, f"shape {tuple(got_cmp.shape)} vs {tuple(ref_cmp.shape)}")

    diff = int((got_cmp != ref_cmp).sum().item())
    result["diff"] = diff
    result["total"] = int(got_cmp.numel())
    if diff:
        idx = (got_cmp != ref_cmp).nonzero().flatten()[:6].tolist()
        result["mismatch"] = [[int(i), float(got_cmp[i]), float(ref_cmp[i])] for i in idx]
    return emit("ran", diff == 0, f"ran, diff {diff}/{result['total']}")


# ---------------------------------------------------------------------------
# lane-layout probe
# ---------------------------------------------------------------------------
# ``AscendSimdVFLowerParallel`` must lower a generic ``T.cast`` into the same
# packed pipeline the hand-written SIMD tests use:
#
#     vld(dist=D_LOAD) -> vcvt(part=P) [-> vcvt(part=P)] -> vsts(dist=D_STORE)
#
# D_LOAD / P / D_STORE are fixed by the element-width ratio of the conversion.
# CANN documents only the single-step cases (1:2, 2:1, 1:4, 4:1); the multi-step
# chains (u8 -> f16 -> f32, bf16 -> f32 -> fp8, ...) are undocumented, and
# getting them wrong silently produces permuted data instead of a compile
# error.  This probe *measures* them: every candidate pipeline is built and run
# against the torch reference of the same conversion, and the first mismatching
# indices are dumped so the real lane permutation is visible.
#
# Equal-width reinterpretation is free at the C++ level, so the unsigned
# sources reuse the signed chains: u16 -> i16, u32 -> i32 -> i64 -> f32,
# u64 -> i64 -> f32.  ``bool`` has no vector register type (``_ELEM_BITS`` has
# no ``bool`` entry) and is unreachable through ``vcvt``, so it is out of scope.
LAYOUT_NITER = 2


def _lanes(dtype: str) -> int:
    """Element count of a 256-byte vector register of ``dtype``."""
    return 2048 // DTYPE_BITS[dtype]


def _load_chunk(dtype: str, dist: str) -> int:
    """Source elements consumed by one ``vld(dist)`` over a ``dtype`` buffer."""
    lanes = _lanes(dtype)
    if dist == "UNPK4_B8":
        return lanes // 4
    if dist.startswith("UNPK_"):
        return lanes // 2
    return lanes


def _case(src, dst, chain, loads, parts, stores):
    return {"src": src, "dst": dst, "chain": chain, "loads": loads, "parts": parts, "stores": stores}


LAYOUT_CASES = [
    # --- same element width -------------------------------------------------
    _case("float32", "int32", ["int32"], ("NORM",), (0,), ("NORM_B32",)),
    _case("int32", "float32", ["float32"], ("NORM",), (0,), ("NORM_B32",)),
    _case("float16", "bfloat16", ["bfloat16"], ("NORM",), (0,), ("NORM_B32",)),
    # --- 2:1 narrowing (wide -> narrow) -------------------------------------
    _case("float32", "float16", ["float16"], ("NORM",), (0, 1), ("PK_B32",)),
    _case("float32", "bfloat16", ["bfloat16"], ("NORM",), (0, 1), ("PK_B32",)),
    _case("int32", "int16", ["int16"], ("NORM",), (0, 1), ("PK_B32",)),
    _case("int32", "float16", ["float16"], ("NORM",), (0, 1), ("PK_B32",)),
    _case("uint32", "uint16", ["uint16"], ("NORM",), (0, 1), ("PK_B32",)),
    _case("float32", "int64", ["int64"], ("NORM",), (0, 1), ("NORM_B32",)),
    _case("int64", "float32", ["float32"], ("NORM",), (0, 1), ("NORM_B32",)),
    # --- 2:1 widening (narrow -> wide) --------------------------------------
    _case("float16", "float32", ["float32"], ("NORM", "UNPK_B16"), (0, 1), ("NORM_B32",)),
    _case("bfloat16", "float32", ["float32"], ("NORM", "UNPK_B16"), (0, 1), ("NORM_B32",)),
    _case("int16", "float32", ["float32"], ("NORM", "UNPK_B16"), (0, 1), ("NORM_B32",)),
    _case("int16", "int32", ["int32"], ("NORM", "UNPK_B16"), (0, 1), ("NORM_B32",)),
    _case("int32", "int64", ["int64"], ("NORM",), (0, 1), ("NORM_B32",)),
    _case("uint16", "uint32", ["uint32"], ("NORM", "UNPK_B16"), (0, 1), ("NORM_B32",)),
    # --- 4:1 narrowing ------------------------------------------------------
    _case("float32", E4, [E4], ("NORM",), (0, 1, 2, 3), ("PK4_B32",)),
    _case("int16", "uint8", ["uint8"], ("NORM", "UNPK_B16"), (0, 1), ("PK4_B32",)),
    # --- 4:1 widening -------------------------------------------------------
    _case(E4, "float32", ["float32"], ("NORM", "UNPK_B8", "UNPK4_B8"), (0, 1, 2, 3), ("NORM_B32",)),
    _case("int8", "int32", ["int32"], ("NORM", "UNPK_B8", "UNPK4_B8"), (0, 1, 2, 3), ("NORM_B32",)),
    _case("uint8", "uint32", ["uint32"], ("NORM", "UNPK_B8", "UNPK4_B8"), (0, 1, 2, 3), ("NORM_B32",)),
    _case("int8", "int16", ["int16"], ("UNPK_B8", "UNPK4_B8"), (0, 1), ("PK_B32",)),
    _case("uint8", "float16", ["float16"], ("NORM", "UNPK_B8", "UNPK4_B8"), (0, 1), ("PK_B32",)),
    # --- multi-step chains --------------------------------------------------
    _case("uint8", "float32", ["float16", "float32"], ("NORM", "UNPK4_B8"), (0, 1), ("NORM_B32",)),
    _case("uint8", "uint16", ["uint16"], ("NORM", "UNPK4_B8"), (0, 1), ("PK_B32",)),
    _case("bfloat16", E4, ["float32", E4], ("NORM", "UNPK_B16"), (0, 1), ("PK4_B32",)),
    _case(E4, "float16", ["float32", "float16"], ("NORM", "UNPK4_B8"), (0, 1), ("PK_B32",)),
    _case("int32", "float32", ["int64", "float32"], ("NORM",), (0, 1), ("NORM_B32",)),
    _case("float32", "uint16", ["int32", "uint16"], ("NORM",), (0, 1), ("PK_B32",)),
    _case("float32", "uint32", ["int64", "uint32"], ("NORM",), (0, 1), ("PK_B32",)),
    _case("float32", "uint64", ["int64", "uint64"], ("NORM",), (0, 1), ("NORM_B32",)),
]


def _layout_candidates(case: dict) -> list:
    candidates = []
    for load in case["loads"]:
        chunk = _load_chunk(case["src"], load)
        for part in case["parts"]:
            for store in case["stores"]:
                candidates.append({"load": load, "part": part, "store": store, "chunk": chunk})
    return candidates


def make_layout_input(torch, src: str, n: int):
    """Non-negative half-integer ramp: exactly representable, never overflows.

    The layout probe is about *where* a value lands, not about rounding, so the
    source values are chosen to survive every destination type untouched.
    """
    if src == "bool":
        return torch.arange(n) % 3 == 0
    if src in ("float16", "bfloat16", "float32", E4, E5):
        return (torch.arange(n, dtype=torch.float64) * 0.5).to(_torch_dtype(torch, src))
    return torch.arange(n, dtype=torch.int64).to(_torch_dtype(torch, src))


def build_layout_kernel(T, case: dict, cand: dict, niter: int):
    src, dst = case["src"], case["dst"]
    chain = case["chain"]
    load, store = cand["load"], cand["store"]
    part = int(cand["part"])
    chunk = cand["chunk"]
    a_len = niter * chunk
    c_len = a_len + _lanes(dst)

    @T.prim_func
    def main(
        A: T.Buffer((a_len,), src),
        Z: T.Buffer((c_len,), dst),
        C: T.Buffer((c_len,), dst),
    ):
        with T.Kernel(1):
            a = T.alloc_shared((a_len,), src)
            c = T.alloc_shared((c_len,), dst)
            T.copy(A, a)
            T.copy(Z, c)
            with T.SimdVF():
                if len(chain) == 1:
                    for i in range(niter):
                        v0 = T.simd.vld(a[i * chunk], dist=load)
                        v1 = T.simd.vcvt(v0, chain[0], part=part)
                        T.simd.vsts(c[i * chunk], v1, dist=store)
                else:
                    for i in range(niter):
                        v0 = T.simd.vld(a[i * chunk], dist=load)
                        v1 = T.simd.vcvt(v0, chain[0], part=part)
                        v2 = T.simd.vcvt(v1, chain[1], part=part)
                        T.simd.vsts(c[i * chunk], v2, dist=store)
            T.copy(c, C)

    return main


def _layout_worker(case_idx: int, cand_idx: int, niter: int) -> int:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    os.environ.setdefault("TILELANG_DISABLE_DATA_RACE_CHECK", "1")

    case = LAYOUT_CASES[case_idx]
    cand = _layout_candidates(case)[cand_idx]
    result = {
        "case": f"{case['src']}->{case['dst']}",
        "chain": case["chain"],
        "load": cand["load"],
        "part": cand["part"],
        "store": cand["store"],
        "chunk": cand["chunk"],
    }

    def emit(stage: str, ok: bool, info: str = "") -> int:
        result["stage"] = stage
        result["ok"] = ok
        result["info"] = info
        print("RESULT " + json.dumps(result), flush=True)
        return 0 if ok else 1

    try:
        import torch
        import torch_npu  # noqa: F401  (must precede tilelang)
        import tilelang
        import tilelang.ascend.language as T
    except Exception as exc:  # pragma: no cover - environment problem
        return emit("import", False, f"{type(exc).__name__}: {exc}")

    try:
        func = build_layout_kernel(T, case, cand, niter)
    except Exception as exc:
        return emit("build", False, f"{type(exc).__name__}: {_first(exc)}")

    try:
        kernel = tilelang.compile(func, target="ascend", out_idx=-1)
    except Exception as exc:
        return emit("compile", False, f"{type(exc).__name__}: {_first(exc)}")

    a_len = niter * cand["chunk"]
    try:
        x_cpu = make_layout_input(torch, case["src"], a_len)
        zeros = torch.zeros(a_len + _lanes(case["dst"]), dtype=_torch_dtype(torch, case["dst"]))
        out = kernel(x_cpu.to("npu"), zeros.to("npu"))
        torch.npu.synchronize()
        got = out.cpu().reshape(-1)[:a_len]
    except Exception as exc:
        return emit("run", False, f"{type(exc).__name__}: {_first(exc)}")

    ref = reference_convert(torch, x_cpu, case["src"], case["dst"])
    if ref is None:
        result["sample"] = got[:8].tolist()
        return emit("ran", True, "ran (no reference comparison)")

    got_cmp = _comparable(torch, got)[:a_len]
    ref_cmp = _comparable(torch, ref)[:a_len]
    diff = int((got_cmp != ref_cmp).sum().item())
    result["diff"] = diff
    result["total"] = a_len
    if diff:
        idx = (got_cmp != ref_cmp).nonzero().flatten()[:8].tolist()
        result["mismatch"] = [[int(i), float(got_cmp[i]), float(ref_cmp[i])] for i in idx]
    return emit("ran", diff == 0, f"diff {diff}/{a_len}")


def _run_layout_case(case_idx: int, cand_idx: int, niter: int, timeout: float) -> dict:
    cmd = [sys.executable, os.path.abspath(__file__), "--layout-worker", str(case_idx), str(cand_idx), str(niter)]
    case = LAYOUT_CASES[case_idx]
    cand = _layout_candidates(case)[cand_idx]
    base = {"case": f"{case['src']}->{case['dst']}", "load": cand["load"], "part": cand["part"], "store": cand["store"]}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(base, stage="timeout", ok=False, info="")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    return dict(base, stage="no-result", ok=False, info=f"exit={proc.returncode} {tail[-1] if tail else ''}")


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def _layout_main(args) -> int:
    rows = []
    winners = []
    for case_idx, case in enumerate(LAYOUT_CASES):
        label = f"{case['src']}->{case['dst']}"
        if args.layout_only and args.layout_only not in label:
            continue
        candidates = _layout_candidates(case)
        case_rows = []
        for cand_idx, cand in enumerate(candidates):
            res = _run_layout_case(case_idx, cand_idx, args.layout_niter, args.timeout)
            rows.append(res)
            case_rows.append(res)
            status = "OK  " if res.get("ok") else "FAIL"
            print(
                f"[layout] {label:34} {'/'.join(case['chain']):20} "
                f"{cand['load']:9} part={cand['part']} {cand['store']:9} "
                f"chunk={cand['chunk']:3} {status} {res.get('stage',''):8} {res.get('info','')}",
                flush=True,
            )
            if res.get("mismatch"):
                print(f"         mismatch[got,ref] {res['mismatch']}", flush=True)
        ok = [r for r in case_rows if r.get("ok")]
        if len(ok) == 1:
            winners.append({"case": label, "load": ok[0]["load"], "part": ok[0]["part"], "store": ok[0]["store"]})
        elif not ok:
            winners.append({"case": label, "load": None, "part": None, "store": None,
                            "note": "no candidate matched"})
        else:
            winners.append({"case": label, "load": ok[0]["load"], "part": ok[0]["part"], "store": ok[0]["store"],
                            "note": f"{len(ok)} candidates matched"})

    print("\n==== layout winners ====")
    for win in winners:
        print(
            f"{win['case']:34} load={win['load']} part={win['part']} store={win['store']} "
            f"{win.get('note', '')}",
            flush=True,
        )
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cast_layout_probe_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"rows": rows, "winners": winners}, fh, indent=2)
    print(f"results written to {out_path}")
    return 0


def _run_case(src: str, dst: str, target: str, timeout: float) -> dict:
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", src, dst, target]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"src": src, "dst": dst, "target": target, "stage": "timeout", "ok": False, "info": ""}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    return {
        "src": src,
        "dst": dst,
        "target": target,
        "stage": "no-result",
        "ok": False,
        "info": f"exit={proc.returncode} {tail[-1] if tail else ''}",
    }


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=3, metavar=("SRC", "DST", "TARGET"))
    parser.add_argument("--layout", action="store_true", help="run the lane-layout probe instead")
    parser.add_argument("--layout-worker", nargs=3, metavar=("CASE", "CAND", "NITER"))
    parser.add_argument("--layout-only", help="substring filter on the layout case 'src->dst'")
    parser.add_argument("--layout-niter", type=int, default=LAYOUT_NITER)
    parser.add_argument("--only-target", choices=("pto", "ascend"))
    parser.add_argument("--only", help="substring filter on 'src->dst'")
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()

    if args.worker:
        return _worker(*args.worker)

    if args.layout_worker:
        case_idx, cand_idx, niter = args.layout_worker
        return _layout_worker(int(case_idx), int(cand_idx), int(niter))

    if args.layout:
        return _layout_main(args)

    targets = (args.only_target,) if args.only_target else ("pto", "ascend")
    rows = []
    for target in targets:
        for src, dst in MISSING_PAIRS:
            label = f"{src}->{dst}"
            if args.only and args.only not in label:
                continue
            res = _run_case(src, dst, target, args.timeout)
            rows.append(res)
            status = "OK  " if res.get("ok") else "FAIL"
            print(
                f"[{target:6}] {label:38} {status} {res.get('stage',''):8} {res.get('info','')}",
                flush=True,
            )

    print("\n==== summary ====")
    for target in targets:
        subset = [r for r in rows if r["target"] == target]
        ok = sum(1 for r in subset if r.get("ok"))
        print(f"{target}: {ok}/{len(subset)} ok")
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cast_support_probe_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print(f"results written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

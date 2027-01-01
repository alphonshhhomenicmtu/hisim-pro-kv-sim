"""Optional C++20 native radix-hash & ABA-safe eviction-heap accelerator with bit-exact Python fallback."""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Sequence

from src.hisim_pro.memory import chain_block_hash, hash_token_block, splitmix64

_NATIVE_DIR = Path(__file__).resolve().parent / "native"
_NATIVE_SRC = _NATIVE_DIR / "radix_heap.cpp"
_NATIVE_SAN_TEST = _NATIVE_DIR / "radix_heap_san_test.cpp"
_LIB_CACHE: ctypes.CDLL | None = None
_BUILD_ATTEMPTED = False


def _find_cpp_compiler() -> str | None:
    return shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")


def load_native_kernel(*, force_rebuild: bool = False) -> ctypes.CDLL | None:
    """Compile (into content-addressed temp cache) and load the C++20 radix/heap kernel."""
    global _LIB_CACHE, _BUILD_ATTEMPTED
    if _LIB_CACHE is not None and not force_rebuild:
        return _LIB_CACHE
    if _BUILD_ATTEMPTED and not force_rebuild:
        return None
    _BUILD_ATTEMPTED = True

    if not _NATIVE_SRC.is_file():
        return None
    compiler = _find_cpp_compiler()
    if compiler is None:
        return None

    arch_tag = f"{sys.platform}-{platform.machine()}-{Path(compiler).name}".encode("utf-8")
    src_hash = hashlib.sha256(_NATIVE_SRC.read_bytes() + arch_tag).hexdigest()[:12]
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    out_dir = Path(tempfile.gettempdir()) / "hisim_pro_native_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_lib = out_dir / f"libhisim_radix_heap_{src_hash}{ext}"

    if force_rebuild or not out_lib.is_file():
        tmp_lib = out_dir / f".tmp_{src_hash}_{id(out_lib)}{ext}"
        cmd = [
            compiler,
            "-std=c++20",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wconversion",
            "-Wshadow",
            "-fPIC",
            "-shared",
            str(_NATIVE_SRC),
            "-o",
            str(tmp_lib),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            tmp_lib.unlink(missing_ok=True)
            return None
        tmp_lib.replace(out_lib)

    lib = ctypes.CDLL(str(out_lib))
    lib.hisim_splitmix64.argtypes = [ctypes.c_uint64]
    lib.hisim_splitmix64.restype = ctypes.c_uint64
    lib.hisim_chain_block_hash.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.hisim_chain_block_hash.restype = ctypes.c_uint64
    lib.hisim_chain_hash_sequence.argtypes = [
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.hisim_chain_hash_sequence.restype = None
    lib.hisim_hash_token_blocks.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.hisim_hash_token_blocks.restype = None
    lib.hisim_heap_create.argtypes = []
    lib.hisim_heap_create.restype = ctypes.c_void_p
    lib.hisim_heap_destroy.argtypes = [ctypes.c_void_p]
    lib.hisim_heap_destroy.restype = None
    lib.hisim_heap_upsert.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int64]
    lib.hisim_heap_upsert.restype = None
    lib.hisim_heap_remove.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.hisim_heap_remove.restype = None
    lib.hisim_heap_peek_min.argtypes = [ctypes.c_void_p]
    lib.hisim_heap_peek_min.restype = ctypes.c_int64
    lib.hisim_heap_pop_min.argtypes = [ctypes.c_void_p]
    lib.hisim_heap_pop_min.restype = ctypes.c_int64
    lib.hisim_heap_size.argtypes = [ctypes.c_void_p]
    lib.hisim_heap_size.restype = ctypes.c_size_t
    lib.hisim_heap_raw_size.argtypes = [ctypes.c_void_p]
    lib.hisim_heap_raw_size.restype = ctypes.c_size_t
    lib.hisim_heap_clear.argtypes = [ctypes.c_void_p]
    lib.hisim_heap_clear.restype = None

    _LIB_CACHE = lib
    return lib


def chain_hash_sequence_fast(root_hash: int, block_keys: Sequence[int]) -> list[int]:
    """Batch-hash a sequence of block keys via C++20 when available, else bit-exact Python."""
    n = len(block_keys)
    if n == 0:
        return []
    lib = load_native_kernel()
    if lib is not None:
        arr_t = ctypes.c_uint64 * n
        in_buf = arr_t(*block_keys)
        out_buf = arr_t()
        lib.hisim_chain_hash_sequence(root_hash, in_buf, n, out_buf)
        return list(out_buf)
    out: list[int] = []
    cur = root_hash
    for bk in block_keys:
        cur = chain_block_hash(cur, bk)
        out.append(cur)
    return out


def hash_token_blocks_fast(token_ids: Sequence[int], page_size: int) -> tuple[int, ...]:
    """Batch-hash full page_size token blocks via C++20 when available, else bit-exact Python."""
    if page_size <= 0:
        raise ValueError("page_size must be > 0")
    n_blocks = len(token_ids) // page_size
    if n_blocks == 0:
        return ()
    lib = load_native_kernel()
    if lib is not None:
        total = n_blocks * page_size
        in_t = ctypes.c_int64 * total
        out_t = ctypes.c_uint64 * n_blocks
        in_buf = in_t(*token_ids[:total])
        out_buf = out_t()
        lib.hisim_hash_token_blocks(in_buf, n_blocks, page_size, out_buf)
        return tuple(out_buf)
    return tuple(hash_token_block(token_ids[i * page_size : (i + 1) * page_size]) for i in range(n_blocks))


class NativeEvictionHeap:
    """Thin Python wrapper around the C++20 O(log N) ABA-safe lazy min-heap with automatic cleanup."""

    def __init__(self) -> None:
        lib = load_native_kernel()
        if lib is None:
            raise RuntimeError("C++20 native kernel unavailable")
        self._lib = lib
        self._handle = lib.hisim_heap_create()
        if not self._handle:
            raise MemoryError("Failed to allocate NativeLeafHeap")

    def _ensure_open(self) -> ctypes.c_void_p:
        if not self._handle:
            raise RuntimeError("NativeEvictionHeap is closed")
        return self._handle

    def upsert(self, node_id: int, primary: float, secondary: float, seq: int) -> None:
        self._lib.hisim_heap_upsert(self._ensure_open(), node_id, primary, secondary, seq)

    def remove(self, node_id: int) -> None:
        self._lib.hisim_heap_remove(self._ensure_open(), node_id)

    def peek_min(self) -> int:
        return int(self._lib.hisim_heap_peek_min(self._ensure_open()))

    def pop_min(self) -> int:
        return int(self._lib.hisim_heap_pop_min(self._ensure_open()))

    def raw_size(self) -> int:
        return int(self._lib.hisim_heap_raw_size(self._ensure_open()))

    def clear(self) -> None:
        self._lib.hisim_heap_clear(self._ensure_open())

    def __len__(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.hisim_heap_size(self._handle))

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.hisim_heap_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def verify_native_parity() -> bool:
    """Verify bit-exact parity between C++20 native kernel and pure Python reference."""
    lib = load_native_kernel()
    if lib is None:
        return False
    for x in (0, 1, 42, 2027, 0x123456789ABCDEF0, 0xFFFFFFFFFFFFFFFF):
        if int(lib.hisim_splitmix64(x)) != splitmix64(x):
            return False
    keys = [splitmix64(i * 17 + 3) for i in range(64)]
    root = 0x123456789ABCDEF0
    native_seq = chain_hash_sequence_fast(root, keys)
    py_seq = []
    cur = root
    for bk in keys:
        cur = chain_block_hash(cur, bk)
        py_seq.append(cur)
    if native_seq != py_seq:
        return False

    # Verify batch token-block hashing bit-for-bit (including edge values: 0, negative, large)
    tokens = [0, 1, -1, 42, 128000, 999999, 7, 13] * 8
    native_blocks = hash_token_blocks_fast(tokens, 16)
    py_blocks = tuple(hash_token_block(tokens[i * 16 : (i + 1) * 16]) for i in range(len(tokens) // 16))
    if native_blocks != py_blocks:
        return False

    # Verify ABA remove + re-upsert safety (critical v0.3.0 regression guard)
    heap = NativeEvictionHeap()
    try:
        heap.upsert(5, 1.0, 0.0, 1)
        heap.remove(5)
        heap.upsert(5, 100.0, 0.0, 2)
        heap.upsert(6, 50.0, 0.0, 3)
        if heap.peek_min() != 6 or heap.pop_min() != 6:
            return False
        if heap.pop_min() != 5 or heap.pop_min() != -1:
            return False
    finally:
        heap.close()
    return True


def run_native_sanitizer_check() -> dict[str, object]:
    """Compile and execute the C++20 kernel + stress test under ASan + UBSan + -Werror."""
    compiler = _find_cpp_compiler()
    if compiler is None:
        return {"supported": False, "passed": False, "reason": "No C++20 compiler found"}
    if not _NATIVE_SRC.is_file() or not _NATIVE_SAN_TEST.is_file():
        return {"supported": False, "passed": False, "reason": "Native C++20 source or test missing"}

    with tempfile.TemporaryDirectory(prefix="hisim_pro_san_") as tmp:
        exe = Path(tmp) / "radix_heap_san_test"
        cmd = [
            compiler,
            "-std=c++20",
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wconversion",
            "-Wshadow",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            str(_NATIVE_SRC),
            str(_NATIVE_SAN_TEST),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if comp.returncode != 0:
            return {
                "supported": True,
                "passed": False,
                "stage": "compile",
                "compiler": Path(compiler).name,
                "stderr": comp.stderr.strip(),
            }
        run_res = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        return {
            "supported": True,
            "passed": run_res.returncode == 0,
            "stage": "run",
            "compiler": Path(compiler).name,
            "stdout": run_res.stdout.strip(),
            "stderr": run_res.stderr.strip(),
        }

import contextlib
import ctypes
import os
import sys


class _Stats(ctypes.Structure):
    _fields_ = [
        ("hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("cow_forks", ctypes.c_uint64),
        ("disk_spills", ctypes.c_uint64),
        ("disk_reloads", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("compression_ratio", ctypes.c_double),
        ("active_ram_bytes", ctypes.c_uint64),
        ("active_disk_bytes", ctypes.c_uint64),
    ]


def _library_name():
    if sys.platform == "win32":
        return "kvpage.dll"
    if sys.platform == "darwin":
        return "libkvpage.dylib"
    return "libkvpage.so"


def _load_library(library_path):
    if library_path is not None:
        return ctypes.CDLL(os.fspath(library_path))
    name = _library_name()
    local_path = os.path.join(os.path.dirname(__file__), name)
    if os.path.exists(local_path):
        return ctypes.CDLL(local_path)
    return ctypes.CDLL(name)


class KvEngine:
    def __init__(
        self,
        num_shards,
        blocks_per_shard,
        block_bytes,
        block_tokens,
        data_dir,
        library_path=None,
    ):
        self._lib = _load_library(library_path)
        self._configure_functions()
        self._data_dir = os.fsencode(data_dir)
        self._handle = self._lib.kvpage_engine_create(
            num_shards,
            blocks_per_shard,
            block_bytes,
            block_tokens,
            self._data_dir,
        )
        if not self._handle:
            raise RuntimeError("could not create kvpage engine")
        self._block_bytes = block_bytes

    def _configure_functions(self):
        engine_pointer = ctypes.c_void_p
        self._lib.kvpage_engine_create.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_char_p,
        ]
        self._lib.kvpage_engine_create.restype = engine_pointer
        self._lib.kvpage_engine_destroy.argtypes = [engine_pointer]
        self._lib.kvpage_engine_destroy.restype = None
        self._lib.kvpage_alloc_block.argtypes = [
            engine_pointer,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self._lib.kvpage_alloc_block.restype = ctypes.c_int32
        self._lib.kvpage_block_ptr.argtypes = [
            engine_pointer,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.kvpage_block_ptr.restype = ctypes.POINTER(ctypes.c_uint8)
        self._lib.kvpage_insert_prefix.argtypes = [
            engine_pointer,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        self._lib.kvpage_insert_prefix.restype = ctypes.c_int32
        self._lib.kvpage_match_prefix.argtypes = [
            engine_pointer,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.kvpage_match_prefix.restype = ctypes.c_int32
        self._lib.kvpage_prefetch_prefix.argtypes = [
            engine_pointer,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        self._lib.kvpage_prefetch_prefix.restype = ctypes.c_int32
        self._lib.kvpage_fork_block.argtypes = [
            engine_pointer,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self._lib.kvpage_fork_block.restype = ctypes.c_int32
        self._lib.kvpage_pin_block.argtypes = [engine_pointer, ctypes.c_uint32]
        self._lib.kvpage_pin_block.restype = ctypes.c_int32
        self._lib.kvpage_unpin_block.argtypes = [engine_pointer, ctypes.c_uint32]
        self._lib.kvpage_unpin_block.restype = ctypes.c_int32
        self._lib.kvpage_get_stats.argtypes = [
            engine_pointer,
            ctypes.POINTER(_Stats),
        ]
        self._lib.kvpage_get_stats.restype = ctypes.c_int32

    def _require_open(self):
        if not self._handle:
            raise RuntimeError("kvpage engine is closed")

    def _check_status(self, status):
        if status != 0:
            raise RuntimeError("kvpage operation failed")

    def alloc_block(self, shard_hint=0):
        self._require_open()
        block_id = ctypes.c_uint32()
        self._check_status(
            self._lib.kvpage_alloc_block(
                self._handle,
                shard_hint,
                ctypes.byref(block_id),
            )
        )
        return block_id.value

    def pin_block(self, block_id):
        self._require_open()
        self._check_status(self._lib.kvpage_pin_block(self._handle, block_id))

    def unpin_block(self, block_id):
        self._require_open()
        self._check_status(self._lib.kvpage_unpin_block(self._handle, block_id))

    def insert_prefix(self, tokens, block_ids):
        self._require_open()
        token_array = (ctypes.c_uint32 * len(tokens))(*tokens)
        block_array = (ctypes.c_uint32 * len(block_ids))(*block_ids)
        self._check_status(
            self._lib.kvpage_insert_prefix(
                self._handle,
                token_array,
                len(tokens),
                block_array,
                len(block_ids),
            )
        )

    def match_prefix(self, tokens, block_capacity):
        self._require_open()
        token_array = (ctypes.c_uint32 * len(tokens))(*tokens)
        block_array = (ctypes.c_uint32 * block_capacity)()
        block_count = ctypes.c_size_t()
        matched_tokens = ctypes.c_size_t()
        self._check_status(
            self._lib.kvpage_match_prefix(
                self._handle,
                token_array,
                len(tokens),
                block_array,
                block_capacity,
                ctypes.byref(block_count),
                ctypes.byref(matched_tokens),
            )
        )
        return matched_tokens.value, list(block_array[: block_count.value])

    def prefetch_prefix(self, tokens):
        self._require_open()
        token_array = (ctypes.c_uint32 * len(tokens))(*tokens)
        self._check_status(
            self._lib.kvpage_prefetch_prefix(
                self._handle,
                token_array,
                len(tokens),
            )
        )

    def fork_block(self, block_id):
        self._require_open()
        forked_id = ctypes.c_uint32()
        self._check_status(
            self._lib.kvpage_fork_block(
                self._handle,
                block_id,
                ctypes.byref(forked_id),
            )
        )
        return forked_id.value

    @contextlib.contextmanager
    def block_view(self, block_id):
        """yield a zero-copy view whose slab slot stays pinned for the context."""
        self.pin_block(block_id)
        try:
            length = ctypes.c_size_t()
            pointer = self._lib.kvpage_block_ptr(
                self._handle,
                block_id,
                ctypes.byref(length),
            )
            if not pointer:
                raise RuntimeError("block is not resident in pinned ram")
            array_type = ctypes.c_uint8 * length.value
            array = array_type.from_address(ctypes.addressof(pointer.contents))
            yield memoryview(array).cast("B")
        finally:
            self.unpin_block(block_id)

    def stats(self):
        self._require_open()
        values = _Stats()
        self._check_status(
            self._lib.kvpage_get_stats(self._handle, ctypes.byref(values))
        )
        return {
            "hits": values.hits,
            "misses": values.misses,
            "cow_forks": values.cow_forks,
            "disk_spills": values.disk_spills,
            "disk_reloads": values.disk_reloads,
            "prefetch_hits": values.prefetch_hits,
            "compression_ratio": values.compression_ratio,
            "active_ram_bytes": values.active_ram_bytes,
            "active_disk_bytes": values.active_disk_bytes,
        }

    def close(self):
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.kvpage_engine_destroy(handle)
            self._handle = None

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exception_type, exception, traceback):
        self.close()
        return False

    def __del__(self):
        self.close()

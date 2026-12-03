kvpage is a multi-tier, sharded paged kv-cache engine for inference serving.

rust // zero dependencies // radix prefix tree // copy-on-write // lz4 // tcp & c11 abi

## architecture

kvpage stores active pages in a 64-byte aligned ram slab. the radix prefix tree
shares complete token-block prefixes between sessions; a branch receives a
private copy only when a shared block is modified. unpinned least-recently-used
pages spill into rolling disk segments. each segment record is compressed when
useful and protected by crc32. a bounded worker handles asynchronous spill and
prefetch, while synchronous lookup restores pages when needed.

the serving path is:

```text
inference sessions
       |
       v
64-byte aligned ram slab
       |
       | lru spill / background prefetch
       v
lz4-compressed rolling disk segments with crc32
       |
       | framed tcp transfer
       v
disaggregated prefill/decode workers
       |
       +-- c11 abi
       +-- python ctypes wrapper
```

## persistent record

all integers are little-endian. each disk record is a 36-byte header followed
by its stored payload:

| offset | size | field |
| ---: | ---: | --- |
| 0 | 4 | magic: `0x4b565047` |
| 4 | 2 | flags: bit 0 marks compressed payload |
| 6 | 2 | reserved |
| 8 | 8 | block id |
| 16 | 8 | content hash |
| 24 | 4 | raw length |
| 28 | 4 | stored length |
| 32 | 4 | crc32 of header with checksum zeroed, followed by payload |

recovery validates complete records and truncates an incomplete or corrupt
trailing record. corruption before the tail is rejected rather than skipped.
raw and stored payload lengths are capped at 64 mib before allocation.

## tcp wire format

each frame has a 20-byte little-endian header:

| size | field |
| ---: | --- |
| 4 | magic: `0x4b565750` |
| 1 | version: `1` |
| 1 | opcode: `1` put, `2` get, `3` match, `4` stats, `5` ping |
| 2 | flags |
| 4 | request id |
| 4 | payload length |
| 4 | crc32 of the first 16 header bytes |

the header is followed by the declared payload and a 4-byte little-endian
crc32 of that payload. payloads are capped at 64 mib before allocation. put
payloads contain a content hash, token count, little-endian tokens, then kv
bytes. get responses contain status, kv-byte crc32, and kv bytes. match
responses contain matched-token count, block count, then block ids.

## build and test

```text
cargo test
cargo clippy --all-targets -- -d warnings
cargo fmt -- --check
cargo build --release --lib
```

## server

```text
cargo run --release --bin kvpage-server -- --bind 127.0.0.1:7420 --data-dir ./kvpage-data
```

the server accepts `shutdown` on standard input for a clean worker shutdown.
the default bind address is `127.0.0.1:7420`.

## c and python integration

include `include/kvpage.h` from c11 or c++. build the shared library with
`cargo build --release --lib`; the output is `target/release/kvpage.dll` on
windows, `target/release/libkvpage.so` on linux, and
`target/release/libkvpage.dylib` on macos. `python/kvpage.py` uses only the
python standard library and loads the matching library name. its `block_view`
context pins the slab slot; the view must not outlive that context.

## benchmark

run the deterministic serving traces in release mode:

```text
cargo run --release --bin kvpage-bench
```

the benchmark covers 64 chat sessions, 32 rag sessions over eight shared
contexts, and a 32-block working set constrained to eight ram slots. latency
percentiles below are from one measured release run on the local windows host;
they are workload observations, not hardware-independent guarantees.
cached-token throughput uses lookup time only and excludes trace setup. spill
reload percentiles combine prefetch completion and synchronous lookup reloads.

| scenario | metric | measured result |
| --- | --- | --- |
| chat | sessions; shared prompt; turns | 64; 512 tokens; 4 x 128 tokens |
| chat | prefix cache hit rate | 50.00% |
| chat | ram saved through shared-prefix ownership | 7.88 mb; 49.22% |
| chat | match p50 / p95 / p99 | 4,500 / 7,500 / 7,800 ns |
| rag | prefix reuse | 94.16% |
| rag | cow fork rate | 100.00% (32 / 32) |
| rag | cached-token throughput | 137,628,673 tokens/sec |
| rag | match p50 / p95 / p99 | 13,200 / 21,000 / 21,300 ns |
| spill | working set / ram capacity | 32 / 8 blocks |
| spill | disk spills / reloads | 56 / 32 |
| spill | raw / stored; prefetch hit rate | 9.42x; 100.00% |
| spill | spill p50 / p95 / p99 | 1,977.70 / 2,642.10 / 15,538.90 us |
| spill | reload p50 / p95 / p99 | 18,553.70 / 23,335.60 / 24,763.30 us |

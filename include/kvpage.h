#ifndef kvpage_h
#define kvpage_h

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kvpage_engine kvpage_engine_t;

#define kvpage_status_ok 0
#define kvpage_status_error -1
#define kvpage_status_panic -127

typedef struct kvpage_stats {
    uint64_t hits;
    uint64_t misses;
    uint64_t cow_forks;
    uint64_t disk_spills;
    uint64_t disk_reloads;
    uint64_t prefetch_hits;
    double compression_ratio;
    uint64_t active_ram_bytes;
    uint64_t active_disk_bytes;
} kvpage_stats_t;

/* the engine owns its slab and worker; destroy it only after users stop accessing blocks. */
kvpage_engine_t *kvpage_engine_create(size_t num_shards,
                                      size_t blocks_per_shard,
                                      size_t block_bytes,
                                      size_t block_tokens,
                                      const char *data_dir);
void kvpage_engine_destroy(kvpage_engine_t *engine);

int32_t kvpage_alloc_block(kvpage_engine_t *engine,
                           uint32_t shard_hint,
                           uint32_t *out_block_id);

/* a returned pointer remains valid only while the matching block pin is held. */
uint8_t *kvpage_block_ptr(kvpage_engine_t *engine,
                          uint32_t block_id,
                          size_t *out_len);

int32_t kvpage_insert_prefix(kvpage_engine_t *engine,
                             const uint32_t *tokens,
                             size_t tokens_len,
                             const uint32_t *block_ids,
                             size_t block_count);

/* successful matches pin returned blocks; the caller must unpin each returned id. */
int32_t kvpage_match_prefix(kvpage_engine_t *engine,
                            const uint32_t *tokens,
                            size_t tokens_len,
                            uint32_t *out_blocks,
                            size_t block_capacity,
                            size_t *out_block_count,
                            size_t *out_matched_tokens);

int32_t kvpage_prefetch_prefix(kvpage_engine_t *engine,
                               const uint32_t *tokens,
                               size_t tokens_len);
int32_t kvpage_fork_block(kvpage_engine_t *engine,
                          uint32_t block_id,
                          uint32_t *out_block_id);
int32_t kvpage_pin_block(kvpage_engine_t *engine, uint32_t block_id);
int32_t kvpage_unpin_block(kvpage_engine_t *engine, uint32_t block_id);
int32_t kvpage_get_stats(kvpage_engine_t *engine,
                         kvpage_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif

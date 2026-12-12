/**
 * @file dictionary.c
 * @brief Dictionary encoding implementation
 *
 * Dictionary encoding stores unique values in a dictionary page,
 * and data pages contain RLE-encoded indices into the dictionary.
 */

#include "core/allocator.h"
#include <carquet/error.h>
#include <carquet/types.h>
#include "rle.h"
#include "core/buffer.h"
#include "core/endian.h"
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>

/* xxHash64 (src/util/xxhash.c) */
extern uint64_t carquet_xxhash64(const void* data, size_t length, uint64_t seed);

/* SIMD-dispatched gather functions for dictionary lookups */
extern void carquet_dispatch_gather_i32(const int32_t* dict, const uint32_t* indices, int64_t count, int32_t* output);
extern void carquet_dispatch_gather_i64(const int64_t* dict, const uint32_t* indices, int64_t count, int64_t* output);
extern void carquet_dispatch_gather_float(const float* dict, const uint32_t* indices, int64_t count, float* output);
extern void carquet_dispatch_gather_double(const double* dict, const uint32_t* indices, int64_t count, double* output);
extern bool carquet_dispatch_checked_gather_i32(const int32_t* dict, int32_t dict_count,
                                                 const uint32_t* indices, int64_t count, int32_t* output);
extern bool carquet_dispatch_checked_gather_i64(const int64_t* dict, int32_t dict_count,
                                                 const uint32_t* indices, int64_t count, int64_t* output);
extern bool carquet_dispatch_checked_gather_float(const float* dict, int32_t dict_count,
                                                   const uint32_t* indices, int64_t count, float* output);
extern bool carquet_dispatch_checked_gather_double(const double* dict, int32_t dict_count,
                                                    const uint32_t* indices, int64_t count, double* output);

/**
 * Ensure dict_data is aligned for type T before casting.
 * If misaligned, copies into a temporary aligned buffer.
 * Sets 'aligned_ptr' to the aligned pointer (type T*) and
 * 'aligned_buf' to the temp allocation (NULL if no copy needed).
 */
#define ENSURE_DICT_ALIGNED(dict_data, dict_bytes, T, aligned_ptr, aligned_buf) \
    do { \
        if (((uintptr_t)(dict_data)) % _Alignof(T) == 0) { \
            (aligned_ptr) = (const T*)(dict_data); \
            (aligned_buf) = NULL; \
        } else { \
            (aligned_buf) = carquet_mem_malloc(dict_bytes); \
            if (!(aligned_buf)) { \
                (aligned_ptr) = NULL; \
            } else { \
                memcpy((aligned_buf), (dict_data), (dict_bytes)); \
                (aligned_ptr) = (const T*)(aligned_buf); \
            } \
        } \
    } while (0)

/* ============================================================================
 * Dictionary Builder
 * ============================================================================
 */

/* Open-addressing table over the entries already serialized in dict_buffer:
 * a slot holds entry index + 1 (0 = empty), an entry records where its bytes
 * sit in dict_buffer. No allocation per entry, values are stored once. */
typedef struct {
    size_t offset;                 /* Of the value bytes in dict_buffer */
    uint32_t size;
    uint32_t hash;
} dict_entry_t;

typedef struct {
    uint32_t* slots;
    size_t num_slots;              /* Power of 2 */
    dict_entry_t* entries;
    size_t entries_capacity;
    size_t count;

    carquet_buffer_t dict_buffer;  /* Stores dictionary values */
    uint32_t* indices;             /* Maps input index to dict index */
    size_t indices_capacity;
    size_t indices_count;

    size_t value_size;             /* For fixed-size types */
    bool is_variable_length;

    /* Early-abort cap. When max_dict_bytes is non-zero and the PLAIN
     * dictionary payload grows past it, the builder stops admitting new
     * entries and sets `abandoned` so the caller can bail out to PLAIN
     * without scanning the rest of the input or serializing indices. */
    size_t max_dict_bytes;
    bool abandoned;
} dict_builder_t;

#define DICT_BUILDER_INITIAL_SLOTS 1024U  /* Must be power of 2 */

/* Double the slot table (load factor stays <= 1/2 for linear probing). */
static carquet_status_t dict_builder_grow_slots(dict_builder_t* builder) {
    size_t new_count = builder->num_slots * 2;
    uint32_t* new_slots = carquet_mem_calloc(new_count, sizeof(uint32_t));
    if (!new_slots) {
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }
    size_t mask = new_count - 1;
    for (size_t i = 0; i < builder->count; i++) {
        size_t b = builder->entries[i].hash & mask;
        while (new_slots[b]) b = (b + 1) & mask;
        new_slots[b] = (uint32_t)i + 1;
    }
    carquet_mem_free(builder->slots);
    builder->slots = new_slots;
    builder->num_slots = new_count;
    return CARQUET_OK;
}

/**
 * Fast hash for fixed-size values using murmur3-style finalizer.
 */
static inline uint32_t dict_hash_fixed32(const uint8_t* data) {
    uint32_t h;
    memcpy(&h, data, 4);
    h ^= h >> 16;
    h *= 0x85ebca6b;
    h ^= h >> 13;
    h *= 0xc2b2ae35;
    h ^= h >> 16;
    return h;
}

static inline uint64_t dict_mix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static inline uint32_t dict_hash_fixed64(const uint8_t* data) {
    uint64_t k;
    memcpy(&k, data, 8);
    return (uint32_t)dict_mix64(k);
}

static uint32_t dict_hash(const uint8_t* data, size_t size) {
    /* Fast paths for common fixed-size types */
    if (size == 4) return dict_hash_fixed32(data);
    if (size == 8) return dict_hash_fixed64(data);

    /* Short strings: two (overlapping) 8-byte words, no call. */
    if (size > 8 && size <= 16) {
        uint64_t a, b;
        memcpy(&a, data, 8);
        memcpy(&b, data + size - 8, 8);
        return (uint32_t)dict_mix64(a ^ dict_mix64(b + size));
    }
    if (size < 8) {
        uint64_t a = 0;
        if (size) memcpy(&a, data, size);
        return (uint32_t)dict_mix64(a + size);
    }
    return (uint32_t)carquet_xxhash64(data, size, 0);
}

static carquet_status_t dict_builder_init(dict_builder_t* builder,
                                           size_t expected_count,
                                           size_t value_size,
                                           bool is_variable_length) {
    memset(builder, 0, sizeof(*builder));

    builder->num_slots = DICT_BUILDER_INITIAL_SLOTS;
    builder->slots = carquet_mem_calloc(builder->num_slots, sizeof(uint32_t));
    builder->entries_capacity = DICT_BUILDER_INITIAL_SLOTS / 2;
    builder->entries = carquet_mem_malloc(builder->entries_capacity * sizeof(dict_entry_t));
    builder->indices_capacity = expected_count > 0 ? expected_count : 1024;
    builder->indices = carquet_mem_malloc(builder->indices_capacity * sizeof(uint32_t));
    if (!builder->slots || !builder->entries || !builder->indices ||
        carquet_buffer_init_capacity(&builder->dict_buffer, 4096) != CARQUET_OK) {
        carquet_mem_free(builder->slots);
        carquet_mem_free(builder->entries);
        carquet_mem_free(builder->indices);
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }

    builder->value_size = value_size;
    builder->is_variable_length = is_variable_length;

    return CARQUET_OK;
}

static void dict_builder_destroy(dict_builder_t* builder) {
    carquet_mem_free(builder->slots);
    carquet_mem_free(builder->entries);
    carquet_buffer_destroy(&builder->dict_buffer);
    carquet_mem_free(builder->indices);
}

static carquet_status_t dict_builder_add(dict_builder_t* builder,
                                          const uint8_t* value,
                                          size_t value_size) {
    /* Ensure indices array has space */
    if (builder->indices_count >= builder->indices_capacity) {
        size_t new_cap = builder->indices_capacity * 2;
        uint32_t* new_indices = carquet_mem_realloc(builder->indices, new_cap * sizeof(uint32_t));
        if (!new_indices) {
            return CARQUET_ERROR_OUT_OF_MEMORY;
        }
        builder->indices = new_indices;
        builder->indices_capacity = new_cap;
    }

    uint32_t hash = dict_hash(value, value_size);
    size_t mask = builder->num_slots - 1;
    size_t b = hash & mask;
    uint32_t slot;
    while ((slot = builder->slots[b]) != 0) {
        const dict_entry_t* entry = &builder->entries[slot - 1];
        if (entry->hash == hash && entry->size == value_size &&
            (value_size == 0 ||
             memcmp(builder->dict_buffer.data + entry->offset, value, value_size) == 0)) {
            builder->indices[builder->indices_count++] = slot - 1;
            return CARQUET_OK;
        }
        b = (b + 1) & mask;
    }

    /* New entry: make room first so nothing below needs undoing. Entry sizes
     * are uint32 (callers pass int32 BYTE_ARRAY lengths or type lengths). */
    if (value_size > UINT32_MAX || builder->count >= UINT32_MAX - 1) {
        return CARQUET_ERROR_ENCODE;
    }
    if (builder->count == builder->entries_capacity) {
        size_t new_cap = builder->entries_capacity * 2;
        dict_entry_t* grown = carquet_mem_realloc(builder->entries, new_cap * sizeof(dict_entry_t));
        if (!grown) {
            return CARQUET_ERROR_OUT_OF_MEMORY;
        }
        builder->entries = grown;
        builder->entries_capacity = new_cap;
    }
    if ((builder->count + 1) * 2 > builder->num_slots) {
        CARQUET_RETURN_IF_ERROR(dict_builder_grow_slots(builder));
        mask = builder->num_slots - 1;
        b = hash & mask;
        while (builder->slots[b]) b = (b + 1) & mask;
    }

    /* Append to the dictionary buffer. A failed append must not leave an
     * indexed entry without its bytes, so the entry is recorded only after. */
    size_t start = builder->dict_buffer.size;
    carquet_status_t append_status = CARQUET_OK;
    if (builder->is_variable_length) {
        append_status = carquet_buffer_append_u32_le(&builder->dict_buffer, (uint32_t)value_size);
    }
    size_t offset = builder->dict_buffer.size;
    if (append_status == CARQUET_OK) {
        append_status = carquet_buffer_append(&builder->dict_buffer, value, value_size);
    }
    if (append_status != CARQUET_OK) {
        builder->dict_buffer.size = start;
        return append_status;
    }

    dict_entry_t* entry = &builder->entries[builder->count];
    entry->offset = offset;
    entry->size = (uint32_t)value_size;
    entry->hash = hash;
    builder->slots[b] = (uint32_t)builder->count + 1;
    builder->indices[builder->indices_count++] = (uint32_t)builder->count;
    builder->count++;

    /* Early-abort: the dictionary is no longer worthwhile once its PLAIN
     * payload exceeds the budget. Stop here; the caller detects `abandoned`
     * and falls back to PLAIN without touching the rest of the input. */
    if (builder->max_dict_bytes &&
        builder->dict_buffer.size > builder->max_dict_bytes) {
        builder->abandoned = true;
    }

    return CARQUET_OK;
}

/* ============================================================================
 * Dictionary Encoding
 * ============================================================================
 */

static int bit_width_for_count(uint32_t count) {
    if (count == 0) return 0;
    count--; /* Max index */
    int width = 0;
    while (count > 0) {
        width++;
        count >>= 1;
    }
    return width > 0 ? width : 1;
}

static carquet_status_t build_fixed(carquet_physical_type_t type, size_t size,
                                    const void* values, int64_t count,
                                    size_t max_dict_bytes,
                                    carquet_buffer_t* dict_output,
                                    uint32_t* indices, uint32_t* num_entries,
                                    bool* abandoned);

static carquet_status_t dictionary_encode_fixed(
    carquet_physical_type_t type,
    size_t value_size,
    const void* values,
    int64_t count,
    carquet_buffer_t* dict_output,
    carquet_buffer_t* indices_output) {

    if (count < 0 || (uint64_t)count > (uint64_t)(SIZE_MAX / sizeof(uint32_t))) {
        return CARQUET_ERROR_INVALID_ARGUMENT;
    }
    if (count == 0) {
        return carquet_buffer_append_byte(indices_output, 0);
    }

    uint32_t* indices = carquet_mem_malloc((size_t)count * sizeof(uint32_t));
    if (!indices) {
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }

    size_t dict_base = dict_output->size;
    uint32_t num_entries = 0;
    bool abandoned = false;
    carquet_status_t status = build_fixed(type, value_size, values, count, 0,
                                          dict_output, indices, &num_entries,
                                          &abandoned);
    if (status == CARQUET_OK) {
        int bit_width = bit_width_for_count(num_entries);
        status = carquet_buffer_append_byte(indices_output, (uint8_t)bit_width);
        if (status == CARQUET_OK) {
            status = carquet_rle_encode_all(indices, count, bit_width, indices_output);
        }
    } else {
        dict_output->size = dict_base;
    }

    carquet_mem_free(indices);
    return status;
}

carquet_status_t carquet_dictionary_encode_int32(
    const int32_t* values,
    int64_t count,
    carquet_buffer_t* dict_output,
    carquet_buffer_t* indices_output) {
    return dictionary_encode_fixed(CARQUET_PHYSICAL_INT32, sizeof(int32_t),
                                   values, count, dict_output, indices_output);
}

carquet_status_t carquet_dictionary_encode_int64(
    const int64_t* values,
    int64_t count,
    carquet_buffer_t* dict_output,
    carquet_buffer_t* indices_output) {
    return dictionary_encode_fixed(CARQUET_PHYSICAL_INT64, sizeof(int64_t),
                                   values, count, dict_output, indices_output);
}

carquet_status_t carquet_dictionary_encode_float(
    const float* values,
    int64_t count,
    carquet_buffer_t* dict_output,
    carquet_buffer_t* indices_output) {
    return dictionary_encode_fixed(CARQUET_PHYSICAL_FLOAT, sizeof(float),
                                   values, count, dict_output, indices_output);
}

carquet_status_t carquet_dictionary_encode_double(
    const double* values,
    int64_t count,
    carquet_buffer_t* dict_output,
    carquet_buffer_t* indices_output) {
    return dictionary_encode_fixed(CARQUET_PHYSICAL_DOUBLE, sizeof(double),
                                   values, count, dict_output, indices_output);
}

carquet_status_t carquet_dictionary_encode_byte_array(
    const carquet_byte_array_t* values,
    int64_t count,
    carquet_buffer_t* dict_output,
    carquet_buffer_t* indices_output) {

    dict_builder_t builder;
    carquet_status_t status = dict_builder_init(&builder, (size_t)count, 0, true);
    if (status != CARQUET_OK) {
        return status;
    }

    for (int64_t i = 0; i < count; i++) {
        if (values[i].length < 0 || (!values[i].data && values[i].length > 0)) {
            dict_builder_destroy(&builder);
            return CARQUET_ERROR_INVALID_ARGUMENT;
        }
        status = dict_builder_add(&builder, values[i].data, (size_t)values[i].length);
        if (status != CARQUET_OK) {
            dict_builder_destroy(&builder);
            return status;
        }
    }

    status = carquet_buffer_append(dict_output, builder.dict_buffer.data, builder.dict_buffer.size);
    if (status == CARQUET_OK) {
        int bit_width = bit_width_for_count((uint32_t)builder.count);
        status = carquet_buffer_append_byte(indices_output, (uint8_t)bit_width);
        if (status == CARQUET_OK) {
            status = carquet_rle_encode_all(builder.indices, count, bit_width, indices_output);
        }
    }

    dict_builder_destroy(&builder);
    return status;
}

/* ============================================================================
 * Capped dictionary build (the column writer's path)
 * ============================================================================
 */

/* Fixed-width values (INT32/INT64/FLOAT/DOUBLE/FIXED_LEN_BYTE_ARRAY) are
 * deduplicated in an open-addressing table whose slots hold entry index + 1
 * (0 = empty). The entries themselves are the PLAIN dictionary payload being
 * built, so a lookup compares against payload bytes: no per-entry allocation,
 * no chain walk, no memcmp call for 4- and 8-byte values. Entries are
 * numbered in first-occurrence order, exactly like the chained builder. */
typedef struct {
    uint32_t* slots;
    size_t mask;
} fixed_table_t;

static inline uint32_t fixed_hash(const uint8_t* v, size_t size) {
    if (size == 4) return dict_hash_fixed32(v);
    if (size == 8) return dict_hash_fixed64(v);
    return dict_hash(v, size);
}

static inline bool fixed_equal(const uint8_t* a, const uint8_t* b, size_t size) {
    if (size == 4) {
        uint32_t x, y;
        memcpy(&x, a, 4); memcpy(&y, b, 4);
        return x == y;
    }
    if (size == 8) {
        uint64_t x, y;
        memcpy(&x, a, 8); memcpy(&y, b, 8);
        return x == y;
    }
    return memcmp(a, b, size) == 0;
}

static carquet_status_t fixed_table_grow(fixed_table_t* t, const uint8_t* entries,
                                         uint32_t count, size_t size) {
    size_t cap = t->slots ? (t->mask + 1) * 2 : 1024;
    uint32_t* slots = carquet_mem_calloc(cap, sizeof(uint32_t));
    if (!slots) return CARQUET_ERROR_OUT_OF_MEMORY;
    size_t mask = cap - 1;
    for (uint32_t e = 0; e < count; e++) {
        size_t b = fixed_hash(entries + (size_t)e * size, size) & mask;
        while (slots[b]) b = (b + 1) & mask;
        slots[b] = e + 1;
    }
    carquet_mem_free(t->slots);
    t->slots = slots;
    t->mask = mask;
    return CARQUET_OK;
}

/* Bring value i into PLAIN (little-endian) form. */
static inline const uint8_t* fixed_value_le(carquet_physical_type_t type,
                                            const void* values, int64_t i,
                                            size_t size, uint8_t* tmp) {
    switch (type) {
        case CARQUET_PHYSICAL_INT32:
            carquet_write_i32_le(tmp, ((const int32_t*)values)[i]); return tmp;
        case CARQUET_PHYSICAL_INT64:
            carquet_write_i64_le(tmp, ((const int64_t*)values)[i]); return tmp;
        case CARQUET_PHYSICAL_FLOAT:
            carquet_write_f32_le(tmp, ((const float*)values)[i]); return tmp;
        case CARQUET_PHYSICAL_DOUBLE:
            carquet_write_f64_le(tmp, ((const double*)values)[i]); return tmp;
        default:
            return (const uint8_t*)values + (size_t)i * size;
    }
}

#if CARQUET_LITTLE_ENDIAN
/* 4- and 8-byte values on a little-endian host, where a value's bytes in
 * memory already are its PLAIN form: each value is one machine word, hashed
 * with a multiplicative (Fibonacci) hash taking the top bits of the product,
 * so every input bit reaches the slot index. Entries live in a word array
 * (no unaligned payload loads), and a value equal to the previous one reuses
 * its index without a lookup. Same first-occurrence numbering and the same
 * early-abort rule as the generic loop below, so the same dictionary and
 * indices. */
static inline uint64_t word_load(const uint8_t* p, size_t size) {
    if (size == 4) {
        uint32_t v;
        memcpy(&v, p, 4);
        return v;
    }
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

/* The xor-shift pre-mix brings the high bits (exponent and leading mantissa
 * bits of a float/double, which are often the only varying bits) down
 * before the multiply. Probe sequences must stay short: each extra probe is
 * a mispredicted branch after a dependent load, which costs more than the
 * hash. */
static inline size_t word_slot(uint64_t x, size_t size, unsigned bits) {
    if (size == 4) {
        uint32_t h = (uint32_t)x;
        h ^= h >> 16;
        return (size_t)((h * 0x9E3779B1u) >> (32 - bits));
    }
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 32;
    return (size_t)((x * 0x9E3779B97F4A7C15ULL) >> (64 - bits));
}

/* Append the n entries (one word each) to dict_output as PLAIN values. */
static carquet_status_t fixed_word_emit(size_t size, const uint64_t* entries, uint32_t n,
                                        carquet_buffer_t* dict_output) {
    if (n == 0) return CARQUET_OK;
    size_t base = dict_output->size;
    carquet_status_t status = carquet_buffer_resize(dict_output, base + (size_t)n * size);
    if (status != CARQUET_OK) return status;
    uint8_t* out = dict_output->data + base;
    if (size == 8) {
        memcpy(out, entries, (size_t)n * 8);
    } else {
        for (uint32_t e = 0; e < n; e++) {
            uint32_t v = (uint32_t)entries[e];
            memcpy(out + (size_t)e * 4, &v, 4);
        }
    }
    return CARQUET_OK;
}

/* Room for one more entry. */
static inline bool fixed_word_entries_grow(uint64_t** entries, size_t* cap, uint32_t n) {
    if (n < *cap) return true;
    size_t ncap = *cap ? *cap * 2 : 256;
    uint64_t* grown = (ncap <= SIZE_MAX / sizeof(uint64_t))
        ? carquet_mem_realloc(*entries, ncap * sizeof(uint64_t)) : NULL;
    if (!grown) return false;
    *entries = grown;
    *cap = ncap;
    return true;
}

/* Load factor at most 1/8 while the table is small (up to 64K slots,
 * 256 KB), then at most 1/2. */
static inline bool fixed_word_table_full(uint32_t n, size_t slots) {
    return (size_t)n * (slots <= ((size_t)1 << 16) ? 8 : 2) > slots;
}

/* Hash-table dictionary of 4 / 8-byte words, entries numbered by first
 * occurrence. Resumes at value `start` with the n entries found so far
 * (`entries`, owned and freed here, NULL when starting from scratch). */
static carquet_status_t build_fixed_word_from(size_t size, const uint8_t* src,
                                              int64_t count, int64_t start,
                                              uint64_t* entries, size_t entries_cap,
                                              uint32_t n, size_t max_dict_bytes,
                                              carquet_buffer_t* dict_output,
                                              uint32_t* indices, uint32_t* num_entries,
                                              bool* abandoned) {
    unsigned bits = 10;
    while (bits < 31 && fixed_word_table_full(n, (size_t)1 << bits)) bits++;
    size_t mask = ((size_t)1 << bits) - 1;
    uint32_t* slots = carquet_mem_calloc(mask + 1, sizeof(uint32_t));
    carquet_status_t status = CARQUET_OK;
    if (!slots) {
        status = CARQUET_ERROR_OUT_OF_MEMORY;
        count = 0;
    } else {
        for (uint32_t e = 0; e < n; e++) {
            size_t b = word_slot(entries[e], size, bits);
            while (slots[b]) b = (b + 1) & mask;
            slots[b] = e + 1;
        }
    }
    uint64_t prev = 0;
    uint32_t prev_index = UINT32_MAX;   /* none yet */
    for (int64_t i = start; i < count; i++) {
        uint64_t x = word_load(src + (size_t)i * size, size);
        if (x == prev && prev_index != UINT32_MAX) {
            indices[i] = prev_index;
            continue;
        }
        size_t b = word_slot(x, size, bits);
        uint32_t slot;
        while ((slot = slots[b]) != 0 && entries[slot - 1] != x) {
            b = (b + 1) & mask;
        }
        if (!slot) {
            if (n == UINT32_MAX) { status = CARQUET_ERROR_ENCODE; break; }
            if (!fixed_word_entries_grow(&entries, &entries_cap, n)) {
                status = CARQUET_ERROR_OUT_OF_MEMORY;
                break;
            }
            entries[n] = x;
            slots[b] = n + 1;
            slot = ++n;
            /* Same budget rule as the generic loop. */
            if (max_dict_bytes && (size_t)n * size > max_dict_bytes) {
                *abandoned = true;
                break;
            }
            if (fixed_word_table_full(n, mask + 1)) {
                if (bits >= 30) { status = CARQUET_ERROR_ENCODE; break; }
                unsigned nbits = bits + 1;
                size_t nmask = ((size_t)1 << nbits) - 1;
                uint32_t* nslots = carquet_mem_calloc(nmask + 1, sizeof(uint32_t));
                if (!nslots) { status = CARQUET_ERROR_OUT_OF_MEMORY; break; }
                for (uint32_t e = 0; e < n; e++) {
                    size_t nb = word_slot(entries[e], size, nbits);
                    while (nslots[nb]) nb = (nb + 1) & nmask;
                    nslots[nb] = e + 1;
                }
                carquet_mem_free(slots);
                slots = nslots;
                bits = nbits;
                mask = nmask;
            }
        }
        indices[i] = prev_index = slot - 1;
        prev = x;
    }
    if (status == CARQUET_OK && !*abandoned) {
        status = fixed_word_emit(size, entries, n, dict_output);
    }
    carquet_mem_free(slots);
    carquet_mem_free(entries);
    *num_entries = n;
    return status;
}
#endif

#if CARQUET_LITTLE_ENDIAN
extern void carquet_dispatch_minmax_i32(const int32_t* values, int64_t count,
                                        int32_t* min_value, int32_t* max_value);
extern void carquet_dispatch_minmax_i64(const int64_t* values, int64_t count,
                                        int64_t* min_value, int64_t* max_value);

/* Values of an INT32 / INT64 chunk spread over fewer than this many
 * integers, or over fewer integers than the chunk has values, go through a
 * direct table. */
#define DIRECT_DICT_MIN_SPAN ((uint64_t)1 << 16)
#define DIRECT_DICT_MAX_SPAN ((uint64_t)1 << 20)
#define DIRECT_DICT_PREFIX 4096
/* Values checked, then looked up, at a time: they stay in L1 in between. */
#define DIRECT_DICT_BLOCK 2048

static inline void direct_dict_minmax(size_t size, const uint8_t* src, int64_t n,
                                      int64_t* lo, int64_t* hi) {
    if (size == 4) {
        int32_t a, b;
        carquet_dispatch_minmax_i32((const int32_t*)(const void*)src, n, &a, &b);
        *lo = a; *hi = b;
    } else {
        carquet_dispatch_minmax_i64((const int64_t*)(const void*)src, n, lo, hi);
    }
}

/* Dictionary of an integer chunk. While the values seen so far span fewer
 * integers than the table has slots, the slot of a value is its low bits
 * (distinct values less than a table apart never share them), with no
 * hashing or probing. The span is followed block by block, in the same pass
 * as the lookups: the table grows with it, and a chunk whose values turn out
 * scattered continues in the hash table with the entries found so far. A
 * prefix decides first, so scattered values cost no table at all. Same
 * first-occurrence numbering and early-abort rule as the hash table, so the
 * same dictionary and indices whichever path a chunk takes. */
static carquet_status_t build_fixed_int(size_t size, const uint8_t* src,
                                        int64_t count, size_t max_dict_bytes,
                                        carquet_buffer_t* dict_output,
                                        uint32_t* indices, uint32_t* num_entries,
                                        bool* abandoned) {
    uint64_t limit = (uint64_t)count > DIRECT_DICT_MIN_SPAN ? (uint64_t)count
                                                            : DIRECT_DICT_MIN_SPAN;
    if (limit > DIRECT_DICT_MAX_SPAN) limit = DIRECT_DICT_MAX_SPAN;
    int64_t lo = 0, hi = 0;
    direct_dict_minmax(size, src, count < DIRECT_DICT_PREFIX ? count : DIRECT_DICT_PREFIX,
                       &lo, &hi);
    if ((uint64_t)hi - (uint64_t)lo >= limit) {
        return build_fixed_word_from(size, src, count, 0, NULL, 0, 0, max_dict_bytes,
                                     dict_output, indices, num_entries, abandoned);
    }

    unsigned bits = 12;
    while (((uint64_t)1 << bits) <= (uint64_t)hi - (uint64_t)lo) bits++;
    size_t mask = ((size_t)1 << bits) - 1;
    uint32_t* map = carquet_mem_calloc(mask + 1, sizeof(uint32_t));
    uint64_t* entries = NULL;
    size_t entries_cap = 0;
    carquet_status_t status = map ? CARQUET_OK : CARQUET_ERROR_OUT_OF_MEMORY;
    uint32_t n = 0;

    for (int64_t i = 0; status == CARQUET_OK && !*abandoned && i < count; ) {
        int64_t block = count - i < DIRECT_DICT_BLOCK ? count - i : DIRECT_DICT_BLOCK;
        const uint8_t* p = src + (size_t)i * size;
        int64_t blo, bhi;
        direct_dict_minmax(size, p, block, &blo, &bhi);
        if (blo < lo) lo = blo;
        if (bhi > hi) hi = bhi;
        uint64_t span = (uint64_t)hi - (uint64_t)lo;
        if (span >= limit) {
            carquet_mem_free(map);
            return build_fixed_word_from(size, src, count, i, entries, entries_cap, n,
                                         max_dict_bytes, dict_output, indices,
                                         num_entries, abandoned);
        }
        if (span > mask) {
            unsigned nbits = bits + 1;
            while (((uint64_t)1 << nbits) <= span) nbits++;
            size_t nmask = ((size_t)1 << nbits) - 1;
            uint32_t* nmap = carquet_mem_calloc(nmask + 1, sizeof(uint32_t));
            if (!nmap) { status = CARQUET_ERROR_OUT_OF_MEMORY; break; }
            for (uint32_t e = 0; e < n; e++) nmap[entries[e] & nmask] = e + 1;
            carquet_mem_free(map);
            map = nmap;
            bits = nbits;
            mask = nmask;
        }
        if (size == 8) {
            const uint64_t* p64 = (const uint64_t*)(const void*)p;
            int64_t j = 0;
            for (; j + 4 <= block; j += 4) {
                uint64_t x0 = p64[j + 0], x1 = p64[j + 1];
                uint64_t x2 = p64[j + 2], x3 = p64[j + 3];
                uint32_t s0 = map[x0 & mask], s1 = map[x1 & mask];
                uint32_t s2 = map[x2 & mask], s3 = map[x3 & mask];
                if ((s0 == 0) | (s1 == 0) | (s2 == 0) | (s3 == 0)) {
                    for (int64_t k = 0; k < 4; k++) {
                        uint64_t x = p64[j + k];
                        uint32_t slot = map[x & mask];
                        if (!slot) {
                            if (n == UINT32_MAX) { status = CARQUET_ERROR_ENCODE; goto done_block; }
                            if (!fixed_word_entries_grow(&entries, &entries_cap, n)) {
                                status = CARQUET_ERROR_OUT_OF_MEMORY;
                                goto done_block;
                            }
                            entries[n] = x;
                            slot = ++n;
                            map[x & mask] = slot;
                            if (max_dict_bytes && (size_t)n * 8 > max_dict_bytes) {
                                *abandoned = true;
                                goto done_block;
                            }
                        }
                        indices[i + j + k] = slot - 1;
                    }
                    continue;
                }
                indices[i + j + 0] = s0 - 1;
                indices[i + j + 1] = s1 - 1;
                indices[i + j + 2] = s2 - 1;
                indices[i + j + 3] = s3 - 1;
            }
            for (; j < block; j++) {
                uint64_t x = p64[j];
                uint32_t slot = map[x & mask];
                if (!slot) {
                    if (n == UINT32_MAX) { status = CARQUET_ERROR_ENCODE; break; }
                    if (!fixed_word_entries_grow(&entries, &entries_cap, n)) {
                        status = CARQUET_ERROR_OUT_OF_MEMORY;
                        break;
                    }
                    entries[n] = x;
                    slot = ++n;
                    map[x & mask] = slot;
                    if (max_dict_bytes && (size_t)n * 8 > max_dict_bytes) {
                        *abandoned = true;
                        break;
                    }
                }
                indices[i + j] = slot - 1;
            }
        } else {
            const uint32_t* p32 = (const uint32_t*)(const void*)p;
            int64_t j = 0;
            for (; j + 4 <= block; j += 4) {
                uint32_t x0 = p32[j + 0], x1 = p32[j + 1];
                uint32_t x2 = p32[j + 2], x3 = p32[j + 3];
                uint32_t s0 = map[x0 & mask], s1 = map[x1 & mask];
                uint32_t s2 = map[x2 & mask], s3 = map[x3 & mask];
                if ((s0 == 0) | (s1 == 0) | (s2 == 0) | (s3 == 0)) {
                    for (int64_t k = 0; k < 4; k++) {
                        uint32_t x = p32[j + k];
                        uint32_t slot = map[x & mask];
                        if (!slot) {
                            if (n == UINT32_MAX) { status = CARQUET_ERROR_ENCODE; goto done_block; }
                            if (!fixed_word_entries_grow(&entries, &entries_cap, n)) {
                                status = CARQUET_ERROR_OUT_OF_MEMORY;
                                goto done_block;
                            }
                            entries[n] = x;
                            slot = ++n;
                            map[x & mask] = slot;
                            if (max_dict_bytes && (size_t)n * 4 > max_dict_bytes) {
                                *abandoned = true;
                                goto done_block;
                            }
                        }
                        indices[i + j + k] = slot - 1;
                    }
                    continue;
                }
                indices[i + j + 0] = s0 - 1;
                indices[i + j + 1] = s1 - 1;
                indices[i + j + 2] = s2 - 1;
                indices[i + j + 3] = s3 - 1;
            }
            for (; j < block; j++) {
                uint32_t x = p32[j];
                uint32_t slot = map[x & mask];
                if (!slot) {
                    if (n == UINT32_MAX) { status = CARQUET_ERROR_ENCODE; break; }
                    if (!fixed_word_entries_grow(&entries, &entries_cap, n)) {
                        status = CARQUET_ERROR_OUT_OF_MEMORY;
                        break;
                    }
                    entries[n] = x;
                    slot = ++n;
                    map[x & mask] = slot;
                    if (max_dict_bytes && (size_t)n * 4 > max_dict_bytes) {
                        *abandoned = true;
                        break;
                    }
                }
                indices[i + j] = slot - 1;
            }
        }
done_block:
        i += block;
    }
    if (status == CARQUET_OK && !*abandoned) {
        status = fixed_word_emit(size, entries, n, dict_output);
    }
    carquet_mem_free(map);
    carquet_mem_free(entries);
    *num_entries = n;
    return status;
}
#endif

static carquet_status_t build_fixed(carquet_physical_type_t type, size_t size,
                                    const void* values, int64_t count,
                                    size_t max_dict_bytes,
                                    carquet_buffer_t* dict_output,
                                    uint32_t* indices, uint32_t* num_entries,
                                    bool* abandoned) {
#if CARQUET_LITTLE_ENDIAN
    if ((type == CARQUET_PHYSICAL_INT32 && size == 4) ||
        (type == CARQUET_PHYSICAL_INT64 && size == 8)) {
        return build_fixed_int(size, (const uint8_t*)values, count, max_dict_bytes,
                               dict_output, indices, num_entries, abandoned);
    }
    if (size == 4 || size == 8) {
        return build_fixed_word_from(size, (const uint8_t*)values, count, 0, NULL, 0, 0,
                                     max_dict_bytes, dict_output, indices,
                                     num_entries, abandoned);
    }
#endif
    fixed_table_t t = {NULL, 0};
    uint32_t n = 0;
    size_t base = dict_output->size;
    carquet_status_t status = fixed_table_grow(&t, NULL, 0, size);
    for (int64_t i = 0; status == CARQUET_OK && i < count; i++) {
        uint8_t tmp[8];
        const uint8_t* v = fixed_value_le(type, values, i, size, tmp);
        size_t b = fixed_hash(v, size) & t.mask;
        const uint8_t* entries = dict_output->data + base;
        uint32_t slot;
        while ((slot = t.slots[b]) != 0 &&
               !fixed_equal(entries + (size_t)(slot - 1) * size, v, size)) {
            b = (b + 1) & t.mask;
        }
        if (slot) {
            indices[i] = slot - 1;
            continue;
        }
        if (n == UINT32_MAX) { status = CARQUET_ERROR_ENCODE; break; }
        status = carquet_buffer_append(dict_output, v, size);
        if (status != CARQUET_OK) break;
        t.slots[b] = n + 1;
        indices[i] = n++;
        /* Same budget rule as the chained builder: stop as soon as the PLAIN
         * payload exceeds the cap. */
        if (max_dict_bytes && (size_t)n * size > max_dict_bytes) {
            *abandoned = true;
            break;
        }
        /* Keep the load factor at or below one half. */
        if ((size_t)n * 2 > t.mask + 1) {
            status = fixed_table_grow(&t, dict_output->data + base, n, size);
        }
    }
    carquet_mem_free(t.slots);
    *num_entries = n;
    return status;
}

/* Single-pass dictionary build with an early-abort budget, applying the same
 * PLAIN value marshaling as the per-type encoders above. On success the PLAIN
 * dictionary payload is appended to dict_output, *indices_out receives one
 * entry index per input value (count entries, carquet_mem_free to release)
 * and *num_entries the dictionary size. If the payload would exceed
 * max_dict_bytes, it stops immediately (without scanning the remaining input)
 * and reports *abandoned = true, with no indices, so the caller can fall back
 * to PLAIN. When max_dict_bytes is 0 the cap is disabled. */
/* carquet_dictionary_build_capped with a caller-owned index buffer that
 * outlives the call: *indices_io (of *indices_cap entries, NULL / 0 at
 * first) is reused when it holds count entries and replaced otherwise, so a
 * writer encoding chunk after chunk allocates it once. On success it holds
 * the count indices; on failure or abandon its content is unspecified. The
 * caller frees *indices_io with carquet_mem_free. */
carquet_status_t carquet_dictionary_build_capped_reuse(
    carquet_physical_type_t type,
    int32_t type_length,
    const void* fixed_values,
    const carquet_byte_array_t* ba_values,
    int64_t count,
    size_t max_dict_bytes,
    carquet_buffer_t* dict_output,
    uint32_t** indices_io,
    size_t* indices_cap,
    int32_t* num_entries,
    bool* abandoned) {

    if (abandoned) *abandoned = false;
    if (num_entries) *num_entries = 0;
    if (count <= 0 || !dict_output || !indices_io || !indices_cap || !num_entries ||
        (uint64_t)count > (uint64_t)(SIZE_MAX / sizeof(uint32_t))) {
        return CARQUET_ERROR_INVALID_ARGUMENT;
    }

    size_t value_size;
    switch (type) {
        case CARQUET_PHYSICAL_INT32:
        case CARQUET_PHYSICAL_FLOAT:  value_size = 4; break;
        case CARQUET_PHYSICAL_INT64:
        case CARQUET_PHYSICAL_DOUBLE: value_size = 8; break;
        case CARQUET_PHYSICAL_BYTE_ARRAY: value_size = 0; break;
        case CARQUET_PHYSICAL_FIXED_LEN_BYTE_ARRAY:
            if (type_length <= 0) return CARQUET_ERROR_INVALID_ARGUMENT;
            value_size = (size_t)type_length;
            break;
        default: return CARQUET_ERROR_NOT_IMPLEMENTED;
    }
    if (type == CARQUET_PHYSICAL_BYTE_ARRAY ? !ba_values : !fixed_values) {
        return CARQUET_ERROR_INVALID_ARGUMENT;
    }

    bool dropped = false;
    carquet_status_t status;
    if (type != CARQUET_PHYSICAL_BYTE_ARRAY) {
        if (*indices_cap < (size_t)count) {
            carquet_mem_free(*indices_io);
            *indices_io = carquet_mem_malloc((size_t)count * sizeof(uint32_t));
            *indices_cap = *indices_io ? (size_t)count : 0;
            if (!*indices_io) return CARQUET_ERROR_OUT_OF_MEMORY;
        }
        uint32_t n = 0;
        size_t base = dict_output->size;
        status = build_fixed(type, value_size, fixed_values, count, max_dict_bytes,
                             dict_output, *indices_io, &n, &dropped);
        if (status != CARQUET_OK || dropped || n > INT32_MAX) {
            dict_output->size = base;
            if (status == CARQUET_OK && !dropped) status = CARQUET_ERROR_ENCODE;
            if (dropped && abandoned) *abandoned = true;
            return status;
        }
        *num_entries = (int32_t)n;
        return CARQUET_OK;
    }

    dict_builder_t builder;
    status = dict_builder_init(&builder, (size_t)count, 0, true);
    if (status != CARQUET_OK) return status;
    builder.max_dict_bytes = max_dict_bytes;
    for (int64_t i = 0; i < count && !builder.abandoned; i++) {
        if (ba_values[i].length < 0 ||
            (!ba_values[i].data && ba_values[i].length > 0)) {
            status = CARQUET_ERROR_INVALID_ARGUMENT;
            break;
        }
        status = dict_builder_add(&builder, ba_values[i].data,
                                  (size_t)ba_values[i].length);
        if (status != CARQUET_OK) break;
    }
    if (status == CARQUET_OK && builder.abandoned) {
        if (abandoned) *abandoned = true;
    } else if (status == CARQUET_OK && builder.count > INT32_MAX) {
        status = CARQUET_ERROR_ENCODE;
    } else if (status == CARQUET_OK) {
        status = carquet_buffer_append(dict_output, builder.dict_buffer.data,
                                       builder.dict_buffer.size);
        if (status == CARQUET_OK) {
            /* Hand the index array over instead of copying it. */
            carquet_mem_free(*indices_io);
            *indices_io = builder.indices;
            *indices_cap = builder.indices_capacity;
            *num_entries = (int32_t)builder.count;
            builder.indices = NULL;
        }
    }
    dict_builder_destroy(&builder);
    return status;
}

carquet_status_t carquet_dictionary_build_capped(
    carquet_physical_type_t type,
    int32_t type_length,
    const void* fixed_values,
    const carquet_byte_array_t* ba_values,
    int64_t count,
    size_t max_dict_bytes,
    carquet_buffer_t* dict_output,
    uint32_t** indices_out,
    int32_t* num_entries,
    bool* abandoned) {
    if (abandoned) *abandoned = false;
    if (indices_out) *indices_out = NULL;
    if (num_entries) *num_entries = 0;
    if (!indices_out) return CARQUET_ERROR_INVALID_ARGUMENT;
    uint32_t* indices = NULL;
    size_t cap = 0;
    carquet_status_t status = carquet_dictionary_build_capped_reuse(
        type, type_length, fixed_values, ba_values, count, max_dict_bytes,
        dict_output, &indices, &cap, num_entries, abandoned);
    if (status != CARQUET_OK || (abandoned && *abandoned)) {
        carquet_mem_free(indices);
        return status;
    }
    *indices_out = indices;
    return CARQUET_OK;
}

/* Bit width of the indices of a dictionary of `count` entries. */
int carquet_dictionary_index_bit_width(int32_t count) {
    return bit_width_for_count(count > 0 ? (uint32_t)count : 0);
}

/* carquet_dictionary_build_capped, then the whole index stream encoded as one
 * RLE_DICTIONARY data page payload (bit-width byte + RLE/bit-packed runs). */
carquet_status_t carquet_dictionary_encode_capped(
    carquet_physical_type_t type,
    int32_t type_length,
    const void* fixed_values,
    const carquet_byte_array_t* ba_values,
    int64_t count,
    size_t max_dict_bytes,
    carquet_buffer_t* dict_output,
    carquet_buffer_t* indices_output,
    bool* abandoned) {

    if (abandoned) *abandoned = false;
    if (count <= 0) return CARQUET_ERROR_INVALID_ARGUMENT;
    uint32_t* indices = NULL;
    int32_t n = 0;
    bool dropped = false;
    carquet_status_t status = carquet_dictionary_build_capped(
        type, type_length, fixed_values, ba_values, count, max_dict_bytes,
        dict_output, &indices, &n, &dropped);
    if (status != CARQUET_OK) return status;
    if (dropped) {
        if (abandoned) *abandoned = true;
        return CARQUET_OK;
    }
    int bit_width = bit_width_for_count((uint32_t)n);
    status = carquet_buffer_append_byte(indices_output, (uint8_t)bit_width);
    if (status == CARQUET_OK) {
        status = carquet_rle_encode_all(indices, count, bit_width, indices_output);
    }
    carquet_mem_free(indices);
    return status;
}

/* output_count is an int64_t from the caller; on a 32-bit target
 * `output_count * sizeof(uint32_t)` can exceed SIZE_MAX and the converted
 * malloc size wraps to a small buffer that the RLE index decode then
 * overruns. Reject counts whose index array cannot be addressed. */
static inline bool indices_count_fits(int64_t output_count) {
    return output_count >= 0 &&
           (uint64_t)output_count <= (uint64_t)(SIZE_MAX / sizeof(uint32_t));
}

/* ============================================================================
 * Dictionary Decoding
 * ============================================================================
 */

carquet_status_t carquet_dictionary_decode_int32(
    const uint8_t* dict_data,
    size_t dict_size,
    int32_t dict_count,
    const uint8_t* indices_data,
    size_t indices_size,
    int32_t* output,
    int64_t output_count) {

    /* Early validation */
    if (output_count <= 0) {
        return CARQUET_OK;
    }

    if (dict_count <= 0 || dict_data == NULL) {
        return CARQUET_ERROR_DECODE;
    }

    if (dict_size / sizeof(int32_t) < (size_t)dict_count) {  /* no 32-bit wrap */
        return CARQUET_ERROR_DECODE;
    }

    /* Read bit width */
    if (indices_size < 1) {
        return CARQUET_ERROR_DECODE;
    }
    int bit_width = indices_data[0];

    /* Decode RLE indices */
    if (!indices_count_fits(output_count)) {
        return CARQUET_ERROR_DECODE;
    }
    uint32_t* indices = carquet_mem_malloc((size_t)output_count * sizeof(uint32_t));
    if (!indices) {
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }

    int64_t decoded = carquet_rle_decode_all(
        indices_data + 1, indices_size - 1, bit_width, indices, output_count);

    if (decoded < 0 || decoded < output_count) {
        carquet_mem_free(indices);
        return CARQUET_ERROR_DECODE;
    }

    /* Parquet stores dictionary values in little-endian format.
     * On little-endian systems (all x86, all modern ARM), we can cast
     * dict_data directly to int32_t* and use SIMD gather. */
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    /* Big-endian: use scalar path with endian conversion */
    for (int64_t i = 0; i < decoded; i++) {
        if (indices[i] >= (uint32_t)dict_count) {
            carquet_mem_free(indices);
            return CARQUET_ERROR_DECODE;  /* index past the dictionary */
        }
        output[i] = carquet_read_i32_le(dict_data + indices[i] * sizeof(int32_t));
    }
#else
    const int32_t* aligned_dict;
    void* aligned_buf;
    size_t dict_bytes = (size_t)dict_count * sizeof(int32_t);
    ENSURE_DICT_ALIGNED(dict_data, dict_bytes, int32_t, aligned_dict, aligned_buf);
    if (!aligned_dict) {
        carquet_mem_free(indices);
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }
    if (!carquet_dispatch_checked_gather_i32(aligned_dict, dict_count,
                                             indices, decoded, output)) {
        carquet_mem_free(aligned_buf);
        carquet_mem_free(indices);
        return CARQUET_ERROR_DECODE;
    }
    carquet_mem_free(aligned_buf);
#endif

    carquet_mem_free(indices);
    return CARQUET_OK;
}

carquet_status_t carquet_dictionary_decode_int64(
    const uint8_t* dict_data,
    size_t dict_size,
    int32_t dict_count,
    const uint8_t* indices_data,
    size_t indices_size,
    int64_t* output,
    int64_t output_count) {

    /* Early validation */
    if (output_count <= 0) {
        return CARQUET_OK;
    }

    if (dict_count <= 0 || dict_data == NULL) {
        return CARQUET_ERROR_DECODE;
    }

    if (dict_size / sizeof(int64_t) < (size_t)dict_count) {  /* no 32-bit wrap */
        return CARQUET_ERROR_DECODE;
    }

    if (indices_size < 1) {
        return CARQUET_ERROR_DECODE;
    }
    int bit_width = indices_data[0];

    if (!indices_count_fits(output_count)) {
        return CARQUET_ERROR_DECODE;
    }
    uint32_t* indices = carquet_mem_malloc((size_t)output_count * sizeof(uint32_t));
    if (!indices) {
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }

    int64_t decoded = carquet_rle_decode_all(
        indices_data + 1, indices_size - 1, bit_width, indices, output_count);

    if (decoded < 0 || decoded < output_count) {
        carquet_mem_free(indices);
        return CARQUET_ERROR_DECODE;
    }

    /* Parquet stores dictionary values in little-endian format.
     * On little-endian systems, we can cast dict_data directly and use SIMD gather. */
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    /* Big-endian: use scalar path with endian conversion */
    for (int64_t i = 0; i < decoded; i++) {
        if (indices[i] >= (uint32_t)dict_count) {
            carquet_mem_free(indices);
            return CARQUET_ERROR_DECODE;  /* index past the dictionary */
        }
        output[i] = carquet_read_i64_le(dict_data + indices[i] * sizeof(int64_t));
    }
#else
    const int64_t* aligned_dict;
    void* aligned_buf;
    size_t dict_bytes = (size_t)dict_count * sizeof(int64_t);
    ENSURE_DICT_ALIGNED(dict_data, dict_bytes, int64_t, aligned_dict, aligned_buf);
    if (!aligned_dict) {
        carquet_mem_free(indices);
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }
    if (!carquet_dispatch_checked_gather_i64(aligned_dict, dict_count,
                                             indices, decoded, output)) {
        carquet_mem_free(aligned_buf);
        carquet_mem_free(indices);
        return CARQUET_ERROR_DECODE;
    }
    carquet_mem_free(aligned_buf);
#endif

    carquet_mem_free(indices);
    return CARQUET_OK;
}

carquet_status_t carquet_dictionary_decode_float(
    const uint8_t* dict_data,
    size_t dict_size,
    int32_t dict_count,
    const uint8_t* indices_data,
    size_t indices_size,
    float* output,
    int64_t output_count) {

    /* Early validation */
    if (output_count <= 0) {
        return CARQUET_OK;
    }

    if (dict_count <= 0 || dict_data == NULL) {
        return CARQUET_ERROR_DECODE;
    }

    if (dict_size / sizeof(float) < (size_t)dict_count) {  /* no 32-bit wrap */
        return CARQUET_ERROR_DECODE;
    }

    if (indices_size < 1) {
        return CARQUET_ERROR_DECODE;
    }
    int bit_width = indices_data[0];

    if (!indices_count_fits(output_count)) {
        return CARQUET_ERROR_DECODE;
    }
    uint32_t* indices = carquet_mem_malloc((size_t)output_count * sizeof(uint32_t));
    if (!indices) {
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }

    int64_t decoded = carquet_rle_decode_all(
        indices_data + 1, indices_size - 1, bit_width, indices, output_count);

    if (decoded < 0 || decoded < output_count) {
        carquet_mem_free(indices);
        return CARQUET_ERROR_DECODE;
    }

    /* Parquet stores dictionary values in little-endian format.
     * On little-endian systems, we can cast dict_data directly and use SIMD gather. */
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    /* Big-endian: use scalar path with endian conversion */
    for (int64_t i = 0; i < decoded; i++) {
        if (indices[i] >= (uint32_t)dict_count) {
            carquet_mem_free(indices);
            return CARQUET_ERROR_DECODE;  /* index past the dictionary */
        }
        output[i] = carquet_read_f32_le(dict_data + indices[i] * sizeof(float));
    }
#else
    const float* aligned_dict;
    void* aligned_buf;
    size_t dict_bytes = (size_t)dict_count * sizeof(float);
    ENSURE_DICT_ALIGNED(dict_data, dict_bytes, float, aligned_dict, aligned_buf);
    if (!aligned_dict) {
        carquet_mem_free(indices);
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }
    if (!carquet_dispatch_checked_gather_float(aligned_dict, dict_count,
                                               indices, decoded, output)) {
        carquet_mem_free(aligned_buf);
        carquet_mem_free(indices);
        return CARQUET_ERROR_DECODE;
    }
    carquet_mem_free(aligned_buf);
#endif

    carquet_mem_free(indices);
    return CARQUET_OK;
}

carquet_status_t carquet_dictionary_decode_double(
    const uint8_t* dict_data,
    size_t dict_size,
    int32_t dict_count,
    const uint8_t* indices_data,
    size_t indices_size,
    double* output,
    int64_t output_count) {

    /* Early validation */
    if (output_count <= 0) {
        return CARQUET_OK;
    }

    if (dict_count <= 0 || dict_data == NULL) {
        return CARQUET_ERROR_DECODE;
    }

    if (dict_size / sizeof(double) < (size_t)dict_count) {  /* no 32-bit wrap */
        return CARQUET_ERROR_DECODE;
    }

    if (indices_size < 1) {
        return CARQUET_ERROR_DECODE;
    }
    int bit_width = indices_data[0];

    if (!indices_count_fits(output_count)) {
        return CARQUET_ERROR_DECODE;
    }
    uint32_t* indices = carquet_mem_malloc((size_t)output_count * sizeof(uint32_t));
    if (!indices) {
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }

    int64_t decoded = carquet_rle_decode_all(
        indices_data + 1, indices_size - 1, bit_width, indices, output_count);

    if (decoded < 0 || decoded < output_count) {
        carquet_mem_free(indices);
        return CARQUET_ERROR_DECODE;
    }

    /* Parquet stores dictionary values in little-endian format.
     * On little-endian systems, we can cast dict_data directly and use SIMD gather. */
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    /* Big-endian: use scalar path with endian conversion */
    for (int64_t i = 0; i < decoded; i++) {
        if (indices[i] >= (uint32_t)dict_count) {
            carquet_mem_free(indices);
            return CARQUET_ERROR_DECODE;  /* index past the dictionary */
        }
        output[i] = carquet_read_f64_le(dict_data + indices[i] * sizeof(double));
    }
#else
    const double* aligned_dict;
    void* aligned_buf;
    size_t dict_bytes = (size_t)dict_count * sizeof(double);
    ENSURE_DICT_ALIGNED(dict_data, dict_bytes, double, aligned_dict, aligned_buf);
    if (!aligned_dict) {
        carquet_mem_free(indices);
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }
    if (!carquet_dispatch_checked_gather_double(aligned_dict, dict_count,
                                                indices, decoded, output)) {
        carquet_mem_free(aligned_buf);
        carquet_mem_free(indices);
        return CARQUET_ERROR_DECODE;
    }
    carquet_mem_free(aligned_buf);
#endif

    carquet_mem_free(indices);
    return CARQUET_OK;
}

/* Decode a BYTE_ARRAY dictionary page + RLE index stream into an array of
 * carquet_byte_array_t. Each output value points into dict_data (the caller
 * must keep the dictionary buffer alive for as long as the output is used).
 * The dictionary uses PLAIN BYTE_ARRAY layout: dict_count records of a 4-byte
 * little-endian length prefix followed by that many payload bytes. Every
 * length is validated against dict_size and every index against dict_count. */
carquet_status_t carquet_dictionary_decode_byte_array(
    const uint8_t* dict_data,
    size_t dict_size,
    int32_t dict_count,
    const uint8_t* indices_data,
    size_t indices_size,
    carquet_byte_array_t* output,
    int64_t output_count) {

    if (output_count <= 0) {
        return CARQUET_OK;
    }
    if (dict_count <= 0 || dict_data == NULL || output == NULL) {
        return CARQUET_ERROR_DECODE;
    }
    if (indices_size < 1) {
        return CARQUET_ERROR_DECODE;
    }

    /* Build an offset/length table over the length-prefixed dictionary,
     * validating that every entry stays within dict_size. Each entry needs
     * at least its 4-byte length prefix, so dict_count is bounded by
     * dict_size / 4 before anything is allocated from it. */
    if ((size_t)dict_count > dict_size / 4) {
        return CARQUET_ERROR_DECODE;
    }
    typedef struct { const uint8_t* data; int32_t length; } ba_entry_t;
    ba_entry_t* entries =
        carquet_mem_malloc((size_t)dict_count * sizeof(ba_entry_t));
    if (!entries) {
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }

    size_t pos = 0;
    for (int32_t i = 0; i < dict_count; i++) {
        if (pos + 4 > dict_size) {
            carquet_mem_free(entries);
            return CARQUET_ERROR_DECODE;
        }
        uint32_t len = carquet_read_u32_le(dict_data + pos);
        pos += 4;
        /* len bytes must remain; guard against overflow and truncation. */
        if (len > dict_size - pos || len > (uint32_t)INT32_MAX) {
            carquet_mem_free(entries);
            return CARQUET_ERROR_DECODE;
        }
        entries[i].data = dict_data + pos;
        entries[i].length = (int32_t)len;
        pos += len;
    }

    int bit_width = indices_data[0];
    if (!indices_count_fits(output_count)) {
        carquet_mem_free(entries);
        return CARQUET_ERROR_DECODE;
    }
    uint32_t* indices =
        carquet_mem_malloc((size_t)output_count * sizeof(uint32_t));
    if (!indices) {
        carquet_mem_free(entries);
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }

    int64_t decoded = carquet_rle_decode_all(
        indices_data + 1, indices_size - 1, bit_width, indices, output_count);
    if (decoded < 0 || decoded < output_count) {
        carquet_mem_free(indices);
        carquet_mem_free(entries);
        return CARQUET_ERROR_DECODE;
    }

    for (int64_t i = 0; i < output_count; i++) {
        uint32_t idx = indices[i];
        if (idx >= (uint32_t)dict_count) {
            carquet_mem_free(indices);
            carquet_mem_free(entries);
            return CARQUET_ERROR_DECODE;
        }
        /* Cast away const: output is a view into the caller's dictionary. */
        output[i].data = (uint8_t*)entries[idx].data;
        output[i].length = entries[idx].length;
    }

    carquet_mem_free(indices);
    carquet_mem_free(entries);
    return CARQUET_OK;
}

/* Decode a FIXED_LEN_BYTE_ARRAY dictionary page + RLE index stream into a
 * contiguous output buffer of output_count * type_length bytes (PLAIN FLBA
 * layout). The dictionary is dict_count fixed-width values concatenated. */
carquet_status_t carquet_dictionary_decode_fixed_len_byte_array(
    const uint8_t* dict_data,
    size_t dict_size,
    int32_t dict_count,
    int32_t type_length,
    const uint8_t* indices_data,
    size_t indices_size,
    uint8_t* output,
    int64_t output_count) {

    if (output_count <= 0) {
        return CARQUET_OK;
    }
    if (dict_count <= 0 || dict_data == NULL || output == NULL) {
        return CARQUET_ERROR_DECODE;
    }
    if (type_length <= 0) {
        return CARQUET_ERROR_INVALID_ARGUMENT;
    }
    if (indices_size < 1) {
        return CARQUET_ERROR_DECODE;
    }

    size_t tl = (size_t)type_length;
    /* dict_size must hold dict_count fixed-width values (overflow-safe). */
    if ((size_t)dict_count > dict_size / tl) {
        return CARQUET_ERROR_DECODE;
    }

    int bit_width = indices_data[0];
    if (!indices_count_fits(output_count)) {
        return CARQUET_ERROR_DECODE;
    }
    uint32_t* indices =
        carquet_mem_malloc((size_t)output_count * sizeof(uint32_t));
    if (!indices) {
        return CARQUET_ERROR_OUT_OF_MEMORY;
    }

    int64_t decoded = carquet_rle_decode_all(
        indices_data + 1, indices_size - 1, bit_width, indices, output_count);
    if (decoded < 0 || decoded < output_count) {
        carquet_mem_free(indices);
        return CARQUET_ERROR_DECODE;
    }

    for (int64_t i = 0; i < output_count; i++) {
        uint32_t idx = indices[i];
        if (idx >= (uint32_t)dict_count) {
            carquet_mem_free(indices);
            return CARQUET_ERROR_DECODE;
        }
        memcpy(output + (size_t)i * tl, dict_data + (size_t)idx * tl, tl);
    }

    carquet_mem_free(indices);
    return CARQUET_OK;
}

/**
 * @file snappy.c
 * @brief C Snappy compression/decompression
 *
 * Based on Google's Snappy (BSD-3-Clause license).
 * C implementation of the Snappy format with NEON/SSSE3 SIMD support for
 * pattern extension in overlapping copies. Uses a fixed 16K hash table
 * (upstream uses adaptive 16K-32K); compressed output may differ byte-for-byte
 * from upstream but always decompresses to the same result.
 *
 * Reference: https://github.com/google/snappy/blob/main/format_description.txt
 *
 * Copyright 2005 Google Inc. All Rights Reserved.
 * Copyright 2024 carquet contributors.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *   * Redistributions of source code must retain the above copyright notice.
 *   * Redistributions in binary form must reproduce the above copyright notice
 *     in the documentation and/or other materials provided with the distribution.
 *   * Neither the name of Google Inc. nor the names of its contributors may be
 *     used to endorse or promote products derived from this software without
 *     specific prior written permission.
 */

#include <carquet/error.h>
#include "snappy.h"
#include "core/endian.h"
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define SNAPPY_HAVE_NEON 1
#else
#define SNAPPY_HAVE_NEON 0
#endif

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define SNAPPY_HAVE_SSE2 1
#else
#define SNAPPY_HAVE_SSE2 0
#endif

#if defined(__SSSE3__) || defined(__AVX__) || defined(__AVX2__)
#include <tmmintrin.h>
#define SNAPPY_HAVE_SSSE3 1
#else
#define SNAPPY_HAVE_SSSE3 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER))
#define SNAPPY_HAVE_RUNTIME_AVX2 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define SNAPPY_AVX2_TARGET
#else
#include <cpuid.h>
#define SNAPPY_AVX2_TARGET __attribute__((target("avx2,bmi2,ssse3")))
#endif
#else
#define SNAPPY_HAVE_RUNTIME_AVX2 0
#endif

#if SNAPPY_HAVE_RUNTIME_AVX2 && defined(CARQUET_ENABLE_AVX512) && !defined(_MSC_VER)
#define SNAPPY_HAVE_RUNTIME_AVX512 1
#define SNAPPY_AVX512_TARGET __attribute__((target("avx512f,avx2,bmi2,ssse3")))
#else
#define SNAPPY_HAVE_RUNTIME_AVX512 0
#endif

#if SNAPPY_HAVE_SSSE3 || SNAPPY_HAVE_NEON
#define SNAPPY_HAVE_VECTOR_SHUFFLE 1
#else
#define SNAPPY_HAVE_VECTOR_SHUFFLE 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SNAPPY_PREDICT_TRUE(x)  __builtin_expect(!!(x), 1)
#define SNAPPY_PREDICT_FALSE(x) __builtin_expect(!!(x), 0)
#define SNAPPY_PREFETCH(addr)   __builtin_prefetch((addr), 0, 1)
#define SNAPPY_CTZ64(x)         __builtin_ctzll(x)
#define SNAPPY_CLZ32(x)         __builtin_clz(x)
#elif defined(_MSC_VER)
#include <intrin.h>
#define SNAPPY_PREDICT_TRUE(x)  (x)
#define SNAPPY_PREDICT_FALSE(x) (x)
#define SNAPPY_PREFETCH(addr)   ((void)0)
static inline int snappy_ctz64(uint64_t x) {
    unsigned long idx;
#if defined(_M_X64) || defined(_M_ARM64)
    _BitScanForward64(&idx, x); return (int)idx;
#else
    /* _BitScanForward64 only exists on 64-bit targets: scan each half */
    if (_BitScanForward(&idx, (unsigned long)x)) return (int)idx;
    _BitScanForward(&idx, (unsigned long)(x >> 32)); return 32 + (int)idx;
#endif
}
#define SNAPPY_CTZ64(x) snappy_ctz64(x)
static inline int snappy_clz32(uint32_t x) {
    unsigned long idx; _BitScanReverse(&idx, x); return 31 - (int)idx;
}
#define SNAPPY_CLZ32(x) snappy_clz32(x)
#else
#define SNAPPY_PREDICT_TRUE(x)  (x)
#define SNAPPY_PREDICT_FALSE(x) (x)
#define SNAPPY_PREFETCH(addr)   ((void)0)
#define SNAPPY_CTZ64(x)         snappy_ctz64_fallback(x)
#define SNAPPY_CLZ32(x)         snappy_clz32_fallback(x)
static inline int snappy_ctz64_fallback(uint64_t x) {
    int n = 0; while (!(x & 1)) { x >>= 1; n++; } return n;
}
static inline int snappy_clz32_fallback(uint32_t x) {
    int n = 0; while (!(x & 0x80000000u)) { x <<= 1; n++; } return n;
}
#endif

/* Tag types */
#define SNAPPY_LITERAL   0
#define SNAPPY_COPY_1    1
#define SNAPPY_COPY_2    2
#define SNAPPY_COPY_4    3

/* Compression constants */
#define SNAPPY_HASH_LOG  14
#define SNAPPY_HASH_SIZE (1 << SNAPPY_HASH_LOG)
#define SNAPPY_MAX_OFFSET 65535
#define SNAPPY_BLOCK_SIZE (1 << 16)

/* Slop bytes for unconditional copies in decompression */
#define SNAPPY_SLOP_BYTES 64

/* Forward declaration */
size_t carquet_snappy_compress_bound(size_t src_size);

/* ============================================================================
 * Unaligned load/store helpers
 * ============================================================================ */

static inline uint32_t load32(const void* p) {
    uint32_t v; memcpy(&v, p, 4); return v;
}

static inline uint64_t load64(const void* p) {
    uint64_t v; memcpy(&v, p, 8); return v;
}

static inline void store32(void* p, uint32_t v) {
    memcpy(p, &v, 4);
}

static inline void copy64(const void* src, void* dst) {
    uint64_t v; memcpy(&v, src, 8); memcpy(dst, &v, 8);
}

static inline void copy128(const void* src, void* dst) {
#if SNAPPY_HAVE_SSE2
    _mm_storeu_si128((__m128i*)dst, _mm_loadu_si128((const __m128i*)src));
#elif SNAPPY_HAVE_NEON
    vst1q_u8((uint8_t*)dst, vld1q_u8((const uint8_t*)src));
#else
    uint64_t lo, hi;
    memcpy(&lo, src, 8);
    memcpy(&hi, (const char*)src + 8, 8);
    memcpy(dst, &lo, 8);
    memcpy((char*)dst + 8, &hi, 8);
#endif
}

static inline uint32_t snappy_extract_low_bytes(uint32_t data, uint32_t n) {
#if defined(__BMI2__)
    return _bzhi_u32(data, n * 8u);
#else
    /* n is in {0, 1, 2}: shifts are 16, 8, 0 -> masks 0, 0xFF, 0xFFFF. */
    return data & (0xFFFFu >> ((2u - n) * 8u));
#endif
}

/* ============================================================================
 * kFastTagTable — Branchless tag decode table (for LITERAL <= 60, COPY_1/2)
 *   0:          slow path (long literal > 60B or COPY_4)
 *   low byte:   token output length (1..64)
 *   high byte:  offset_hi >> 8 (0..7 for COPY_1, 0 for COPY_2, 1 for LITERAL
 *               so literal's dummy copy_offset is 256 >= 16).
 * ============================================================================ */
static const uint16_t kFastTagTable[256] = {
    0x0101, 0x0004, 0x0001, 0x0000, 0x0102, 0x0005, 0x0002, 0x0000,
    0x0103, 0x0006, 0x0003, 0x0000, 0x0104, 0x0007, 0x0004, 0x0000,
    0x0105, 0x0008, 0x0005, 0x0000, 0x0106, 0x0009, 0x0006, 0x0000,
    0x0107, 0x000A, 0x0007, 0x0000, 0x0108, 0x000B, 0x0008, 0x0000,
    0x0109, 0x0104, 0x0009, 0x0000, 0x010A, 0x0105, 0x000A, 0x0000,
    0x010B, 0x0106, 0x000B, 0x0000, 0x010C, 0x0107, 0x000C, 0x0000,
    0x010D, 0x0108, 0x000D, 0x0000, 0x010E, 0x0109, 0x000E, 0x0000,
    0x010F, 0x010A, 0x000F, 0x0000, 0x0110, 0x010B, 0x0010, 0x0000,
    0x0111, 0x0204, 0x0011, 0x0000, 0x0112, 0x0205, 0x0012, 0x0000,
    0x0113, 0x0206, 0x0013, 0x0000, 0x0114, 0x0207, 0x0014, 0x0000,
    0x0115, 0x0208, 0x0015, 0x0000, 0x0116, 0x0209, 0x0016, 0x0000,
    0x0117, 0x020A, 0x0017, 0x0000, 0x0118, 0x020B, 0x0018, 0x0000,
    0x0119, 0x0304, 0x0019, 0x0000, 0x011A, 0x0305, 0x001A, 0x0000,
    0x011B, 0x0306, 0x001B, 0x0000, 0x011C, 0x0307, 0x001C, 0x0000,
    0x011D, 0x0308, 0x001D, 0x0000, 0x011E, 0x0309, 0x001E, 0x0000,
    0x011F, 0x030A, 0x001F, 0x0000, 0x0120, 0x030B, 0x0020, 0x0000,
    0x0121, 0x0404, 0x0021, 0x0000, 0x0122, 0x0405, 0x0022, 0x0000,
    0x0123, 0x0406, 0x0023, 0x0000, 0x0124, 0x0407, 0x0024, 0x0000,
    0x0125, 0x0408, 0x0025, 0x0000, 0x0126, 0x0409, 0x0026, 0x0000,
    0x0127, 0x040A, 0x0027, 0x0000, 0x0128, 0x040B, 0x0028, 0x0000,
    0x0129, 0x0504, 0x0029, 0x0000, 0x012A, 0x0505, 0x002A, 0x0000,
    0x012B, 0x0506, 0x002B, 0x0000, 0x012C, 0x0507, 0x002C, 0x0000,
    0x012D, 0x0508, 0x002D, 0x0000, 0x012E, 0x0509, 0x002E, 0x0000,
    0x012F, 0x050A, 0x002F, 0x0000, 0x0130, 0x050B, 0x0030, 0x0000,
    0x0131, 0x0604, 0x0031, 0x0000, 0x0132, 0x0605, 0x0032, 0x0000,
    0x0133, 0x0606, 0x0033, 0x0000, 0x0134, 0x0607, 0x0034, 0x0000,
    0x0135, 0x0608, 0x0035, 0x0000, 0x0136, 0x0609, 0x0036, 0x0000,
    0x0137, 0x060A, 0x0037, 0x0000, 0x0138, 0x060B, 0x0038, 0x0000,
    0x0139, 0x0704, 0x0039, 0x0000, 0x013A, 0x0705, 0x003A, 0x0000,
    0x013B, 0x0706, 0x003B, 0x0000, 0x013C, 0x0707, 0x003C, 0x0000,
    0x0000, 0x0708, 0x003D, 0x0000, 0x0000, 0x0709, 0x003E, 0x0000,
    0x0000, 0x070A, 0x003F, 0x0000, 0x0000, 0x070B, 0x0040, 0x0000,
};

/* ============================================================================
 * Varint Encoding/Decoding
 * ============================================================================ */

/**
 * Read a varint-encoded uint32. Matches upstream Google Snappy's
 * Varint::Parse32WithLimit: at most 5 bytes, and the 5th byte must
 * have value < 16 (i.e. contributes at most 4 bits at position 28,
 * keeping the result within uint32 range).
 */
static size_t snappy_read_varint(const uint8_t* p, const uint8_t* end, uint32_t* value) {
    uint32_t result = 0;
    const uint8_t* start = p;

    if (p >= end) return 0;
    uint8_t b = *p++; result = b & 0x7F;           if (b < 128) goto done;
    if (p >= end) return 0;
    b = *p++; result |= (uint32_t)(b & 0x7F) << 7; if (b < 128) goto done;
    if (p >= end) return 0;
    b = *p++; result |= (uint32_t)(b & 0x7F) << 14; if (b < 128) goto done;
    if (p >= end) return 0;
    b = *p++; result |= (uint32_t)(b & 0x7F) << 21; if (b < 128) goto done;
    if (p >= end) return 0;
    b = *p++; result |= (uint32_t)(b & 0x7F) << 28; if (b < 16) goto done;
    return 0; /* Overflow: 5th byte >= 16 would exceed uint32 */

done:
    *value = result;
    return (size_t)(p - start);
}

static size_t snappy_write_varint(uint8_t* p, uint32_t value) {
    uint8_t* start = p;
    while (value >= 0x80) {
        *p++ = (uint8_t)(value | 0x80);
        value >>= 7;
    }
    *p++ = (uint8_t)value;
    return (size_t)(p - start);
}

/* ============================================================================
 * SIMD Pattern Extension for Decompression
 *
 * Precomputed shuffle masks eliminate runtime modulo operations.
 * pattern_size ranges from 1..15 (the < 16 branch of incremental_copy).
 * Two tables: offset-0 masks (for initial load) and offset-16 masks (reshuffle).
 * ============================================================================ */

/* masks_offset0[ps][i] = i % ps, for ps = 1..15 */
static const uint8_t snappy_masks_offset0[16][16] = {
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, /* ps=0 (unused) */
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, /* ps=1 */
    {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1}, /* ps=2 */
    {0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0}, /* ps=3 */
    {0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3}, /* ps=4 */
    {0,1,2,3,4,0,1,2,3,4,0,1,2,3,4,0}, /* ps=5 */
    {0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3}, /* ps=6 */
    {0,1,2,3,4,5,6,0,1,2,3,4,5,6,0,1}, /* ps=7 */
    {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7}, /* ps=8 */
    {0,1,2,3,4,5,6,7,8,0,1,2,3,4,5,6}, /* ps=9 */
    {0,1,2,3,4,5,6,7,8,9,0,1,2,3,4,5}, /* ps=10 */
    {0,1,2,3,4,5,6,7,8,9,10,0,1,2,3,4}, /* ps=11 */
    {0,1,2,3,4,5,6,7,8,9,10,11,0,1,2,3}, /* ps=12 */
    {0,1,2,3,4,5,6,7,8,9,10,11,12,0,1,2}, /* ps=13 */
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,0,1}, /* ps=14 */
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,0}, /* ps=15 */
};

/* masks_offset16[ps][i] = (16 + i) % ps, for ps = 1..15 */
static const uint8_t snappy_masks_offset16[16][16] = {
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, /* ps=0 (unused) */
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, /* ps=1 */
    {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1}, /* ps=2 */
    {1,2,0,1,2,0,1,2,0,1,2,0,1,2,0,1}, /* ps=3 */
    {0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3}, /* ps=4 */
    {1,2,3,4,0,1,2,3,4,0,1,2,3,4,0,1}, /* ps=5 */
    {4,5,0,1,2,3,4,5,0,1,2,3,4,5,0,1}, /* ps=6 */
    {2,3,4,5,6,0,1,2,3,4,5,6,0,1,2,3}, /* ps=7 */
    {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7}, /* ps=8 */
    {7,8,0,1,2,3,4,5,6,7,8,0,1,2,3,4}, /* ps=9 */
    {6,7,8,9,0,1,2,3,4,5,6,7,8,9,0,1}, /* ps=10 */
    {5,6,7,8,9,10,0,1,2,3,4,5,6,7,8,9}, /* ps=11 */
    {4,5,6,7,8,9,10,11,0,1,2,3,4,5,6,7}, /* ps=12 */
    {3,4,5,6,7,8,9,10,11,12,0,1,2,3,4,5}, /* ps=13 */
    {2,3,4,5,6,7,8,9,10,11,12,13,0,1,2,3}, /* ps=14 */
    {1,2,3,4,5,6,7,8,9,10,11,12,13,14,0,1}, /* ps=15 */
};

#if SNAPPY_HAVE_NEON

/* When the pattern length divides 16, one vector repeats across the
 * fast loop's entire 64-byte output margin without reshuffling. */
static inline void neon_store_pattern64(uint8_t* op, uint8x16_t pat) {
    vst1q_u8(op, pat);
    vst1q_u8(op + 16, pat);
    vst1q_u8(op + 32, pat);
    vst1q_u8(op + 48, pat);
}

static inline uint8x16_t neon_load_pattern(const uint8_t* src, int pattern_size) {
    uint8x16_t gen_mask = vld1q_u8(snappy_masks_offset0[pattern_size]);
    uint8x16_t raw = vld1q_u8(src);
    return vqtbl1q_u8(raw, gen_mask);
}

static inline uint8x16_t neon_reshuffle_mask(int pattern_size) {
    return vld1q_u8(snappy_masks_offset16[pattern_size]);
}

#elif SNAPPY_HAVE_SSSE3

static inline __m128i ssse3_load_pattern(const uint8_t* src, int pattern_size) {
    __m128i gen_mask = _mm_loadu_si128((const __m128i*)snappy_masks_offset0[pattern_size]);
    __m128i raw = _mm_loadu_si128((const __m128i*)src);
    return _mm_shuffle_epi8(raw, gen_mask);
}

static inline __m128i ssse3_reshuffle_mask(int pattern_size) {
    return _mm_loadu_si128((const __m128i*)snappy_masks_offset16[pattern_size]);
}

#endif

/* ============================================================================
 * IncrementalCopy — Overlapping copy for match expansion
 * ============================================================================ */

static inline uint8_t* incremental_copy_slow(const uint8_t* src, uint8_t* op,
                                              uint8_t* const op_limit) {
    while (op < op_limit) *op++ = *src++;
    return op_limit;
}

static inline uint8_t* incremental_copy(const uint8_t* src, uint8_t* op,
                                         uint8_t* const op_limit,
                                         uint8_t* const buf_limit) {
    size_t pattern_size = (size_t)(op - src);

    /* The pattern_size >= big_pattern block below extends the match with 16-byte
     * copy128 reads from `src`, so it is only correct once at least 16 valid
     * pattern bytes precede `op` — i.e. big_pattern must be 16 on every build.
     * With big_pattern == 8, pattern_size in [8,15] reaches copy128 and reads
     * 16 - pattern_size bytes past `op` (uninitialised output), corrupting the
     * result. Those sizes are instead served safely by the scalar doubling/
     * 8-byte-copy path, which the SIMD build already exercises via its own 16. */
    const int big_pattern = 16;

    if (pattern_size < (size_t)big_pattern) {
#if SNAPPY_HAVE_VECTOR_SHUFFLE
        if (SNAPPY_PREDICT_TRUE((size_t)(buf_limit - op_limit) >= 15)) {
#if SNAPPY_HAVE_NEON
            uint8x16_t pattern = neon_load_pattern(src, (int)pattern_size);
            uint8x16_t reshuffle = neon_reshuffle_mask((int)pattern_size);
            vst1q_u8(op, pattern);
            if (op + 16 < op_limit) {
                pattern = vqtbl1q_u8(pattern, reshuffle);
                vst1q_u8(op + 16, pattern);
            }
            if (op + 32 < op_limit) {
                pattern = vqtbl1q_u8(pattern, reshuffle);
                vst1q_u8(op + 32, pattern);
            }
            if (op + 48 < op_limit) {
                pattern = vqtbl1q_u8(pattern, reshuffle);
                vst1q_u8(op + 48, pattern);
            }
#else
            __m128i pattern = ssse3_load_pattern(src, (int)pattern_size);
            __m128i reshuffle = ssse3_reshuffle_mask((int)pattern_size);
            _mm_storeu_si128((__m128i*)op, pattern);
            if (op + 16 < op_limit) {
                pattern = _mm_shuffle_epi8(pattern, reshuffle);
                _mm_storeu_si128((__m128i*)(op + 16), pattern);
            }
            if (op + 32 < op_limit) {
                pattern = _mm_shuffle_epi8(pattern, reshuffle);
                _mm_storeu_si128((__m128i*)(op + 32), pattern);
            }
            if (op + 48 < op_limit) {
                pattern = _mm_shuffle_epi8(pattern, reshuffle);
                _mm_storeu_si128((__m128i*)(op + 48), pattern);
            }
#endif
            return op_limit;
        }
        return incremental_copy_slow(src, op, op_limit);
#else  /* !SNAPPY_HAVE_VECTOR_SHUFFLE */
        /* Non-SIMD: expand pattern to at least 8 bytes by doubling */
        if (SNAPPY_PREDICT_TRUE((size_t)(buf_limit - op) >= 11)) {
            while (pattern_size < 8) {
                copy64(src, op);
                op += pattern_size;
                pattern_size *= 2;
            }
            if (SNAPPY_PREDICT_TRUE(op >= op_limit)) return op_limit;
            /* Pattern is now 8 bytes wide — use 8-byte block copies.
               We must NOT fall through to copy128 since only 8 bytes of the
               pattern are valid; a 16-byte read would pick up garbage. */
            src = op - pattern_size;
            while ((size_t)(op_limit - op) >= 8 && (size_t)(buf_limit - op) >= 8) {
                copy64(src, op);
                src += 8;
                op += 8;
            }
            if (op >= op_limit) return op_limit;
            return incremental_copy_slow(src, op, op_limit);
        } else {
            return incremental_copy_slow(src, op, op_limit);
        }
#endif
    }

    /* pattern_size >= big_pattern (>= 16 with SIMD): simple block copies */
    if (SNAPPY_PREDICT_TRUE((size_t)(buf_limit - op_limit) >= 15)) {
        copy128(src, op);
        if (op + 16 < op_limit) copy128(src + 16, op + 16);
        if (op + 32 < op_limit) copy128(src + 32, op + 32);
        if (op + 48 < op_limit) copy128(src + 48, op + 48);
        return op_limit;
    }

    /* Near end of buffer: 16-byte copies until we run out of slop */
    while ((size_t)(buf_limit - op) > 16) {
        copy128(src, op);
        op += 16;
        src += 16;
    }
    if (op >= op_limit) return op_limit;

    if (SNAPPY_PREDICT_FALSE((size_t)(buf_limit - op) >= 8)) {
        copy64(src, op);
        src += 8;
        op += 8;
    }
    return incremental_copy_slow(src, op, op_limit);
}

/* ============================================================================
 * Snappy Decompression
 * ============================================================================ */

const char* carquet_snappy_reason_string(carquet_snappy_reason_t reason) {
    switch (reason) {
        case CARQUET_SNAPPY_OK:
            return "ok";
        case CARQUET_SNAPPY_ERR_LENGTH_VARINT:
            return "malformed uncompressed-length varint";
        case CARQUET_SNAPPY_ERR_OUTPUT_TOO_SMALL:
            return "declared uncompressed length exceeds output capacity";
        case CARQUET_SNAPPY_ERR_LITERAL_LEN_TRUNC:
            return "long-literal length bytes run past end of input";
        case CARQUET_SNAPPY_ERR_LITERAL_INPUT:
            return "literal runs past end of input";
        case CARQUET_SNAPPY_ERR_LITERAL_OUTPUT:
            return "literal runs past end of output";
        case CARQUET_SNAPPY_ERR_COPY1_TRUNC:
            return "COPY_1 trailer byte missing";
        case CARQUET_SNAPPY_ERR_COPY2_TRUNC:
            return "COPY_2 trailer bytes missing";
        case CARQUET_SNAPPY_ERR_COPY4_TRUNC:
            return "COPY_4 trailer bytes missing";
        case CARQUET_SNAPPY_ERR_COPY_OFFSET_ZERO:
            return "copy offset is zero";
        case CARQUET_SNAPPY_ERR_COPY_OFFSET_RANGE:
            return "copy offset points before start of output";
        case CARQUET_SNAPPY_ERR_COPY_OUTPUT:
            return "copy runs past end of output";
        case CARQUET_SNAPPY_ERR_SHORT_OUTPUT:
            return "input exhausted before the declared uncompressed length";
        case CARQUET_SNAPPY_ERR_TRAILING_INPUT:
            return "output complete but input bytes remain";
        default:
            return "unknown";
    }
}

const char* carquet_snappy_diag_format(const carquet_snappy_diag_t* diag,
                                       char* buf, size_t buf_size) {
    if (!buf || buf_size == 0) return buf;
    if (!diag) {
        snprintf(buf, buf_size, "no snappy diagnostic");
        return buf;
    }
    /* Kept compact on purpose: callers embed this in a carquet_error_t message,
     * which is capped at CARQUET_ERROR_MESSAGE_MAX (256) bytes including their
     * own prefix. %llu, not %zu — the MinGW/msvcrt printf has no z modifier. */
    snprintf(buf, buf_size,
             "snappy[%d]: %s [src=%llu dst=%llu declared=%llu tag=%d op=%llu]",
             (int)diag->reason, carquet_snappy_reason_string(diag->reason),
             (unsigned long long)diag->input_pos,
             (unsigned long long)diag->output_pos,
             (unsigned long long)diag->declared_length,
             diag->tag, (unsigned long long)diag->operand);
    return buf;
}

/* Record the failing check and bail out of the decode loop. */
#define SNAPPY_FAIL(reason_code, operand_value)                       \
    do {                                                              \
        if (diag) {                                                   \
            diag->reason = (reason_code);                             \
            diag->input_pos = (size_t)(tag_start - src);              \
            diag->output_pos = (size_t)(op - dst);                    \
            diag->declared_length = uncompressed_len;                 \
            diag->tag = (int)tag;                                     \
            diag->operand = (uint64_t)(operand_value);                \
        }                                                             \
        return CARQUET_ERROR_INVALID_COMPRESSED_DATA;                 \
    } while (0)

/* ============================================================================
 * x86-64 runtime-dispatched AVX2 / AVX-512 fast decompression loops
 *
 * Portable x86-64 builds (CARQUET_NATIVE_ARCH=OFF, MSVC default) compile
 * snappy.c without -mavx2/-mbmi2. Checking CPUID once at runtime lets those
 * builds use wide copies and BMI2 bzhi without raising the baseline ISA.
 * ============================================================================ */

#if SNAPPY_HAVE_RUNTIME_AVX2 && CARQUET_LITTLE_ENDIAN

enum { SNAPPY_BASELINE = 1, SNAPPY_AVX2, SNAPPY_AVX512 };

static int snappy_detect_isa(void) {
    unsigned ecx1 = 0, ebx7 = 0;
    /* SSSE3, OSXSAVE, AVX. Check OSXSAVE before executing XGETBV. */
    const unsigned required = (1u << 9) | (1u << 27) | (1u << 28);
#if defined(_MSC_VER) && !defined(__clang__)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return SNAPPY_BASELINE;
    __cpuid(info, 1);
    ecx1 = (unsigned)info[2];
    if ((ecx1 & required) != required) return SNAPPY_BASELINE;
    uint64_t xcr0 = (uint64_t)_xgetbv(0);
    if ((xcr0 & 0x6u) != 0x6u) return SNAPPY_BASELINE;
    __cpuidex(info, 7, 0);
    ebx7 = (unsigned)info[1];
#else
    unsigned eax = 0, ebx = 0, edx = 0, ecx7 = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx1, &edx) || eax < 7) return SNAPPY_BASELINE;
    if (!__get_cpuid(1, &eax, &ebx, &ecx1, &edx)) return SNAPPY_BASELINE;
    if ((ecx1 & required) != required) return SNAPPY_BASELINE;
    uint32_t xlo, xhi;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    uint64_t xcr0 = ((uint64_t)xhi << 32) | xlo;
    if ((xcr0 & 0x6u) != 0x6u) return SNAPPY_BASELINE;
    if (!__get_cpuid_count(7, 0, &eax, &ebx7, &ecx7, &edx)) return SNAPPY_BASELINE;
#endif
    /* Both loops require AVX2 and BMI2, plus SSSE3 checked above. */
    if (!(ebx7 & (1u << 5)) || !(ebx7 & (1u << 8))) return SNAPPY_BASELINE;
#if SNAPPY_HAVE_RUNTIME_AVX512
    /* XCR0 must also enable opmask, ZMM_Hi256 and Hi16_ZMM. */
    if ((ebx7 & (1u << 16)) && (xcr0 & 0xE0u) == 0xE0u) return SNAPPY_AVX512;
#endif
    return SNAPPY_AVX2;
}

static int snappy_isa(void) {
#if defined(_MSC_VER) && !defined(__clang__)
    static volatile long state;
    int s = (int)_InterlockedCompareExchange(&state, 0, 0);
    if (!s) {
        s = snappy_detect_isa();
        _InterlockedExchange(&state, (long)s);
    }
#else
    static int state;
    int s = __atomic_load_n(&state, __ATOMIC_RELAXED);
    if (!s) {
        s = snappy_detect_isa();
        __atomic_store_n(&state, s, __ATOMIC_RELAXED);
    }
#endif
    return s;
}

SNAPPY_AVX2_TARGET
static inline void snappy_copy64_avx2(uint8_t* op, const uint8_t* src) {
    /* Load both halves first since the extra bytes may overlap. */
    __m256i lo = _mm256_loadu_si256((const __m256i*)src);
    __m256i hi = _mm256_loadu_si256((const __m256i*)(src + 32));
    _mm256_storeu_si256((__m256i*)op, lo);
    _mm256_storeu_si256((__m256i*)(op + 32), hi);
}

#if SNAPPY_HAVE_RUNTIME_AVX512
SNAPPY_AVX512_TARGET
static inline void snappy_copy64_avx512(uint8_t* op, const uint8_t* src) {
    _mm512_storeu_si512(op, _mm512_loadu_si512(src));
}
#endif

/* Inline the loop into each ISA-specific wrapper so the choice of copy
 * instruction is constant throughout a page. */
SNAPPY_AVX2_TARGET
#if defined(_MSC_VER)
static __forceinline
#else
static inline __attribute__((always_inline))
#endif
void snappy_decompress_fast_x86(
    const uint8_t** ip_io,
    const uint8_t* ip_fast_limit,
    uint8_t* dst,
    uint8_t** op_io,
    uint8_t* op_fast_limit,
    void (*copy_bytes)(uint8_t*, const uint8_t*)) {

    const uint8_t* ip = *ip_io;
    ptrdiff_t produced = *op_io - dst;
    const ptrdiff_t limit = op_fast_limit - dst;
    size_t tag = *ip++;

    /* The caller reserves two copies' worth of space. Keep ip just past
     * the tag and commit each token separately so the safe loop can retry
     * either one, including a bad offset on the second token. */
    do {
        for (int i = 0; i < 2; ++i) {
            uint32_t entry = kFastTagTable[tag];
            if (SNAPPY_PREDICT_FALSE(entry == 0)) goto done;

            /* Load both candidates before selecting the next tag. On GCC,
             * isolate the three uses of the same condition so it emits
             * independent conditional moves instead of a branch per tag. */
            size_t type = tag & 3u;
            size_t literal_len = (tag >> 2) + 1;
#if defined(__GNUC__) && !defined(_MSC_VER)
            size_t copy_tag = ip[type];
            size_t literal_tag = ip[literal_len];
            __asm__("" : : "r"(copy_tag), "r"(literal_tag));
#else
            const volatile uint8_t* lookahead = ip;
            size_t copy_tag = lookahead[type];
            size_t literal_tag = lookahead[literal_len];
#endif
            size_t next_tag = type ? copy_tag : literal_tag;
#if defined(__GNUC__) && !defined(__clang__)
            __asm__("" : "+r"(type));
#endif
            const uint8_t* next_ip = type ? ip + type + 1 : ip + literal_len + 1;
#if defined(__GNUC__) && !defined(__clang__)
            __asm__("" : "+r"(type));
#endif

            size_t trailer = _bzhi_u32(load32(ip), (unsigned)type * 8u);
            size_t copy_offset = (entry & 0xFF00u) | trailer;
            /* Only early literals can legitimately underflow here (their
             * dummy offset is 256). Check zero in the small-offset path. */
            ptrdiff_t pos = produced - (ptrdiff_t)copy_offset;
            if (SNAPPY_PREDICT_FALSE(pos < 0) && type != SNAPPY_LITERAL) goto done;

            uint32_t len = entry & 0xFFu;
            uint8_t* op = dst + produced;
            const uint8_t* copy_src = type ? dst + pos : ip;
            if (SNAPPY_PREDICT_TRUE(copy_offset >= len)) {
                copy_bytes(op, copy_src);
            } else if (copy_offset <= 2 || copy_offset == 8) {
                if (copy_offset == 0) goto done;
                /* Repeated INT64 values often give an eight-byte period.
                 * Broadcast the pattern once and use the same 64-byte
                 * output slop as the non-overlapping path above. */
                __m256i pat;
                if (copy_offset == 8) {
                    int64_t word;
                    memcpy(&word, copy_src, sizeof(word));
                    pat = _mm256_set1_epi64x(word);
                } else if (copy_offset == 1) {
                    pat = _mm256_set1_epi8((char)*copy_src);
                } else {
                    int16_t word;
                    memcpy(&word, copy_src, sizeof(word));
                    pat = _mm256_set1_epi16(word);
                }
                _mm256_storeu_si256((__m256i*)op, pat);
                _mm256_storeu_si256((__m256i*)(op + 32), pat);
            } else if (copy_offset >= 16) {
                copy128(copy_src, op);
                copy128(copy_src + 16, op + 16);
                copy128(copy_src + 32, op + 32);
                copy128(copy_src + 48, op + 48);
            } else {
                __m128i mask = _mm_loadu_si128((const __m128i*)snappy_masks_offset0[copy_offset]);
                __m128i raw  = _mm_loadu_si128((const __m128i*)copy_src);
                __m128i pat  = _mm_shuffle_epi8(raw, mask);
                _mm_storeu_si128((__m128i*)(op + 0), pat);
                if (len > 16) {
                    __m128i shuf = _mm_loadu_si128((const __m128i*)snappy_masks_offset16[copy_offset]);
                    pat = _mm_shuffle_epi8(pat, shuf);
                    _mm_storeu_si128((__m128i*)(op + 16), pat);
                    if (len > 32) {
                        pat = _mm_shuffle_epi8(pat, shuf);
                        _mm_storeu_si128((__m128i*)(op + 32), pat);
                        pat = _mm_shuffle_epi8(pat, shuf);
                        _mm_storeu_si128((__m128i*)(op + 48), pat);
                    }
                }
            }

            produced += len;
            ip = next_ip;
            tag = next_tag;
        }
    } while (ip < ip_fast_limit && produced < limit);

done:
    *ip_io = ip - 1;
    *op_io = dst + produced;
}

SNAPPY_AVX2_TARGET
static void snappy_decompress_fast_avx2(
    const uint8_t** ip, const uint8_t* ip_limit, uint8_t* dst,
    uint8_t** op, uint8_t* op_limit) {
    snappy_decompress_fast_x86(ip, ip_limit, dst, op, op_limit, snappy_copy64_avx2);
}

#if SNAPPY_HAVE_RUNTIME_AVX512
SNAPPY_AVX512_TARGET
static void snappy_decompress_fast_avx512(
    const uint8_t** ip, const uint8_t* ip_limit, uint8_t* dst,
    uint8_t** op, uint8_t* op_limit) {
    snappy_decompress_fast_x86(ip, ip_limit, dst, op, op_limit, snappy_copy64_avx512);
}
#endif

#endif /* SNAPPY_HAVE_RUNTIME_AVX2 && CARQUET_LITTLE_ENDIAN */

carquet_status_t carquet_snappy_decompress_diag(
    const uint8_t* src,
    size_t src_size,
    uint8_t* dst,
    size_t dst_capacity,
    size_t* dst_size,
    carquet_snappy_diag_t* diag) {

    if (diag) {
        memset(diag, 0, sizeof(*diag));
        diag->tag = -1;
    }

    if (!src || !dst || !dst_size)
        return CARQUET_ERROR_INVALID_ARGUMENT;

    if (src_size == 0) {
        *dst_size = 0;
        return CARQUET_OK;
    }

    const uint8_t* ip = src;
    const uint8_t* const ip_end = src + src_size;

    /* Read uncompressed length */
    uint32_t uncompressed_len;
    size_t varint_len = snappy_read_varint(ip, ip_end, &uncompressed_len);
    if (varint_len == 0) {
        if (diag) {
            diag->reason = CARQUET_SNAPPY_ERR_LENGTH_VARINT;
            diag->tag = -1;
            diag->operand = src_size;
        }
        return CARQUET_ERROR_INVALID_COMPRESSED_DATA;
    }
    ip += varint_len;

    if (uncompressed_len > dst_capacity) {
        if (diag) {
            diag->reason = CARQUET_SNAPPY_ERR_OUTPUT_TOO_SMALL;
            diag->input_pos = varint_len;
            diag->declared_length = uncompressed_len;
            diag->tag = -1;
            diag->operand = dst_capacity;
        }
        return CARQUET_ERROR_INVALID_COMPRESSED_DATA;
    }

    uint8_t* op = dst;
    uint8_t* const op_end = dst + uncompressed_len;
    /* For safe SIMD writes, we need slop at the end */
    uint8_t* const op_limit_min_slop = (uncompressed_len >= SNAPPY_SLOP_BYTES)
        ? (op_end - SNAPPY_SLOP_BYTES + 1) : dst;
#if CARQUET_LITTLE_ENDIAN
    /* Each fast token can write 64 bytes, advance the input by up to
     * 61 bytes and look ahead through ip[64] after its tag. The x86
     * loops check both limits once per pair of tokens. */
    size_t slop = SNAPPY_SLOP_BYTES;
#if SNAPPY_HAVE_RUNTIME_AVX2
    int isa = SNAPPY_BASELINE;
    if (uncompressed_len > 2 * SNAPPY_SLOP_BYTES &&
        (size_t)(ip_end - ip) > 2 * SNAPPY_SLOP_BYTES + 4) {
        isa = snappy_isa();
        if (isa != SNAPPY_BASELINE) slop *= 2;
    }
#endif
    const uint8_t* const ip_fast_limit =
        ((size_t)(ip_end - ip) > slop + 4) ? (ip_end - slop - 4) : ip;
    uint8_t* const op_fast_limit =
        (uncompressed_len > slop) ? (op_end - slop) : dst;
#endif

    while (ip < ip_end && op < op_end) {
#if CARQUET_LITTLE_ENDIAN
        if (SNAPPY_PREDICT_TRUE(ip < ip_fast_limit && op < op_fast_limit)) {
#if SNAPPY_HAVE_RUNTIME_AVX2
#if SNAPPY_HAVE_RUNTIME_AVX512
            if (isa == SNAPPY_AVX512) {
                snappy_decompress_fast_avx512(&ip, ip_fast_limit, dst, &op, op_fast_limit);
            } else
#endif
            if (SNAPPY_PREDICT_TRUE(isa == SNAPPY_AVX2)) {
                snappy_decompress_fast_avx2(&ip, ip_fast_limit, dst, &op, op_fast_limit);
            } else
#endif
            {
                uint8_t tag = *ip++;
            for (;;) {
                uint32_t data = load32(ip);
                uint32_t type = tag & 3u;
                int is_lit = (type == 0);
                /* Compute ip advance directly from tag (no table lookup on
                 * the ip -> next_tag critical path). */
                size_t ip_adv = is_lit ? ((size_t)(tag >> 2) + 1) : (size_t)type;

                uint32_t entry = kFastTagTable[tag];
                if (SNAPPY_PREDICT_FALSE(entry == 0)) {
                    /* Long literal (> 60B) or COPY_4: handle in safe loop below. */
                    ip--;
                    break;
                }

                const uint8_t* lit_src = ip;
                ip += ip_adv;
                uint8_t next_tag = *ip++;

                size_t len = entry & 0xFFu;
                uint32_t trailer = snappy_extract_low_bytes(data, type);
                size_t copy_offset = (size_t)(entry & 0xFF00u) + (size_t)trailer;
                /* Branchless offset check: literals have copy_offset == 256
                 * and avail == SIZE_MAX, so (255 >= SIZE_MAX) is always false
                 * without branching on is_lit. */
                size_t avail = is_lit ? ~(size_t)0 : (size_t)(op - dst);

                if (SNAPPY_PREDICT_FALSE(copy_offset - 1 >= avail)) {
                    ip = lit_src - 1;
                    break;
                }

                const uint8_t* copy_src = is_lit ? lit_src : (op - copy_offset);
                if (SNAPPY_PREDICT_TRUE(copy_offset >= 16)) {
                    copy128(copy_src + 0,  op + 0);
                    copy128(copy_src + 16, op + 16);
                    copy128(copy_src + 32, op + 32);
                    copy128(copy_src + 48, op + 48);
#if SNAPPY_HAVE_NEON
                } else if (copy_offset == 8) {
                    uint8x16_t pat = vreinterpretq_u8_u64(vdupq_n_u64(load64(copy_src)));
                    neon_store_pattern64(op, pat);
                } else if (copy_offset == 2) {
                    uint16_t word;
                    memcpy(&word, copy_src, sizeof(word));
                    uint8x16_t pat = vreinterpretq_u8_u16(vdupq_n_u16(word));
                    neon_store_pattern64(op, pat);
#endif
                } else {
#if SNAPPY_HAVE_NEON
                    uint8x16_t pat = neon_load_pattern(copy_src, (int)copy_offset);
                    vst1q_u8(op, pat);
                    if (len > 16) {
                        uint8x16_t shuf = neon_reshuffle_mask((int)copy_offset);
                        pat = vqtbl1q_u8(pat, shuf);
                        vst1q_u8(op + 16, pat);
                        if (len > 32) {
                            pat = vqtbl1q_u8(pat, shuf);
                            vst1q_u8(op + 32, pat);
                            pat = vqtbl1q_u8(pat, shuf);
                            vst1q_u8(op + 48, pat);
                        }
                    }
#elif SNAPPY_HAVE_SSSE3
                    __m128i pat = ssse3_load_pattern(copy_src, (int)copy_offset);
                    _mm_storeu_si128((__m128i*)op, pat);
                    if (len > 16) {
                        __m128i shuf = ssse3_reshuffle_mask((int)copy_offset);
                        pat = _mm_shuffle_epi8(pat, shuf);
                        _mm_storeu_si128((__m128i*)(op + 16), pat);
                        if (len > 32) {
                            pat = _mm_shuffle_epi8(pat, shuf);
                            _mm_storeu_si128((__m128i*)(op + 32), pat);
                            pat = _mm_shuffle_epi8(pat, shuf);
                            _mm_storeu_si128((__m128i*)(op + 48), pat);
                        }
                    }
#else
                    (void)incremental_copy(copy_src, op, op + len, op_end);
#endif
                }

                op += len;
                tag = next_tag;
                if (SNAPPY_PREDICT_FALSE(ip >= ip_fast_limit || op >= op_fast_limit)) {
                    ip--;
                    break;
                }
            }
            }
            if (ip >= ip_end || op >= op_end) break;
        }
#endif
        const uint8_t* const tag_start = ip;
        const uint8_t tag = *ip++;
        const uint8_t type = tag & 0x03;

        if (type == SNAPPY_LITERAL) {
            size_t literal_len = (tag >> 2) + 1;
            if (SNAPPY_PREDICT_FALSE(literal_len >= 61)) {
                /* Long literal: length is encoded in 1-4 following bytes */
                size_t extra_bytes = literal_len - 60;
                if (SNAPPY_PREDICT_FALSE(extra_bytes > (size_t)(ip_end - ip)))
                    SNAPPY_FAIL(CARQUET_SNAPPY_ERR_LITERAL_LEN_TRUNC, extra_bytes);
                /* Use a 32-bit load and mask (like Google Snappy) */
                uint32_t raw = 0;
                memcpy(&raw, ip, extra_bytes <= 4 ? extra_bytes : 4);
                /* Mask to the relevant bytes and widen to uint64_t before +1
                 * so 0xFFFFFFFF + 1 does not wrap to 0 in uint32_t. */
                uint64_t mask64 = 0xFFFFFFFFULL;
                uint64_t raw_len = (uint64_t)(raw & (uint32_t)~(mask64 << (8 * extra_bytes))) + 1ULL;
                ip += extra_bytes;
                if (SNAPPY_PREDICT_FALSE(raw_len > (uint64_t)(ip_end - ip)))
                    SNAPPY_FAIL(CARQUET_SNAPPY_ERR_LITERAL_INPUT, raw_len);
                if (SNAPPY_PREDICT_FALSE(raw_len > (uint64_t)(op_end - op)))
                    SNAPPY_FAIL(CARQUET_SNAPPY_ERR_LITERAL_OUTPUT, raw_len);
                literal_len = (size_t)raw_len;
            }

            /* Fast path for short literals with enough room */
            if (SNAPPY_PREDICT_TRUE(literal_len <= 16 &&
                                    ip + 16 <= ip_end &&
                                    op + 16 <= op_end)) {
                copy128(ip, op);
                ip += literal_len;
                op += literal_len;
                continue;
            }

            if (SNAPPY_PREDICT_FALSE(literal_len > (size_t)(ip_end - ip)))
                SNAPPY_FAIL(CARQUET_SNAPPY_ERR_LITERAL_INPUT, literal_len);
            if (SNAPPY_PREDICT_FALSE(literal_len > (size_t)(op_end - op)))
                SNAPPY_FAIL(CARQUET_SNAPPY_ERR_LITERAL_OUTPUT, literal_len);
            memcpy(op, ip, literal_len);
            ip += literal_len;
            op += literal_len;

        } else if (SNAPPY_PREDICT_TRUE(type != SNAPPY_COPY_4)) {
            /* COPY_1 or COPY_2 */
            uint32_t entry = kFastTagTable[tag];
            uint32_t trailer;
            size_t length;
            size_t copy_offset;

            if (type == SNAPPY_COPY_1) {
                if (SNAPPY_PREDICT_FALSE(ip >= ip_end))
                    SNAPPY_FAIL(CARQUET_SNAPPY_ERR_COPY1_TRUNC, 1);
                trailer = ((uint32_t)(tag & 0xE0) << 3) | *ip++;
                length = (size_t)(entry & 0xFF);
                copy_offset = trailer;
            } else { /* SNAPPY_COPY_2 */
                if (SNAPPY_PREDICT_FALSE((size_t)(ip_end - ip) < 2))
                    SNAPPY_FAIL(CARQUET_SNAPPY_ERR_COPY2_TRUNC, 2);
                trailer = (uint32_t)ip[0] | ((uint32_t)ip[1] << 8);
                ip += 2;
                length = (size_t)(entry & 0xFF);
                copy_offset = trailer;
            }

            /* One unsigned compare covers offset 0 (wraps) and offsets
             * reaching before the output start; split only on failure. */
            if (SNAPPY_PREDICT_FALSE(copy_offset - 1 >= (size_t)(op - dst))) {
                if (copy_offset == 0)
                    SNAPPY_FAIL(CARQUET_SNAPPY_ERR_COPY_OFFSET_ZERO, 0);
                SNAPPY_FAIL(CARQUET_SNAPPY_ERR_COPY_OFFSET_RANGE, copy_offset);
            }

            const uint8_t* match_src = op - copy_offset;

            /* Fast paths end at op_limit_min_slop < op_end, so they need no
             * separate output-length check. */
            if (SNAPPY_PREDICT_TRUE(copy_offset >= 16 && op + length <= op_limit_min_slop)) {
                copy128(match_src, op);
                if (length > 16) copy128(match_src + 16, op + 16);
                if (length > 32) copy128(match_src + 32, op + 32);
                if (length > 48) copy128(match_src + 48, op + 48);
                op += length;
            } else if (SNAPPY_PREDICT_TRUE(op + length <= op_limit_min_slop &&
                                           copy_offset >= length)) {
                /* Non-overlapping with copy_offset < 16 (hence length <= 15).
                 * Avoids reading past op (uninitialized dst) or calling memmove. */
                memcpy(op, match_src, length);
                op += length;
            } else {
                if (SNAPPY_PREDICT_FALSE(length > (size_t)(op_end - op)))
                    SNAPPY_FAIL(CARQUET_SNAPPY_ERR_COPY_OUTPUT, length);
                (void)incremental_copy(match_src, op, op + length, op_end);
                op += length;
            }

        } else {
            /* COPY_4: 4-byte offset (rare) */
            if (SNAPPY_PREDICT_FALSE((size_t)(ip_end - ip) < 4))
                SNAPPY_FAIL(CARQUET_SNAPPY_ERR_COPY4_TRUNC, 4);
            size_t length = ((tag >> 2) & 0x3F) + 1;
            size_t copy_offset = (size_t)load32(ip);
            ip += 4;
            if (SNAPPY_PREDICT_FALSE(copy_offset == 0))
                SNAPPY_FAIL(CARQUET_SNAPPY_ERR_COPY_OFFSET_ZERO, 0);
            if (SNAPPY_PREDICT_FALSE(copy_offset > (size_t)(op - dst)))
                SNAPPY_FAIL(CARQUET_SNAPPY_ERR_COPY_OFFSET_RANGE, copy_offset);
            if (SNAPPY_PREDICT_FALSE(length > (size_t)(op_end - op)))
                SNAPPY_FAIL(CARQUET_SNAPPY_ERR_COPY_OUTPUT, length);
            const uint8_t* match_src = op - copy_offset;
            (void)incremental_copy(match_src, op, op + length, op_end);
            op += length;
        }
    }

    /* Upstream requires BOTH output length match AND full input consumption.
     * Without the ip check, trailing garbage after valid data is accepted. */
    if ((size_t)(op - dst) != uncompressed_len) {
        if (diag) {
            diag->reason = CARQUET_SNAPPY_ERR_SHORT_OUTPUT;
            diag->input_pos = (size_t)(ip - src);
            diag->output_pos = (size_t)(op - dst);
            diag->declared_length = uncompressed_len;
            diag->tag = -1;
            diag->operand = (uint64_t)(ip_end - ip);
        }
        return CARQUET_ERROR_INVALID_COMPRESSED_DATA;
    }
    if (ip != ip_end) {
        if (diag) {
            diag->reason = CARQUET_SNAPPY_ERR_TRAILING_INPUT;
            diag->input_pos = (size_t)(ip - src);
            diag->output_pos = (size_t)(op - dst);
            diag->declared_length = uncompressed_len;
            diag->tag = -1;
            diag->operand = (uint64_t)(ip_end - ip);
        }
        return CARQUET_ERROR_INVALID_COMPRESSED_DATA;
    }

    *dst_size = uncompressed_len;
    return CARQUET_OK;
}

#undef SNAPPY_FAIL

carquet_status_t carquet_snappy_decompress(
    const uint8_t* src,
    size_t src_size,
    uint8_t* dst,
    size_t dst_capacity,
    size_t* dst_size) {
    return carquet_snappy_decompress_diag(src, src_size, dst, dst_capacity,
                                          dst_size, NULL);
}

/* ============================================================================
 * Snappy Compression
 * ============================================================================ */

static inline uint32_t snappy_hash_shift(uint32_t val, int shift) {
    return (val * 0x1e35a7bdU) >> shift;
}

/* Fast match length using 64-bit XOR comparison */
static inline size_t fast_match_length(const uint8_t* p, const uint8_t* match,
                                        const uint8_t* limit) {
    const uint8_t* start = p;
    while (p + 8 <= limit) {
        uint64_t a = load64(p);
        uint64_t b = load64(match);
        uint64_t diff = a ^ b;
        if (diff)
            return (size_t)(p - start) + ((size_t)SNAPPY_CTZ64(diff) >> 3);
        p += 8;
        match += 8;
    }
    while (p < limit && *p == *match) { p++; match++; }
    return (size_t)(p - start);
}

static uint8_t* snappy_emit_literal(uint8_t* op, const uint8_t* literal, size_t len) {
    size_t n = len - 1;
    if (n < 60) {
        *op++ = (uint8_t)(n << 2);
    } else {
        /* Encode length in 1-4 extra bytes, like Google Snappy */
        int count = (31 - SNAPPY_CLZ32((uint32_t)n)) / 8 + 1;
        *op++ = (uint8_t)((59 + count) << 2);
        store32(op, (uint32_t)n);
        op += count;
    }
    memcpy(op, literal, len);
    return op + len;
}

/* Literal that is followed by a copy: the match starts at least 15 bytes
 * before the end of the block, so reading up to 15 bytes past the literal
 * stays inside the input, and the output always has more than 15 bytes of
 * headroom before compress_bound. Short literals are then copied with
 * whole 16-byte moves instead of a variable-length memcpy call. */
static inline uint8_t* snappy_emit_literal_fast(uint8_t* op, const uint8_t* literal,
                                                size_t len) {
    if (SNAPPY_PREDICT_TRUE(len <= 16)) {
        *op++ = (uint8_t)((len - 1) << 2);
        copy128(literal, op);
        return op + len;
    }
    if (len <= 60) {
        *op++ = (uint8_t)((len - 1) << 2);
        for (size_t i = 0; i < len; i += 16) copy128(literal + i, op + i);
        return op + len;
    }
    return snappy_emit_literal(op, literal, len);
}

static inline uint8_t* snappy_emit_copy(uint8_t* op, size_t offset, size_t len) {
    /* Emit 64-byte chunks */
    while (SNAPPY_PREDICT_FALSE(len >= 68)) {
        *op++ = (uint8_t)((63 << 2) | SNAPPY_COPY_2);
        *op++ = (uint8_t)(offset & 0xFF);
        *op++ = (uint8_t)(offset >> 8);
        len -= 64;
    }

    if (len > 64) {
        *op++ = (uint8_t)((59 << 2) | SNAPPY_COPY_2);
        *op++ = (uint8_t)(offset & 0xFF);
        *op++ = (uint8_t)(offset >> 8);
        len -= 60;
    }

    /* Branchless offset type selection (like Google Snappy) */
    if (len < 12 && offset < 2048) {
        /* 1-byte offset copy */
        uint32_t u = ((uint32_t)len << 2) + ((uint32_t)offset << 8);
        uint32_t copy1 = SNAPPY_COPY_1 - (4 << 2) + (((uint32_t)offset >> 3) & 0xe0);
        u += copy1;
        store32(op, u);
        op += 2;
    } else if (len < 12) {
        /* 2-byte offset copy for small length, large offset */
        uint32_t u = SNAPPY_COPY_2 + (((uint32_t)len - 1) << 2) + ((uint32_t)offset << 8);
        store32(op, u);
        op += 3;
    } else {
        /* 2-byte offset copy */
        *op++ = (uint8_t)(((len - 1) << 2) | SNAPPY_COPY_2);
        *op++ = (uint8_t)(offset & 0xFF);
        *op++ = (uint8_t)(offset >> 8);
    }

    return op;
}

static uint8_t* snappy_compress_block(
    const uint8_t* src,
    size_t src_size,
    uint8_t* op) {

    if (src_size == 0) return op;
    if (src_size < 15) return snappy_emit_literal(op, src, src_size);

    /* Adaptive hash table size (256..16384 entries) so small pages/blocks
     * only zero a few hundred bytes instead of 32 KB on every call. */
    int hash_log = 8;
    while (hash_log < SNAPPY_HASH_LOG && ((size_t)1 << hash_log) < src_size) {
        hash_log++;
    }
    const int hash_shift = 32 - hash_log;
    const size_t hash_size = (size_t)1 << hash_log;
    uint16_t hash_table[SNAPPY_HASH_SIZE];
    memset(hash_table, 0, hash_size * sizeof(uint16_t));

    const uint8_t* const iend = src + src_size;
    const uint8_t* const ilimit = iend - 15;
    const uint8_t* ip = src + 1;
    const uint8_t* anchor = src;
    const uint8_t* candidate;

    /* Pre-seed position 0 */
    hash_table[snappy_hash_shift(load32(src), hash_shift)] = 0;

    /* Try to match 16 bytes at positions 0..15 for fast startup */
    if (ilimit - ip >= 16) {
        uint64_t data = load64(ip);
        ptrdiff_t delta = (ptrdiff_t)(ip - src);
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
                int i = 4 * j + k;
                uint32_t dword = (i == 0) ? load32(ip) : (uint32_t)data;
                uint32_t h = snappy_hash_shift(dword, hash_shift);
                candidate = src + hash_table[h];
                hash_table[h] = (uint16_t)(delta + i);
                if (SNAPPY_PREDICT_FALSE(load32(candidate) == dword)) {
                    *op = (uint8_t)(SNAPPY_LITERAL | (i << 2));
                    copy128(anchor, op + 1);
                    ip += i;
                    op = op + i + 2;
                    goto emit_match;
                }
                data >>= 8;
            }
            data = load64(ip + 4 * j + 4);
        }
        ip += 16;
    }

    {
        uint32_t skip = 32;
        for (;;) {
            uint32_t h = snappy_hash_shift(load32(ip), hash_shift);
            uint32_t bytes_between = skip >> 5;
            skip += bytes_between;
            const uint8_t* next_ip = ip + bytes_between;

            if (SNAPPY_PREDICT_FALSE(next_ip > ilimit)) {
                ip = anchor;
                goto emit_remainder;
            }

            candidate = src + hash_table[h];
            hash_table[h] = (uint16_t)(ip - src);

            if (SNAPPY_PREDICT_FALSE(load32(ip) == load32(candidate)))
                break;

            ip = next_ip;
        }
    }

    /* Emit pending literal */
    if (ip > anchor)
        op = snappy_emit_literal_fast(op, anchor, (size_t)(ip - anchor));

emit_match:
    {
        uint32_t next_dword;
        do {
            size_t offset = (size_t)(ip - candidate);
            const uint8_t* s2 = ip + 4;  /* ip < ilimit: iend - s2 > 11 */
            uint64_t a2 = 0, x = 0;
            if (SNAPPY_PREDICT_TRUE((size_t)(iend - s2) >= 16)) {
                a2 = load64(s2);
                x = load64(candidate + 4) ^ a2;
            }
            if (SNAPPY_PREDICT_TRUE(x != 0)) {
                /* Match shorter than 12 bytes (the common case): the
                 * bytes at the new ip come from the words just compared
                 * (or the overlapping one 4 bytes on), so the next hash
                 * lookup does not wait on another load of ip. */
                int shift = SNAPPY_CTZ64(x);
                uint64_t a3 = load64(s2 + 4);
                size_t match_len = 4 + ((size_t)shift >> 3);
                a2 = ((uint32_t)x == 0) ? a3 : a2;
                next_dword = (uint32_t)(a2 >> (shift & 24));
                ip += match_len;
                op = snappy_emit_copy(op, offset, match_len);
            } else {
                size_t match_len = 4 + fast_match_length(s2, candidate + 4, iend);
                ip += match_len;
                op = snappy_emit_copy(op, offset, match_len);
                next_dword = 0;  /* loaded below once ip is known to be in range */
                if (SNAPPY_PREDICT_TRUE(ip < ilimit)) next_dword = load32(ip);
            }

            if (SNAPPY_PREDICT_FALSE(ip >= ilimit)) {
                anchor = ip;
                goto emit_remainder;
            }

            /* Insert hash entries near match end */
            hash_table[snappy_hash_shift(load32(ip - 1), hash_shift)] = (uint16_t)(ip - 1 - src);
            uint32_t h = snappy_hash_shift(next_dword, hash_shift);
            candidate = src + hash_table[h];
            hash_table[h] = (uint16_t)(ip - src);
        } while (next_dword == load32(candidate) &&
                 (size_t)(ip - candidate) <= SNAPPY_MAX_OFFSET);
    }

    anchor = ip++;
    {
        uint32_t skip = 32;
        for (;;) {
            uint32_t h = snappy_hash_shift(load32(ip), hash_shift);
            uint32_t bytes_between = skip >> 5;
            skip += bytes_between;
            const uint8_t* next_ip = ip + bytes_between;

            if (SNAPPY_PREDICT_FALSE(next_ip > ilimit))
                goto emit_remainder;

            candidate = src + hash_table[h];
            hash_table[h] = (uint16_t)(ip - src);

            if (SNAPPY_PREDICT_FALSE(load32(ip) == load32(candidate))) {
                if (ip > anchor)
                    op = snappy_emit_literal_fast(op, anchor, (size_t)(ip - anchor));
                goto emit_match;
            }

            ip = next_ip;
        }
    }

emit_remainder:
    if (anchor < iend)
        op = snappy_emit_literal(op, anchor, (size_t)(iend - anchor));
    return op;
}

carquet_status_t carquet_snappy_compress(
    const uint8_t* src,
    size_t src_size,
    uint8_t* dst,
    size_t dst_capacity,
    size_t* dst_size) {

    if (!dst || !dst_size)
        return CARQUET_ERROR_INVALID_ARGUMENT;

    /* The stream header stores the uncompressed length as a 32-bit varint. */
    if (src_size > UINT32_MAX)
        return CARQUET_ERROR_COMPRESSION;

    size_t max_output = carquet_snappy_compress_bound(src_size);
    if (dst_capacity < max_output)
        return CARQUET_ERROR_COMPRESSION;

    uint8_t* op = dst;
    op += snappy_write_varint(op, (uint32_t)src_size);

    if (src_size == 0) {
        *dst_size = (size_t)(op - dst);
        return CARQUET_OK;
    }

    if (!src)
        return CARQUET_ERROR_INVALID_ARGUMENT;

    size_t pos = 0;
    while (pos < src_size) {
        size_t block_size = src_size - pos;
        if (block_size > SNAPPY_BLOCK_SIZE)
            block_size = SNAPPY_BLOCK_SIZE;
        op = snappy_compress_block(src + pos, block_size, op);
        pos += block_size;
    }

    *dst_size = (size_t)(op - dst);
    return CARQUET_OK;
}

/* ============================================================================
 * Utility Functions
 * ============================================================================ */

size_t carquet_snappy_compress_bound(size_t src_size) {
    return 32 + src_size + src_size / 6;
}

carquet_status_t carquet_snappy_get_uncompressed_length(
    const uint8_t* src,
    size_t src_size,
    size_t* length) {

    if (!src || !length)
        return CARQUET_ERROR_INVALID_ARGUMENT;

    uint32_t len;
    size_t varint_len = snappy_read_varint(src, src + src_size, &len);
    if (varint_len == 0)
        return CARQUET_ERROR_INVALID_COMPRESSED_DATA;

    *length = len;
    return CARQUET_OK;
}

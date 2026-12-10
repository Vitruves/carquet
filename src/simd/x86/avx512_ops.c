/**
 * @file avx512_ops.c
 * @brief AVX-512 optimized operations for x86-64 processors
 *
 * Provides SIMD-accelerated implementations using 512-bit vectors:
 * - Bit unpacking for various bit widths
 * - Byte stream split/merge (for BYTE_STREAM_SPLIT encoding)
 * - Delta decoding (prefix sums)
 * - Dictionary gather operations (using AVX-512 scatter/gather)
 * - Boolean packing/unpacking
 * - Masked operations for predicated processing
 */

#include <carquet/error.h>
#include "simd/simd_unaligned.h"
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
/* Check for AVX-512 support */
#if defined(__AVX512F__) || (defined(_MSC_VER) && defined(__AVX512F__))

#ifdef _MSC_VER
#include <intrin.h>
#endif
#include <immintrin.h>

/* Per-function AVX-512 VBMI target support so portable builds (compiled without
 * -mavx512vbmi) still get runtime-dispatched vpermb kernels on Zen 4 / Ice Lake+. */
#if defined(_MSC_VER) && !defined(__clang__)
#define CQ_AVX512_VBMI_TARGET
#define CQ_HAVE_AVX512_VBMI 1
#elif defined(__AVX512VBMI__)
#define CQ_AVX512_VBMI_TARGET
#define CQ_HAVE_AVX512_VBMI 1
#elif (defined(__GNUC__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 9)
#define CQ_AVX512_VBMI_TARGET __attribute__((target("avx512vbmi")))
#define CQ_HAVE_AVX512_VBMI 1
#else
#define CQ_HAVE_AVX512_VBMI 0
#endif

static inline int portable_popcount64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(v);
#elif defined(_MSC_VER)
    return (int)__popcnt64(v);
#else
    return (int)(__builtin_popcount((unsigned int)v) + __builtin_popcount((unsigned int)(v >> 32)));
#endif
}

/* Portable count trailing zeros */
static inline int portable_ctz(unsigned int v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(v);
#elif defined(_MSC_VER)
    unsigned long index;
    _BitScanForward(&index, v);
    return (int)index;
#else
    int n = 0;
    if (!(v & 0xFFFF)) { n += 16; v >>= 16; }
    if (!(v & 0xFF)) { n += 8; v >>= 8; }
    if (!(v & 0xF)) { n += 4; v >>= 4; }
    if (!(v & 0x3)) { n += 2; v >>= 2; }
    if (!(v & 0x1)) { n += 1; }
    return n;
#endif
}

static inline int portable_popcount(unsigned int v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(v);
#elif defined(_MSC_VER)
    return (int)__popcnt(v);
#else
    int count = 0;
    while (v) {
        v &= v - 1;
        count++;
    }
    return count;
#endif
}

/* Portable 64-bit count trailing zeros (needed for 64-byte mask operations) */
static inline int portable_ctz64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(v);
#elif defined(_MSC_VER)
    unsigned long index;
    _BitScanForward64(&index, (unsigned __int64)v);
    return (int)index;
#else
    if ((uint32_t)v) return portable_ctz((unsigned int)v);
    return 32 + portable_ctz((unsigned int)(v >> 32));
#endif
}

/* ============================================================================
 * Bit Unpacking - AVX-512 Optimized (all widths 1..32 + VBMI wide kernels)
 * ============================================================================
 */

static inline uint32_t avx512_load_u32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/**
 * Unpack 8 1-bit values using AVX-512VL opmask expansion.
 */
void carquet_avx512_bitunpack8_1bit(const uint8_t* input, uint32_t* values) {
    __m256i result = _mm256_maskz_set1_epi32((__mmask8)input[0], 1);
    _mm256_storeu_si256((__m256i*)values, result);
}

/**
 * Unpack 32 1-bit values (4 input bytes) using two ZMM opmask broadcasts.
 */
void carquet_avx512_bitunpack32_1bit(const uint8_t* input, uint32_t* values) {
    uint32_t w = avx512_load_u32(input);
    _mm512_storeu_si512((void*)values,        _mm512_maskz_set1_epi32((__mmask16)(w & 0xFFFFu), 1));
    _mm512_storeu_si512((void*)(values + 16), _mm512_maskz_set1_epi32((__mmask16)(w >> 16), 1));
}

/**
 * Unpack 8 2-bit values (2 input bytes).
 */
void carquet_avx512_bitunpack8_2bit(const uint8_t* input, uint32_t* values) {
    uint16_t w;
    memcpy(&w, input, sizeof(w));
    const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    __m256i v = _mm256_srlv_epi32(_mm256_set1_epi32((int)w), shifts);
    _mm256_storeu_si256((__m256i*)values, _mm256_and_si256(v, _mm256_set1_epi32(3)));
}

/**
 * Unpack 32 2-bit values (8 input bytes) using two 512-bit variable shifts.
 */
void carquet_avx512_bitunpack32_2bit(const uint8_t* input, uint32_t* values) {
    uint32_t w0 = avx512_load_u32(input);
    uint32_t w1 = avx512_load_u32(input + 4);
    const __m512i shifts = _mm512_set_epi32(
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i mask = _mm512_set1_epi32(3);
    __m512i v0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)w0), shifts), mask);
    __m512i v1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32((int)w1), shifts), mask);
    _mm512_storeu_si512((void*)values, v0);
    _mm512_storeu_si512((void*)(values + 16), v1);
}

/**
 * Unpack 8 3-bit values (3 input bytes).
 */
void carquet_avx512_bitunpack8_3bit(const uint8_t* input, uint32_t* values) {
    uint32_t w = (uint32_t)input[0] | ((uint32_t)input[1] << 8) | ((uint32_t)input[2] << 16);
    const __m256i shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    __m256i v = _mm256_srlv_epi32(_mm256_set1_epi32((int)w), shifts);
    _mm256_storeu_si256((__m256i*)values, _mm256_and_si256(v, _mm256_set1_epi32(7)));
}

/**
 * Unpack 32 3-bit values (12 input bytes) using two 512-bit variable shifts.
 */
void carquet_avx512_bitunpack32_3bit(const uint8_t* input, uint32_t* values) {
    uint32_t g0 = avx512_load_u32(input);
    uint32_t g1 = avx512_load_u32(input + 3);
    uint32_t g2 = avx512_load_u32(input + 6);
    uint32_t g3 = (uint32_t)input[9] | ((uint32_t)input[10] << 8) | ((uint32_t)input[11] << 16);
    const __m512i shifts = _mm512_set_epi32(
        21, 18, 15, 12, 9, 6, 3, 0, 21, 18, 15, 12, 9, 6, 3, 0);
    const __m512i mask = _mm512_set1_epi32(7);
    __m512i a = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int)g0)),
                                   _mm256_set1_epi32((int)g1), 1);
    __m512i b = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32((int)g2)),
                                   _mm256_set1_epi32((int)g3), 1);
    _mm512_storeu_si512((void*)values,        _mm512_and_si512(_mm512_srlv_epi32(a, shifts), mask));
    _mm512_storeu_si512((void*)(values + 16), _mm512_and_si512(_mm512_srlv_epi32(b, shifts), mask));
}

/**
 * Unpack 8 4-bit values (4 input bytes).
 */
void carquet_avx512_bitunpack8_4bit(const uint8_t* input, uint32_t* values) {
    uint32_t w = avx512_load_u32(input);
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    __m256i v = _mm256_srlv_epi32(_mm256_set1_epi32((int)w), shifts);
    _mm256_storeu_si256((__m256i*)values, _mm256_and_si256(v, _mm256_set1_epi32(0x0F)));
}

/**
 * Unpack 32 4-bit values (16 input bytes) to 32-bit using AVX-512.
 */
void carquet_avx512_bitunpack32_4bit(const uint8_t* input, uint32_t* values) {
    __m128i bytes = _mm_loadu_si128((const __m128i*)input);
    __m128i lo_nibbles = _mm_and_si128(bytes, _mm_set1_epi8(0x0F));
    __m128i hi_nibbles = _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0x0F));
    __m128i interleaved_lo = _mm_unpacklo_epi8(lo_nibbles, hi_nibbles);
    __m128i interleaved_hi = _mm_unpackhi_epi8(lo_nibbles, hi_nibbles);
    _mm512_storeu_si512((void*)values,        _mm512_cvtepu8_epi32(interleaved_lo));
    _mm512_storeu_si512((void*)(values + 16), _mm512_cvtepu8_epi32(interleaved_hi));
}

/**
 * Unpack 8 8-bit values to 32-bit.
 */
void carquet_avx512_bitunpack8_8bit(const uint8_t* input, uint32_t* values) {
    __m128i bytes = _mm_loadl_epi64((const __m128i*)input);
    _mm256_storeu_si256((__m256i*)values, _mm256_cvtepu8_epi32(bytes));
}

/**
 * Unpack 32 8-bit values to 32-bit using AVX-512.
 */
void carquet_avx512_bitunpack32_8bit(const uint8_t* input, uint32_t* values) {
    __m128i bytes_lo = _mm_loadu_si128((const __m128i*)input);
    __m128i bytes_hi = _mm_loadu_si128((const __m128i*)(input + 16));
    _mm512_storeu_si512((void*)values,        _mm512_cvtepu8_epi32(bytes_lo));
    _mm512_storeu_si512((void*)(values + 16), _mm512_cvtepu8_epi32(bytes_hi));
}

/**
 * Unpack 8 16-bit values to 32-bit.
 */
void carquet_avx512_bitunpack8_16bit(const uint8_t* input, uint32_t* values) {
    __m128i words = _mm_loadu_si128((const __m128i*)input);
    _mm256_storeu_si256((__m256i*)values, _mm256_cvtepu16_epi32(words));
}

/**
 * Unpack 16 16-bit values to 32-bit using AVX-512.
 */
void carquet_avx512_bitunpack16_16bit(const uint8_t* input, uint32_t* values) {
    __m256i words = _mm256_loadu_si256((const __m256i*)input);
    _mm512_storeu_si512((void*)values, _mm512_cvtepu16_epi32(words));
}

/**
 * Unpack 32 16-bit values (64 input bytes) to 32-bit using two ZMM widens.
 */
void carquet_avx512_bitunpack32_16bit(const uint8_t* input, uint32_t* values) {
    __m256i w0 = _mm256_loadu_si256((const __m256i*)input);
    __m256i w1 = _mm256_loadu_si256((const __m256i*)(input + 32));
    _mm512_storeu_si512((void*)values,        _mm512_cvtepu16_epi32(w0));
    _mm512_storeu_si512((void*)(values + 16), _mm512_cvtepu16_epi32(w1));
}

/**
 * Unpack 32 32-bit values (128 input bytes) using two ZMM loads/stores.
 */
void carquet_avx512_bitunpack32_32bit(const uint8_t* input, uint32_t* values) {
    _mm512_storeu_si512((void*)values,        _mm512_loadu_si512((const void*)input));
    _mm512_storeu_si512((void*)(values + 16), _mm512_loadu_si512((const void*)(input + 64)));
}

/* ----------------------------------------------------------------------------
 * Generic AVX-512BW 16-value (ZMM) shuffle + variable-shift unpack for W=5..25.
 * Packs two 8-value groups into one 512-bit ZMM (4x 128-bit lanes), then runs
 * one vpshufb + vpsrlvd + vpandd per 16 values (2 ZMMs = 32 values per call).
 * ----------------------------------------------------------------------------
 */
#define CQ512_BU_B(W, i, k)    ((((i) * (W)) >> 3) + (k))
#define CQ512_BU_NEED(W, i, k) (CQ512_BU_B(W, i, k) <= ((((i) * (W)) + (W) - 1) >> 3))
#define CQ512_BU_POS(W, i, k)                                                         \
    ((W) >= 16 ? ((i) < 4 ? CQ512_BU_B(W, i, k) : CQ512_BU_B(W, i, k) - ((W) - 16))   \
   : (W) >= 8  ? (CQ512_BU_B(W, i, k) < 8 ? CQ512_BU_B(W, i, k) : CQ512_BU_B(W, i, k) - (W) + 16) \
               : (CQ512_BU_B(W, i, k) < 4 ? CQ512_BU_B(W, i, k) : CQ512_BU_B(W, i, k) - (W) + 8))
#define CQ512_BU_IDX(W, i, k)  (CQ512_BU_NEED(W, i, k) ? CQ512_BU_POS(W, i, k) : 0x80)
#define CQ512_BU_VAL(W, i)     CQ512_BU_IDX(W, i, 0), CQ512_BU_IDX(W, i, 1), CQ512_BU_IDX(W, i, 2), CQ512_BU_IDX(W, i, 3)
#define CQ512_BU_SHUF8(W)      CQ512_BU_VAL(W, 0), CQ512_BU_VAL(W, 1), CQ512_BU_VAL(W, 2), CQ512_BU_VAL(W, 3), \
                               CQ512_BU_VAL(W, 4), CQ512_BU_VAL(W, 5), CQ512_BU_VAL(W, 6), CQ512_BU_VAL(W, 7)
#define CQ512_BU_SHIFT8(W)     (0 * (W)) & 7, (1 * (W)) & 7, (2 * (W)) & 7, (3 * (W)) & 7, \
                               (4 * (W)) & 7, (5 * (W)) & 7, (6 * (W)) & 7, (7 * (W)) & 7

typedef struct {
    uint8_t shuf[64];
    uint32_t shift[16];
} cq512_bu_table_t;

#if defined(_MSC_VER) && !defined(__clang__)
__declspec(align(64))
#endif
static const cq512_bu_table_t cq512_bu_tables[21]
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(64)))
#endif
    = {
#define CQ512_BU_ENTRY(W) { { CQ512_BU_SHUF8(W), CQ512_BU_SHUF8(W) }, { CQ512_BU_SHIFT8(W), CQ512_BU_SHIFT8(W) } }
    CQ512_BU_ENTRY(5),  CQ512_BU_ENTRY(6),  CQ512_BU_ENTRY(7),  CQ512_BU_ENTRY(8),
    CQ512_BU_ENTRY(9),  CQ512_BU_ENTRY(10), CQ512_BU_ENTRY(11), CQ512_BU_ENTRY(12),
    CQ512_BU_ENTRY(13), CQ512_BU_ENTRY(14), CQ512_BU_ENTRY(15), CQ512_BU_ENTRY(16),
    CQ512_BU_ENTRY(17), CQ512_BU_ENTRY(18), CQ512_BU_ENTRY(19), CQ512_BU_ENTRY(20),
    CQ512_BU_ENTRY(21), CQ512_BU_ENTRY(22), CQ512_BU_ENTRY(23), CQ512_BU_ENTRY(24),
    CQ512_BU_ENTRY(25),
#undef CQ512_BU_ENTRY
};

static inline __m256i avx512_load_group8(const uint8_t* input, const int W) {
    if (W >= 16) {
        __m128i lo = _mm_loadu_si128((const __m128i*)input);
        __m128i hi = _mm_loadu_si128((const __m128i*)(input + W - 16));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    }
    __m128i x;
    if (W >= 8) {
        x = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)input),
                               _mm_loadl_epi64((const __m128i*)(input + W - 8)));
    } else {
        x = _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)avx512_load_u32(input)),
                               _mm_cvtsi32_si128((int)avx512_load_u32(input + W - 4)));
    }
    return _mm256_inserti128_si256(_mm256_castsi128_si256(x), x, 1);
}

static inline void avx512_bitunpack16_bw(const uint8_t* input, uint32_t* values, const int W) {
    const cq512_bu_table_t* t = &cq512_bu_tables[W - 5];
    __m256i g0 = avx512_load_group8(input, W);
    __m256i g1 = avx512_load_group8(input + W, W);
    __m512i data = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
    __m512i v = _mm512_shuffle_epi8(data, _mm512_load_si512((const void*)t->shuf));
    v = _mm512_srlv_epi32(v, _mm512_load_si512((const void*)t->shift));
    v = _mm512_and_si512(v, _mm512_set1_epi32((int)((1u << W) - 1u)));
    _mm512_storeu_si512((void*)values, v);
}

#define CQ512_DEFINE_BW32(W)                                                            \
void carquet_avx512_bitunpack32_##W##bit(const uint8_t* input, uint32_t* values) {      \
    avx512_bitunpack16_bw(input,         values,      W);                               \
    avx512_bitunpack16_bw(input + 2 * W, values + 16, W);                               \
}

CQ512_DEFINE_BW32(5)  CQ512_DEFINE_BW32(6)  CQ512_DEFINE_BW32(7)
CQ512_DEFINE_BW32(9)  CQ512_DEFINE_BW32(10) CQ512_DEFINE_BW32(11) CQ512_DEFINE_BW32(12)
CQ512_DEFINE_BW32(13) CQ512_DEFINE_BW32(14) CQ512_DEFINE_BW32(15)
CQ512_DEFINE_BW32(17) CQ512_DEFINE_BW32(18) CQ512_DEFINE_BW32(19) CQ512_DEFINE_BW32(20)
CQ512_DEFINE_BW32(21) CQ512_DEFINE_BW32(22) CQ512_DEFINE_BW32(23) CQ512_DEFINE_BW32(24)
CQ512_DEFINE_BW32(25)
#undef CQ512_DEFINE_BW32

/* ----------------------------------------------------------------------------
 * AVX-512 VBMI (vpermb) 16-value bit-unpack for W=5..25 and 8-value for W=26..31.
 * Single vpermb places all 4 bytes of each of 16 values into its 32-bit lane,
 * followed by one vpsrlvd and one vpandd (5 instructions per 16 values).
 * ----------------------------------------------------------------------------
 */
#if CQ_HAVE_AVX512_VBMI

#define CQVBMI_IDX(W, i, k)  (CQ512_BU_NEED(W, i, k) ? CQ512_BU_B(W, i, k) : 0)
#define CQVBMI_VAL(W, i)     CQVBMI_IDX(W, i, 0), CQVBMI_IDX(W, i, 1), CQVBMI_IDX(W, i, 2), CQVBMI_IDX(W, i, 3)
#define CQVBMI_PERM16(W) {                                                      \
    CQVBMI_VAL(W, 0),  CQVBMI_VAL(W, 1),  CQVBMI_VAL(W, 2),  CQVBMI_VAL(W, 3),  \
    CQVBMI_VAL(W, 4),  CQVBMI_VAL(W, 5),  CQVBMI_VAL(W, 6),  CQVBMI_VAL(W, 7),  \
    CQVBMI_VAL(W, 8),  CQVBMI_VAL(W, 9),  CQVBMI_VAL(W, 10), CQVBMI_VAL(W, 11), \
    CQVBMI_VAL(W, 12), CQVBMI_VAL(W, 13), CQVBMI_VAL(W, 14), CQVBMI_VAL(W, 15)  \
}
#define CQVBMI_SHIFT16(W) {                                                     \
    (0 * (W)) & 7,  (1 * (W)) & 7,  (2 * (W)) & 7,  (3 * (W)) & 7,              \
    (4 * (W)) & 7,  (5 * (W)) & 7,  (6 * (W)) & 7,  (7 * (W)) & 7,              \
    (8 * (W)) & 7,  (9 * (W)) & 7,  (10 * (W)) & 7, (11 * (W)) & 7,             \
    (12 * (W)) & 7, (13 * (W)) & 7, (14 * (W)) & 7, (15 * (W)) & 7              \
}

typedef struct {
    uint8_t perm[64];
    uint32_t shift[16];
} cq_vbmi_bu16_t;

#if defined(_MSC_VER) && !defined(__clang__)
__declspec(align(64))
#endif
static const cq_vbmi_bu16_t cq_vbmi_bu16_tables[21]
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(64)))
#endif
    = {
#define CQVBMI_ENTRY(W) { CQVBMI_PERM16(W), CQVBMI_SHIFT16(W) }
    CQVBMI_ENTRY(5),  CQVBMI_ENTRY(6),  CQVBMI_ENTRY(7),  CQVBMI_ENTRY(8),
    CQVBMI_ENTRY(9),  CQVBMI_ENTRY(10), CQVBMI_ENTRY(11), CQVBMI_ENTRY(12),
    CQVBMI_ENTRY(13), CQVBMI_ENTRY(14), CQVBMI_ENTRY(15), CQVBMI_ENTRY(16),
    CQVBMI_ENTRY(17), CQVBMI_ENTRY(18), CQVBMI_ENTRY(19), CQVBMI_ENTRY(20),
    CQVBMI_ENTRY(21), CQVBMI_ENTRY(22), CQVBMI_ENTRY(23), CQVBMI_ENTRY(24),
    CQVBMI_ENTRY(25),
#undef CQVBMI_ENTRY
};

CQ_AVX512_VBMI_TARGET
static inline void avx512vbmi_bitunpack32_generic(const uint8_t* input, uint32_t* values,
                                                   const int W) {
    const cq_vbmi_bu16_t* t = &cq_vbmi_bu16_tables[W - 5];
    const __m512i perm = _mm512_load_si512((const void*)t->perm);
    const __m512i sh = _mm512_load_si512((const void*)t->shift);
    const __m512i mask = _mm512_set1_epi32((int)((1u << W) - 1u));

    /* First 16 values (offset 0): caller guarantees 4*W bytes, so an unmasked
     * 16/32/64-byte load never reads past the input. */
    __m512i raw0;
    if (W >= 16) {
        raw0 = _mm512_loadu_si512((const void*)input);
    } else if (W >= 8) {
        raw0 = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)input));
    } else {
        raw0 = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)input));
    }
    /* Second 16 values (offset 2*W): exactly 2*W bytes remain (< 64); masked
     * byte load never faults past input + 4*W. */
    const __mmask64 tail_load_mask = (__mmask64)((1ULL << (2 * W)) - 1ULL);
    __m512i raw1 = _mm512_maskz_loadu_epi8(tail_load_mask, input + 2 * W);

    __m512i v0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi8(perm, raw0), sh), mask);
    __m512i v1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi8(perm, raw1), sh), mask);
    _mm512_storeu_si512((void*)values, v0);
    _mm512_storeu_si512((void*)(values + 16), v1);
}

#define CQVBMI_DEFINE_32(W)                                                                 \
CQ_AVX512_VBMI_TARGET                                                                       \
void carquet_avx512vbmi_bitunpack32_##W##bit(const uint8_t* input, uint32_t* values) {      \
    avx512vbmi_bitunpack32_generic(input, values, W);                                       \
}

CQVBMI_DEFINE_32(5)  CQVBMI_DEFINE_32(6)  CQVBMI_DEFINE_32(7)
CQVBMI_DEFINE_32(9)  CQVBMI_DEFINE_32(10) CQVBMI_DEFINE_32(11) CQVBMI_DEFINE_32(12)
CQVBMI_DEFINE_32(13) CQVBMI_DEFINE_32(14) CQVBMI_DEFINE_32(15)
CQVBMI_DEFINE_32(17) CQVBMI_DEFINE_32(18) CQVBMI_DEFINE_32(19) CQVBMI_DEFINE_32(20)
CQVBMI_DEFINE_32(21) CQVBMI_DEFINE_32(22) CQVBMI_DEFINE_32(23) CQVBMI_DEFINE_32(24)
CQVBMI_DEFINE_32(25)
#undef CQVBMI_DEFINE_32

/* Widths 26..31: 8 values occupy W bytes (26..31), each value spans <= 5 bytes
 * and unpacks cleanly in 64-bit ZMM lanes (vpermb -> vpsrlvq -> vpandq -> vpmovqd). */
#define CQVBMI64_VAL(W, i)                                                      \
    CQVBMI_IDX(W, i, 0), CQVBMI_IDX(W, i, 1), CQVBMI_IDX(W, i, 2), CQVBMI_IDX(W, i, 3), \
    CQVBMI_IDX(W, i, 4), 0, 0, 0
#define CQVBMI64_PERM8(W) {                                                     \
    CQVBMI64_VAL(W, 0), CQVBMI64_VAL(W, 1), CQVBMI64_VAL(W, 2), CQVBMI64_VAL(W, 3), \
    CQVBMI64_VAL(W, 4), CQVBMI64_VAL(W, 5), CQVBMI64_VAL(W, 6), CQVBMI64_VAL(W, 7)  \
}
#define CQVBMI64_SHIFT8(W) {                                                    \
    (0 * (W)) & 7, (1 * (W)) & 7, (2 * (W)) & 7, (3 * (W)) & 7,                 \
    (4 * (W)) & 7, (5 * (W)) & 7, (6 * (W)) & 7, (7 * (W)) & 7                  \
}

typedef struct {
    uint8_t perm[64];
    uint64_t shift[8];
} cq_vbmi_bu8_64_t;

#if defined(_MSC_VER) && !defined(__clang__)
__declspec(align(64))
#endif
static const cq_vbmi_bu8_64_t cq_vbmi_bu8_64_tables[6]
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(64)))
#endif
    = {
#define CQVBMI64_ENTRY(W) { CQVBMI64_PERM8(W), CQVBMI64_SHIFT8(W) }
    CQVBMI64_ENTRY(26), CQVBMI64_ENTRY(27), CQVBMI64_ENTRY(28),
    CQVBMI64_ENTRY(29), CQVBMI64_ENTRY(30), CQVBMI64_ENTRY(31),
#undef CQVBMI64_ENTRY
};

CQ_AVX512_VBMI_TARGET
static inline void avx512vbmi_bitunpack8_hi(const uint8_t* input, uint32_t* values,
                                             const int W, int full_load) {
    const cq_vbmi_bu8_64_t* t = &cq_vbmi_bu8_64_tables[W - 26];
    __m512i raw;
    if (full_load) {
        raw = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)input));
    } else {
        raw = _mm512_maskz_loadu_epi8((__mmask64)((1ULL << W) - 1ULL), input);
    }
    __m512i v = _mm512_permutexvar_epi8(_mm512_load_si512((const void*)t->perm), raw);
    v = _mm512_srlv_epi64(v, _mm512_load_si512((const void*)t->shift));
    v = _mm512_and_si512(v, _mm512_set1_epi64((long long)((1ULL << W) - 1ULL)));
    _mm256_storeu_si256((__m256i*)values, _mm512_cvtepi64_epi32(v));
}

#define CQVBMI_DEFINE_HI(W)                                                                 \
CQ_AVX512_VBMI_TARGET                                                                       \
void carquet_avx512vbmi_bitunpack8_##W##bit(const uint8_t* input, uint32_t* values) {       \
    avx512vbmi_bitunpack8_hi(input, values, W, 0);                                          \
}                                                                                           \
CQ_AVX512_VBMI_TARGET                                                                       \
void carquet_avx512vbmi_bitunpack32_##W##bit(const uint8_t* input, uint32_t* values) {      \
    avx512vbmi_bitunpack8_hi(input,         values,      W, 1);                             \
    avx512vbmi_bitunpack8_hi(input + W,     values + 8,  W, 1);                             \
    avx512vbmi_bitunpack8_hi(input + 2 * W, values + 16, W, 1);                             \
    avx512vbmi_bitunpack8_hi(input + 3 * W, values + 24, W, 0);                             \
}

CQVBMI_DEFINE_HI(26) CQVBMI_DEFINE_HI(27) CQVBMI_DEFINE_HI(28)
CQVBMI_DEFINE_HI(29) CQVBMI_DEFINE_HI(30) CQVBMI_DEFINE_HI(31)
#undef CQVBMI_DEFINE_HI

#else

#define CQVBMI_STUB_32(W)                                                                   \
void carquet_avx512vbmi_bitunpack32_##W##bit(const uint8_t* input, uint32_t* values) {      \
    carquet_avx512_bitunpack32_##W##bit(input, values);                                     \
}
CQVBMI_STUB_32(5)  CQVBMI_STUB_32(6)  CQVBMI_STUB_32(7)
CQVBMI_STUB_32(9)  CQVBMI_STUB_32(10) CQVBMI_STUB_32(11) CQVBMI_STUB_32(12)
CQVBMI_STUB_32(13) CQVBMI_STUB_32(14) CQVBMI_STUB_32(15)
CQVBMI_STUB_32(17) CQVBMI_STUB_32(18) CQVBMI_STUB_32(19) CQVBMI_STUB_32(20)
CQVBMI_STUB_32(21) CQVBMI_STUB_32(22) CQVBMI_STUB_32(23) CQVBMI_STUB_32(24)
CQVBMI_STUB_32(25)
#undef CQVBMI_STUB_32

static inline void avx512_hi_scalar8(const uint8_t* input, uint32_t* values, const int W) {
    uint8_t buf[40] = {0};
    memcpy(buf, input, (size_t)W);
    uint64_t mask = (1ULL << W) - 1ULL;
    for (int i = 0; i < 8; i++) {
        int bit_off = i * W;
        uint64_t bits;
        memcpy(&bits, buf + (bit_off >> 3), sizeof(bits));
        values[i] = (uint32_t)((bits >> (bit_off & 7)) & mask);
    }
}
#define CQVBMI_STUB_HI(W)                                                                   \
void carquet_avx512vbmi_bitunpack8_##W##bit(const uint8_t* input, uint32_t* values) {       \
    avx512_hi_scalar8(input, values, W);                                                    \
}                                                                                           \
void carquet_avx512vbmi_bitunpack32_##W##bit(const uint8_t* input, uint32_t* values) {      \
    avx512_hi_scalar8(input, values, W);                                                    \
    avx512_hi_scalar8(input + W, values + 8, W);                                            \
    avx512_hi_scalar8(input + 2 * W, values + 16, W);                                       \
    avx512_hi_scalar8(input + 3 * W, values + 24, W);                                       \
}
CQVBMI_STUB_HI(26) CQVBMI_STUB_HI(27) CQVBMI_STUB_HI(28)
CQVBMI_STUB_HI(29) CQVBMI_STUB_HI(30) CQVBMI_STUB_HI(31)
#undef CQVBMI_STUB_HI

#endif /* CQ_HAVE_AVX512_VBMI */

/* ============================================================================
 * Byte Stream Split - AVX-512 Optimized (64-value full-width + VBMI variants)
 * ============================================================================
 */

/* Helper macro: 4x4 transpose of 128-bit lanes across 4 ZMMs.
 * Input:  r0=[A0,A1,A2,A3], r1=[B0,B1,B2,B3], r2=[C0,C1,C2,C3], r3=[D0,D1,D2,D3]
 * Output: o0=[A0,B0,C0,D0], o1=[A1,B1,C1,D1], o2=[A2,B2,C2,D2], o3=[A3,B3,C3,D3] */
#define CQ_TRANSPOSE_4X4_128(r0, r1, r2, r3, o0, o1, o2, o3) do {          \
    __m512i _u0 = _mm512_shuffle_i32x4((r0), (r1), 0x44);                   \
    __m512i _u1 = _mm512_shuffle_i32x4((r0), (r1), 0xEE);                   \
    __m512i _u2 = _mm512_shuffle_i32x4((r2), (r3), 0x44);                   \
    __m512i _u3 = _mm512_shuffle_i32x4((r2), (r3), 0xEE);                   \
    (o0) = _mm512_shuffle_i32x4(_u0, _u2, 0x88);                            \
    (o1) = _mm512_shuffle_i32x4(_u0, _u2, 0xDD);                            \
    (o2) = _mm512_shuffle_i32x4(_u1, _u3, 0x88);                            \
    (o3) = _mm512_shuffle_i32x4(_u1, _u3, 0xDD);                            \
} while (0)

/**
 * Encode floats using byte stream split with AVX-512BW (non-VBMI).
 * Processes 64 floats (256 bytes) at a time with full 64-byte ZMM stores.
 */
void carquet_avx512_byte_stream_split_encode_float(
    const float* values,
    int64_t count,
    uint8_t* output) {

    const uint8_t* src = (const uint8_t*)values;
    int64_t i = 0;

    const __m512i intra_lane_shuf = _mm512_set_epi32(
        0x0F0B0703, 0x0E0A0602, 0x0D090501, 0x0C080400,
        0x0F0B0703, 0x0E0A0602, 0x0D090501, 0x0C080400,
        0x0F0B0703, 0x0E0A0602, 0x0D090501, 0x0C080400,
        0x0F0B0703, 0x0E0A0602, 0x0D090501, 0x0C080400);
    const __m512i cross_lane_perm = _mm512_set_epi32(
        15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);

    for (; i + 64 <= count; i += 64) {
        const uint8_t* p = src + i * 4;
        __m512i t0 = _mm512_permutexvar_epi32(cross_lane_perm,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 0)), intra_lane_shuf));
        __m512i t1 = _mm512_permutexvar_epi32(cross_lane_perm,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 64)), intra_lane_shuf));
        __m512i t2 = _mm512_permutexvar_epi32(cross_lane_perm,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 128)), intra_lane_shuf));
        __m512i t3 = _mm512_permutexvar_epi32(cross_lane_perm,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 192)), intra_lane_shuf));

        __m512i o0, o1, o2, o3;
        CQ_TRANSPOSE_4X4_128(t0, t1, t2, t3, o0, o1, o2, o3);

        _mm512_storeu_si512((void*)(output + 0 * count + i), o0);
        _mm512_storeu_si512((void*)(output + 1 * count + i), o1);
        _mm512_storeu_si512((void*)(output + 2 * count + i), o2);
        _mm512_storeu_si512((void*)(output + 3 * count + i), o3);
    }

    for (; i + 16 <= count; i += 16) {
        __m512i v = _mm512_loadu_si512((const void*)(src + i * 4));
        __m512i transposed = _mm512_permutexvar_epi32(
            cross_lane_perm, _mm512_shuffle_epi8(v, intra_lane_shuf));

        _mm_storeu_si128((__m128i*)(output + 0 * count + i), _mm512_castsi512_si128(transposed));
        _mm_storeu_si128((__m128i*)(output + 1 * count + i), _mm512_extracti32x4_epi32(transposed, 1));
        _mm_storeu_si128((__m128i*)(output + 2 * count + i), _mm512_extracti32x4_epi32(transposed, 2));
        _mm_storeu_si128((__m128i*)(output + 3 * count + i), _mm512_extracti32x4_epi32(transposed, 3));
    }

    for (; i < count; i++) {
        for (int b = 0; b < 4; b++) {
            output[b * count + i] = src[i * 4 + b];
        }
    }
}

/**
 * Decode byte stream split floats with AVX-512BW (non-VBMI).
 * Processes 64 floats (256 bytes) at a time with full 64-byte ZMM loads/stores.
 */
void carquet_avx512_byte_stream_split_decode_float(
    const uint8_t* data,
    int64_t count,
    float* values) {

    uint8_t* dst = (uint8_t*)values;
    int64_t i = 0;

    const __m512i cross_lane_inv = _mm512_set_epi32(
        15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
    const __m512i intra_lane_inv = _mm512_set_epi32(
        0x0F0B0703, 0x0E0A0602, 0x0D090501, 0x0C080400,
        0x0F0B0703, 0x0E0A0602, 0x0D090501, 0x0C080400,
        0x0F0B0703, 0x0E0A0602, 0x0D090501, 0x0C080400,
        0x0F0B0703, 0x0E0A0602, 0x0D090501, 0x0C080400);

    for (; i + 64 <= count; i += 64) {
        __m512i s0 = _mm512_loadu_si512((const void*)(data + 0 * count + i));
        __m512i s1 = _mm512_loadu_si512((const void*)(data + 1 * count + i));
        __m512i s2 = _mm512_loadu_si512((const void*)(data + 2 * count + i));
        __m512i s3 = _mm512_loadu_si512((const void*)(data + 3 * count + i));

        __m512i c0, c1, c2, c3;
        CQ_TRANSPOSE_4X4_128(s0, s1, s2, s3, c0, c1, c2, c3);

        uint8_t* p = dst + i * 4;
        _mm512_storeu_si512((void*)(p + 0),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi32(cross_lane_inv, c0), intra_lane_inv));
        _mm512_storeu_si512((void*)(p + 64),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi32(cross_lane_inv, c1), intra_lane_inv));
        _mm512_storeu_si512((void*)(p + 128),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi32(cross_lane_inv, c2), intra_lane_inv));
        _mm512_storeu_si512((void*)(p + 192),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi32(cross_lane_inv, c3), intra_lane_inv));
    }

    for (; i + 16 <= count; i += 16) {
        __m128i s0 = _mm_loadu_si128((const __m128i*)(data + 0 * count + i));
        __m128i s1 = _mm_loadu_si128((const __m128i*)(data + 1 * count + i));
        __m128i s2 = _mm_loadu_si128((const __m128i*)(data + 2 * count + i));
        __m128i s3 = _mm_loadu_si128((const __m128i*)(data + 3 * count + i));

        __m512i combined = _mm512_castsi128_si512(s0);
        combined = _mm512_inserti32x4(combined, s1, 1);
        combined = _mm512_inserti32x4(combined, s2, 2);
        combined = _mm512_inserti32x4(combined, s3, 3);

        __m512i result = _mm512_shuffle_epi8(
            _mm512_permutexvar_epi32(cross_lane_inv, combined), intra_lane_inv);
        _mm512_storeu_si512((void*)(dst + i * 4), result);
    }

    for (; i < count; i++) {
        for (int b = 0; b < 4; b++) {
            dst[i * 4 + b] = data[b * count + i];
        }
    }
}

/* Helper macro: 8x8 transpose of 64-bit qwords across 8 ZMMs (t0..t7 -> o0..o7).
 * Input:  t_r[q] = block(r, q) for r in 0..7, q in 0..7
 * Output: o_c[r] = block(r, c) for c in 0..7, r in 0..7 */
#define CQ_TRANSPOSE_8X8_64(t0, t1, t2, t3, t4, t5, t6, t7,                \
                             o0, o1, o2, o3, o4, o5, o6, o7) do {           \
    __m512i _a0 = _mm512_unpacklo_epi64((t0), (t1));                        \
    __m512i _a1 = _mm512_unpackhi_epi64((t0), (t1));                        \
    __m512i _a2 = _mm512_unpacklo_epi64((t2), (t3));                        \
    __m512i _a3 = _mm512_unpackhi_epi64((t2), (t3));                        \
    __m512i _a4 = _mm512_unpacklo_epi64((t4), (t5));                        \
    __m512i _a5 = _mm512_unpackhi_epi64((t4), (t5));                        \
    __m512i _a6 = _mm512_unpacklo_epi64((t6), (t7));                        \
    __m512i _a7 = _mm512_unpackhi_epi64((t6), (t7));                        \
    __m512i _b0 = _mm512_shuffle_i64x2(_a0, _a2, 0x44);                     \
    __m512i _b2 = _mm512_shuffle_i64x2(_a0, _a2, 0xEE);                     \
    __m512i _b4 = _mm512_shuffle_i64x2(_a4, _a6, 0x44);                     \
    __m512i _b6 = _mm512_shuffle_i64x2(_a4, _a6, 0xEE);                     \
    (o0) = _mm512_shuffle_i64x2(_b0, _b4, 0x88);                            \
    (o2) = _mm512_shuffle_i64x2(_b0, _b4, 0xDD);                            \
    (o4) = _mm512_shuffle_i64x2(_b2, _b6, 0x88);                            \
    (o6) = _mm512_shuffle_i64x2(_b2, _b6, 0xDD);                            \
    __m512i _b1 = _mm512_shuffle_i64x2(_a1, _a3, 0x44);                     \
    __m512i _b3 = _mm512_shuffle_i64x2(_a1, _a3, 0xEE);                     \
    __m512i _b5 = _mm512_shuffle_i64x2(_a5, _a7, 0x44);                     \
    __m512i _b7 = _mm512_shuffle_i64x2(_a5, _a7, 0xEE);                     \
    (o1) = _mm512_shuffle_i64x2(_b1, _b5, 0x88);                            \
    (o3) = _mm512_shuffle_i64x2(_b1, _b5, 0xDD);                            \
    (o5) = _mm512_shuffle_i64x2(_b3, _b7, 0x88);                            \
    (o7) = _mm512_shuffle_i64x2(_b3, _b7, 0xDD);                            \
} while (0)

/**
 * Encode doubles using byte stream split with AVX-512BW (non-VBMI).
 * Processes 64 doubles (512 bytes) at a time using vpshufb + vpermw + 8x8 qword transpose.
 */
void carquet_avx512_byte_stream_split_encode_double(
    const double* values,
    int64_t count,
    uint8_t* output) {

    const uint8_t* src = (const uint8_t*)values;
    int64_t i = 0;

    /* Per 128-bit lane (2 doubles): group byte b of both doubles into word b. */
    const __m512i by_plane_64 = _mm512_set_epi32(
        0x0F070E06, 0x0D050C04, 0x0B030A02, 0x09010800,
        0x0F070E06, 0x0D050C04, 0x0B030A02, 0x09010800,
        0x0F070E06, 0x0D050C04, 0x0B030A02, 0x09010800,
        0x0F070E06, 0x0D050C04, 0x0B030A02, 0x09010800);
    /* Gather the 4 words (2 bytes each) of stream b across the 4 lanes into qword b. */
    const __m512i perm_w_enc = _mm512_set_epi16(
        31, 23, 15, 7,  30, 22, 14, 6,
        29, 21, 13, 5,  28, 20, 12, 4,
        27, 19, 11, 3,  26, 18, 10, 2,
        25, 17,  9, 1,  24, 16,  8, 0);

    for (; i + 64 <= count; i += 64) {
        const uint8_t* p = src + i * 8;
        __m512i t0 = _mm512_permutexvar_epi16(perm_w_enc,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 0)), by_plane_64));
        __m512i t1 = _mm512_permutexvar_epi16(perm_w_enc,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 64)), by_plane_64));
        __m512i t2 = _mm512_permutexvar_epi16(perm_w_enc,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 128)), by_plane_64));
        __m512i t3 = _mm512_permutexvar_epi16(perm_w_enc,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 192)), by_plane_64));
        __m512i t4 = _mm512_permutexvar_epi16(perm_w_enc,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 256)), by_plane_64));
        __m512i t5 = _mm512_permutexvar_epi16(perm_w_enc,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 320)), by_plane_64));
        __m512i t6 = _mm512_permutexvar_epi16(perm_w_enc,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 384)), by_plane_64));
        __m512i t7 = _mm512_permutexvar_epi16(perm_w_enc,
            _mm512_shuffle_epi8(_mm512_loadu_si512((const void*)(p + 448)), by_plane_64));

        __m512i o0, o1, o2, o3, o4, o5, o6, o7;
        CQ_TRANSPOSE_8X8_64(t0, t1, t2, t3, t4, t5, t6, t7,
                            o0, o1, o2, o3, o4, o5, o6, o7);

        _mm512_storeu_si512((void*)(output + 0 * count + i), o0);
        _mm512_storeu_si512((void*)(output + 1 * count + i), o1);
        _mm512_storeu_si512((void*)(output + 2 * count + i), o2);
        _mm512_storeu_si512((void*)(output + 3 * count + i), o3);
        _mm512_storeu_si512((void*)(output + 4 * count + i), o4);
        _mm512_storeu_si512((void*)(output + 5 * count + i), o5);
        _mm512_storeu_si512((void*)(output + 6 * count + i), o6);
        _mm512_storeu_si512((void*)(output + 7 * count + i), o7);
    }

    for (; i + 8 <= count; i += 8) {
        __m512i v = _mm512_loadu_si512((const void*)(src + i * 8));
        __m512i transposed = _mm512_permutexvar_epi16(
            perm_w_enc, _mm512_shuffle_epi8(v, by_plane_64));

        __m128i lane0 = _mm512_castsi512_si128(transposed);
        __m128i lane1 = _mm512_extracti32x4_epi32(transposed, 1);
        __m128i lane2 = _mm512_extracti32x4_epi32(transposed, 2);
        __m128i lane3 = _mm512_extracti32x4_epi32(transposed, 3);
        _mm_storel_epi64((__m128i*)(output + 0 * count + i), lane0);
        _mm_storel_epi64((__m128i*)(output + 1 * count + i), _mm_srli_si128(lane0, 8));
        _mm_storel_epi64((__m128i*)(output + 2 * count + i), lane1);
        _mm_storel_epi64((__m128i*)(output + 3 * count + i), _mm_srli_si128(lane1, 8));
        _mm_storel_epi64((__m128i*)(output + 4 * count + i), lane2);
        _mm_storel_epi64((__m128i*)(output + 5 * count + i), _mm_srli_si128(lane2, 8));
        _mm_storel_epi64((__m128i*)(output + 6 * count + i), lane3);
        _mm_storel_epi64((__m128i*)(output + 7 * count + i), _mm_srli_si128(lane3, 8));
    }

    for (; i < count; i++) {
        for (int b = 0; b < 8; b++) {
            output[b * count + i] = src[i * 8 + b];
        }
    }
}

/**
 * Decode byte stream split doubles with AVX-512BW (non-VBMI).
 * Processes 64 doubles (512 bytes) at a time using 8x8 qword transpose + vpermw + vpshufb.
 */
void carquet_avx512_byte_stream_split_decode_double(
    const uint8_t* data,
    int64_t count,
    double* values) {

    uint8_t* dst = (uint8_t*)values;
    int64_t i = 0;

    /* Inverse of perm_w_enc: place stream b's word for lane L at word (8*L + b). */
    const __m512i perm_w_dec = _mm512_set_epi16(
        31, 27, 23, 19, 15, 11, 7, 3,
        30, 26, 22, 18, 14, 10, 6, 2,
        29, 25, 21, 17, 13,  9, 5, 1,
        28, 24, 20, 16, 12,  8, 4, 0);
    /* Inverse of by_plane_64: de-interleave 2 doubles within each 128-bit lane. */
    const __m512i inv_by_plane_64 = _mm512_set_epi32(
        0x0F0D0B09, 0x07050301, 0x0E0C0A08, 0x06040200,
        0x0F0D0B09, 0x07050301, 0x0E0C0A08, 0x06040200,
        0x0F0D0B09, 0x07050301, 0x0E0C0A08, 0x06040200,
        0x0F0D0B09, 0x07050301, 0x0E0C0A08, 0x06040200);

    for (; i + 64 <= count; i += 64) {
        __m512i s0 = _mm512_loadu_si512((const void*)(data + 0 * count + i));
        __m512i s1 = _mm512_loadu_si512((const void*)(data + 1 * count + i));
        __m512i s2 = _mm512_loadu_si512((const void*)(data + 2 * count + i));
        __m512i s3 = _mm512_loadu_si512((const void*)(data + 3 * count + i));
        __m512i s4 = _mm512_loadu_si512((const void*)(data + 4 * count + i));
        __m512i s5 = _mm512_loadu_si512((const void*)(data + 5 * count + i));
        __m512i s6 = _mm512_loadu_si512((const void*)(data + 6 * count + i));
        __m512i s7 = _mm512_loadu_si512((const void*)(data + 7 * count + i));

        __m512i c0, c1, c2, c3, c4, c5, c6, c7;
        CQ_TRANSPOSE_8X8_64(s0, s1, s2, s3, s4, s5, s6, s7,
                            c0, c1, c2, c3, c4, c5, c6, c7);

        uint8_t* p = dst + i * 8;
        _mm512_storeu_si512((void*)(p + 0),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi16(perm_w_dec, c0), inv_by_plane_64));
        _mm512_storeu_si512((void*)(p + 64),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi16(perm_w_dec, c1), inv_by_plane_64));
        _mm512_storeu_si512((void*)(p + 128),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi16(perm_w_dec, c2), inv_by_plane_64));
        _mm512_storeu_si512((void*)(p + 192),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi16(perm_w_dec, c3), inv_by_plane_64));
        _mm512_storeu_si512((void*)(p + 256),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi16(perm_w_dec, c4), inv_by_plane_64));
        _mm512_storeu_si512((void*)(p + 320),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi16(perm_w_dec, c5), inv_by_plane_64));
        _mm512_storeu_si512((void*)(p + 384),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi16(perm_w_dec, c6), inv_by_plane_64));
        _mm512_storeu_si512((void*)(p + 448),
            _mm512_shuffle_epi8(_mm512_permutexvar_epi16(perm_w_dec, c7), inv_by_plane_64));
    }

    for (; i + 8 <= count; i += 8) {
        __m128i p01 = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i*)(data + 0 * count + i)),
            _mm_loadl_epi64((const __m128i*)(data + 1 * count + i)));
        __m128i p23 = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i*)(data + 2 * count + i)),
            _mm_loadl_epi64((const __m128i*)(data + 3 * count + i)));
        __m128i p45 = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i*)(data + 4 * count + i)),
            _mm_loadl_epi64((const __m128i*)(data + 5 * count + i)));
        __m128i p67 = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i*)(data + 6 * count + i)),
            _mm_loadl_epi64((const __m128i*)(data + 7 * count + i)));

        __m512i combined = _mm512_castsi128_si512(p01);
        combined = _mm512_inserti32x4(combined, p23, 1);
        combined = _mm512_inserti32x4(combined, p45, 2);
        combined = _mm512_inserti32x4(combined, p67, 3);

        __m512i out = _mm512_shuffle_epi8(
            _mm512_permutexvar_epi16(perm_w_dec, combined), inv_by_plane_64);
        _mm512_storeu_si512((void*)(dst + i * 8), out);
    }

    for (; i < count; i++) {
        for (int b = 0; b < 8; b++) {
            dst[i * 8 + b] = data[b * count + i];
        }
    }
}

#if CQ_HAVE_AVX512_VBMI

/**
 * VBMI float BSS encode: 64 floats per step via vpermb + 4x4 128-bit transpose.
 */
CQ_AVX512_VBMI_TARGET
void carquet_avx512vbmi_byte_stream_split_encode_float(
    const float* values,
    int64_t count,
    uint8_t* output) {

    const uint8_t* src = (const uint8_t*)values;
    int64_t i = 0;

    const __m512i perm_all = _mm512_set_epi32(
        0x3F3B3733, 0x2F2B2723, 0x1F1B1713, 0x0F0B0703,
        0x3E3A3632, 0x2E2A2622, 0x1E1A1612, 0x0E0A0602,
        0x3D393531, 0x2D292521, 0x1D191511, 0x0D090501,
        0x3C383430, 0x2C282420, 0x1C181410, 0x0C080400);

    for (; i + 64 <= count; i += 64) {
        const uint8_t* p = src + i * 4;
        __m512i t0 = _mm512_permutexvar_epi8(perm_all, _mm512_loadu_si512((const void*)(p + 0)));
        __m512i t1 = _mm512_permutexvar_epi8(perm_all, _mm512_loadu_si512((const void*)(p + 64)));
        __m512i t2 = _mm512_permutexvar_epi8(perm_all, _mm512_loadu_si512((const void*)(p + 128)));
        __m512i t3 = _mm512_permutexvar_epi8(perm_all, _mm512_loadu_si512((const void*)(p + 192)));

        __m512i o0, o1, o2, o3;
        CQ_TRANSPOSE_4X4_128(t0, t1, t2, t3, o0, o1, o2, o3);

        _mm512_storeu_si512((void*)(output + 0 * count + i), o0);
        _mm512_storeu_si512((void*)(output + 1 * count + i), o1);
        _mm512_storeu_si512((void*)(output + 2 * count + i), o2);
        _mm512_storeu_si512((void*)(output + 3 * count + i), o3);
    }

    for (; i + 16 <= count; i += 16) {
        __m512i v = _mm512_loadu_si512((const void*)(src + i * 4));
        __m512i transposed = _mm512_permutexvar_epi8(perm_all, v);

        _mm_storeu_si128((__m128i*)(output + 0 * count + i), _mm512_castsi512_si128(transposed));
        _mm_storeu_si128((__m128i*)(output + 1 * count + i), _mm512_extracti32x4_epi32(transposed, 1));
        _mm_storeu_si128((__m128i*)(output + 2 * count + i), _mm512_extracti32x4_epi32(transposed, 2));
        _mm_storeu_si128((__m128i*)(output + 3 * count + i), _mm512_extracti32x4_epi32(transposed, 3));
    }

    for (; i < count; i++) {
        for (int b = 0; b < 4; b++) {
            output[b * count + i] = src[i * 4 + b];
        }
    }
}

/**
 * VBMI float BSS decode: 64 floats per step via 4x4 128-bit transpose + vpermb.
 */
CQ_AVX512_VBMI_TARGET
void carquet_avx512vbmi_byte_stream_split_decode_float(
    const uint8_t* data,
    int64_t count,
    float* values) {

    uint8_t* dst = (uint8_t*)values;
    int64_t i = 0;

    const __m512i perm = _mm512_set_epi32(
        0x3F2F1F0F, 0x3E2E1E0E, 0x3D2D1D0D, 0x3C2C1C0C,
        0x3B2B1B0B, 0x3A2A1A0A, 0x39291909, 0x38281808,
        0x37271707, 0x36261606, 0x35251505, 0x34241404,
        0x33231303, 0x32221202, 0x31211101, 0x30201000);

    for (; i + 64 <= count; i += 64) {
        __m512i s0 = _mm512_loadu_si512((const void*)(data + 0 * count + i));
        __m512i s1 = _mm512_loadu_si512((const void*)(data + 1 * count + i));
        __m512i s2 = _mm512_loadu_si512((const void*)(data + 2 * count + i));
        __m512i s3 = _mm512_loadu_si512((const void*)(data + 3 * count + i));

        __m512i c0, c1, c2, c3;
        CQ_TRANSPOSE_4X4_128(s0, s1, s2, s3, c0, c1, c2, c3);

        uint8_t* p = dst + i * 4;
        _mm512_storeu_si512((void*)(p + 0),   _mm512_permutexvar_epi8(perm, c0));
        _mm512_storeu_si512((void*)(p + 64),  _mm512_permutexvar_epi8(perm, c1));
        _mm512_storeu_si512((void*)(p + 128), _mm512_permutexvar_epi8(perm, c2));
        _mm512_storeu_si512((void*)(p + 192), _mm512_permutexvar_epi8(perm, c3));
    }

    for (; i + 16 <= count; i += 16) {
        __m128i s0 = _mm_loadu_si128((const __m128i*)(data + 0 * count + i));
        __m128i s1 = _mm_loadu_si128((const __m128i*)(data + 1 * count + i));
        __m128i s2 = _mm_loadu_si128((const __m128i*)(data + 2 * count + i));
        __m128i s3 = _mm_loadu_si128((const __m128i*)(data + 3 * count + i));

        __m512i combined = _mm512_castsi128_si512(s0);
        combined = _mm512_inserti32x4(combined, s1, 1);
        combined = _mm512_inserti32x4(combined, s2, 2);
        combined = _mm512_inserti32x4(combined, s3, 3);

        _mm512_storeu_si512((void*)(dst + i * 4), _mm512_permutexvar_epi8(perm, combined));
    }

    for (; i < count; i++) {
        for (int b = 0; b < 4; b++) {
            dst[i * 4 + b] = data[b * count + i];
        }
    }
}

/**
 * VBMI double BSS encode: 64 doubles per step via vpermb + 8x8 qword transpose.
 */
CQ_AVX512_VBMI_TARGET
void carquet_avx512vbmi_byte_stream_split_encode_double(
    const double* values,
    int64_t count,
    uint8_t* output) {

    const uint8_t* src = (const uint8_t*)values;
    int64_t i = 0;

    const __m512i perm = _mm512_set_epi32(
        0x3F372F27, 0x1F170F07,
        0x3E362E26, 0x1E160E06,
        0x3D352D25, 0x1D150D05,
        0x3C342C24, 0x1C140C04,
        0x3B332B23, 0x1B130B03,
        0x3A322A22, 0x1A120A02,
        0x39312921, 0x19110901,
        0x38302820, 0x18100800);

    for (; i + 64 <= count; i += 64) {
        const uint8_t* p = src + i * 8;
        __m512i t0 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512((const void*)(p + 0)));
        __m512i t1 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512((const void*)(p + 64)));
        __m512i t2 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512((const void*)(p + 128)));
        __m512i t3 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512((const void*)(p + 192)));
        __m512i t4 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512((const void*)(p + 256)));
        __m512i t5 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512((const void*)(p + 320)));
        __m512i t6 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512((const void*)(p + 384)));
        __m512i t7 = _mm512_permutexvar_epi8(perm, _mm512_loadu_si512((const void*)(p + 448)));

        __m512i o0, o1, o2, o3, o4, o5, o6, o7;
        CQ_TRANSPOSE_8X8_64(t0, t1, t2, t3, t4, t5, t6, t7,
                            o0, o1, o2, o3, o4, o5, o6, o7);

        _mm512_storeu_si512((void*)(output + 0 * count + i), o0);
        _mm512_storeu_si512((void*)(output + 1 * count + i), o1);
        _mm512_storeu_si512((void*)(output + 2 * count + i), o2);
        _mm512_storeu_si512((void*)(output + 3 * count + i), o3);
        _mm512_storeu_si512((void*)(output + 4 * count + i), o4);
        _mm512_storeu_si512((void*)(output + 5 * count + i), o5);
        _mm512_storeu_si512((void*)(output + 6 * count + i), o6);
        _mm512_storeu_si512((void*)(output + 7 * count + i), o7);
    }

    for (; i + 8 <= count; i += 8) {
        __m512i v = _mm512_loadu_si512((const void*)(src + i * 8));
        __m512i transposed = _mm512_permutexvar_epi8(perm, v);

        __m128i lane0 = _mm512_castsi512_si128(transposed);
        __m128i lane1 = _mm512_extracti32x4_epi32(transposed, 1);
        __m128i lane2 = _mm512_extracti32x4_epi32(transposed, 2);
        __m128i lane3 = _mm512_extracti32x4_epi32(transposed, 3);
        _mm_storel_epi64((__m128i*)(output + 0 * count + i), lane0);
        _mm_storel_epi64((__m128i*)(output + 1 * count + i), _mm_srli_si128(lane0, 8));
        _mm_storel_epi64((__m128i*)(output + 2 * count + i), lane1);
        _mm_storel_epi64((__m128i*)(output + 3 * count + i), _mm_srli_si128(lane1, 8));
        _mm_storel_epi64((__m128i*)(output + 4 * count + i), lane2);
        _mm_storel_epi64((__m128i*)(output + 5 * count + i), _mm_srli_si128(lane2, 8));
        _mm_storel_epi64((__m128i*)(output + 6 * count + i), lane3);
        _mm_storel_epi64((__m128i*)(output + 7 * count + i), _mm_srli_si128(lane3, 8));
    }

    for (; i < count; i++) {
        for (int b = 0; b < 8; b++) {
            output[b * count + i] = src[i * 8 + b];
        }
    }
}

/**
 * VBMI double BSS decode: 64 doubles per step via 8x8 qword transpose + vpermb.
 */
CQ_AVX512_VBMI_TARGET
void carquet_avx512vbmi_byte_stream_split_decode_double(
    const uint8_t* data,
    int64_t count,
    double* values) {

    uint8_t* dst = (uint8_t*)values;
    int64_t i = 0;

    const __m512i perm = _mm512_set_epi32(
        0x3F372F27, 0x1F170F07,
        0x3E362E26, 0x1E160E06,
        0x3D352D25, 0x1D150D05,
        0x3C342C24, 0x1C140C04,
        0x3B332B23, 0x1B130B03,
        0x3A322A22, 0x1A120A02,
        0x39312921, 0x19110901,
        0x38302820, 0x18100800);

    for (; i + 64 <= count; i += 64) {
        __m512i s0 = _mm512_loadu_si512((const void*)(data + 0 * count + i));
        __m512i s1 = _mm512_loadu_si512((const void*)(data + 1 * count + i));
        __m512i s2 = _mm512_loadu_si512((const void*)(data + 2 * count + i));
        __m512i s3 = _mm512_loadu_si512((const void*)(data + 3 * count + i));
        __m512i s4 = _mm512_loadu_si512((const void*)(data + 4 * count + i));
        __m512i s5 = _mm512_loadu_si512((const void*)(data + 5 * count + i));
        __m512i s6 = _mm512_loadu_si512((const void*)(data + 6 * count + i));
        __m512i s7 = _mm512_loadu_si512((const void*)(data + 7 * count + i));

        __m512i c0, c1, c2, c3, c4, c5, c6, c7;
        CQ_TRANSPOSE_8X8_64(s0, s1, s2, s3, s4, s5, s6, s7,
                            c0, c1, c2, c3, c4, c5, c6, c7);

        uint8_t* p = dst + i * 8;
        _mm512_storeu_si512((void*)(p + 0),   _mm512_permutexvar_epi8(perm, c0));
        _mm512_storeu_si512((void*)(p + 64),  _mm512_permutexvar_epi8(perm, c1));
        _mm512_storeu_si512((void*)(p + 128), _mm512_permutexvar_epi8(perm, c2));
        _mm512_storeu_si512((void*)(p + 192), _mm512_permutexvar_epi8(perm, c3));
        _mm512_storeu_si512((void*)(p + 256), _mm512_permutexvar_epi8(perm, c4));
        _mm512_storeu_si512((void*)(p + 320), _mm512_permutexvar_epi8(perm, c5));
        _mm512_storeu_si512((void*)(p + 384), _mm512_permutexvar_epi8(perm, c6));
        _mm512_storeu_si512((void*)(p + 448), _mm512_permutexvar_epi8(perm, c7));
    }

    for (; i + 8 <= count; i += 8) {
        __m128i p01 = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i*)(data + 0 * count + i)),
            _mm_loadl_epi64((const __m128i*)(data + 1 * count + i)));
        __m128i p23 = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i*)(data + 2 * count + i)),
            _mm_loadl_epi64((const __m128i*)(data + 3 * count + i)));
        __m128i p45 = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i*)(data + 4 * count + i)),
            _mm_loadl_epi64((const __m128i*)(data + 5 * count + i)));
        __m128i p67 = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i*)(data + 6 * count + i)),
            _mm_loadl_epi64((const __m128i*)(data + 7 * count + i)));

        __m512i combined = _mm512_castsi128_si512(p01);
        combined = _mm512_inserti32x4(combined, p23, 1);
        combined = _mm512_inserti32x4(combined, p45, 2);
        combined = _mm512_inserti32x4(combined, p67, 3);

        _mm512_storeu_si512((void*)(dst + i * 8), _mm512_permutexvar_epi8(perm, combined));
    }

    for (; i < count; i++) {
        for (int b = 0; b < 8; b++) {
            dst[i * 8 + b] = data[b * count + i];
        }
    }
}

#else

void carquet_avx512vbmi_byte_stream_split_encode_float(
    const float* values, int64_t count, uint8_t* output) {
    carquet_avx512_byte_stream_split_encode_float(values, count, output);
}
void carquet_avx512vbmi_byte_stream_split_decode_float(
    const uint8_t* data, int64_t count, float* values) {
    carquet_avx512_byte_stream_split_decode_float(data, count, values);
}
void carquet_avx512vbmi_byte_stream_split_encode_double(
    const double* values, int64_t count, uint8_t* output) {
    carquet_avx512_byte_stream_split_encode_double(values, count, output);
}
void carquet_avx512vbmi_byte_stream_split_decode_double(
    const uint8_t* data, int64_t count, double* values) {
    carquet_avx512_byte_stream_split_decode_double(data, count, values);
}

#endif /* CQ_HAVE_AVX512_VBMI */

#undef CQ_TRANSPOSE_8X8_64
#undef CQ_TRANSPOSE_4X4_128

/* ============================================================================
 * Delta Decoding - AVX-512 Optimized (Prefix Sum)
 * ============================================================================
 */

/**
 * Apply prefix sum (cumulative sum) to int32 array using AVX-512.
 * Uses 1-cycle intra-lane shifts + 2 cross-lane permutes and keeps the
 * running sum in a ZMM register (eliminating the store-to-load forwarding stall).
 */
void carquet_avx512_prefix_sum_i32(int32_t* values, int64_t count, int32_t initial) {
    uint32_t sum = (uint32_t)initial;
    int64_t i = 0;

    if (count >= 16) {
        const __m512i idx_4 = _mm512_set_epi32(
            11, 11, 11, 11, 0, 0, 0, 0, 3, 3, 3, 3, 0, 0, 0, 0);
        const __m512i idx_8 = _mm512_set1_epi32(7);
        const __m512i idx_15 = _mm512_set1_epi32(15);
        __m512i carry = _mm512_set1_epi32((int32_t)sum);

        for (; i + 16 <= count; i += 16) {
            __m512i v = _mm512_loadu_si512((const void*)(values + i));
            /* Intra-128-bit-lane prefix sum (1-cycle shifts) */
            v = _mm512_add_epi32(v, _mm512_bslli_epi128(v, 4));
            v = _mm512_add_epi32(v, _mm512_bslli_epi128(v, 8));
            /* Add lane 0 total to lane 1, and lane 2 total to lane 3 */
            v = _mm512_add_epi32(v, _mm512_maskz_permutexvar_epi32(0xF0F0, idx_4, v));
            /* Add element 7 to elements 8..15 */
            v = _mm512_add_epi32(v, _mm512_maskz_permutexvar_epi32(0xFF00, idx_8, v));
            /* Add running carry and broadcast element 15 as next carry */
            v = _mm512_add_epi32(v, carry);
            _mm512_storeu_si512((void*)(values + i), v);
            carry = _mm512_permutexvar_epi32(idx_15, v);
        }
        sum = (uint32_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(carry));
    }

    for (; i < count; i++) {
        sum += (uint32_t)values[i];
        values[i] = (int32_t)sum;
    }
}

/**
 * Apply prefix sum to int64 array using AVX-512.
 */
void carquet_avx512_prefix_sum_i64(int64_t* values, int64_t count, int64_t initial) {
    uint64_t sum = (uint64_t)initial;
    int64_t i = 0;

    if (count >= 8) {
        const __m512i idx_2 = _mm512_set_epi64(5, 5, 0, 0, 1, 1, 0, 0);
        const __m512i idx_4 = _mm512_set1_epi64(3);
        const __m512i idx_7 = _mm512_set1_epi64(7);
        __m512i carry = _mm512_set1_epi64((int64_t)sum);

        for (; i + 8 <= count; i += 8) {
            __m512i v = _mm512_loadu_si512((const void*)(values + i));
            v = _mm512_add_epi64(v, _mm512_bslli_epi128(v, 8));
            v = _mm512_add_epi64(v, _mm512_maskz_permutexvar_epi64(0xCC, idx_2, v));
            v = _mm512_add_epi64(v, _mm512_maskz_permutexvar_epi64(0xF0, idx_4, v));
            v = _mm512_add_epi64(v, carry);
            _mm512_storeu_si512((void*)(values + i), v);
            carry = _mm512_permutexvar_epi64(idx_7, v);
        }
        sum = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(carry));
    }

    for (; i < count; i++) {
        sum += (uint64_t)values[i];
        values[i] = (int64_t)sum;
    }
}

/* ============================================================================
 * Dictionary Gather - AVX-512 Optimized
 * ============================================================================
 */

/**
 * Gather int32 values from dictionary using AVX-512 gather instructions.
 */
void carquet_avx512_gather_i32(const int32_t* dict, const uint32_t* indices,
                               int64_t count, int32_t* output) {
    int64_t i = 0;

    /* Process 16 at a time using AVX-512 gather */
    for (; i + 16 <= count; i += 16) {
        __m512i idx = _mm512_loadu_si512((const __m512i*)(indices + i));
        __m512i result = _mm512_i32gather_epi32(idx, dict, 4);
        _mm512_storeu_si512((__m512i*)(output + i), result);
    }

    /* Handle remaining with AVX2 */
    for (; i + 8 <= count; i += 8) {
        __m256i idx = _mm256_loadu_si256((const __m256i*)(indices + i));
        __m256i result = _mm256_i32gather_epi32(dict, idx, 4);
        _mm256_storeu_si256((__m256i*)(output + i), result);
    }

    /* Handle remaining */
    for (; i < count; i++) {
        output[i] = cq_loadu(dict + (indices[i]));
    }
}

/**
 * Gather int64 values from dictionary using AVX-512 gather instructions.
 */
void carquet_avx512_gather_i64(const int64_t* dict, const uint32_t* indices,
                               int64_t count, int64_t* output) {
    int64_t i = 0;

    /* Process 8 at a time using AVX-512 gather */
    for (; i + 8 <= count; i += 8) {
        __m256i idx = _mm256_loadu_si256((const __m256i*)(indices + i));
        __m512i result = _mm512_i32gather_epi64(idx, dict, 8);
        _mm512_storeu_si512((__m512i*)(output + i), result);
    }

    /* Handle remaining */
    for (; i < count; i++) {
        output[i] = cq_loadu(dict + (indices[i]));
    }
}

/**
 * Gather float values from dictionary using AVX-512 gather instructions.
 * Note: float and int32 are both 4 bytes, so we reuse gather_i32 via cast.
 */
void carquet_avx512_gather_float(const float* dict, const uint32_t* indices,
                                  int64_t count, float* output) {
    /* Data movement doesn't care about type - reuse int32 implementation */
    carquet_avx512_gather_i32((const int32_t*)dict, indices, count, (int32_t*)output);
}

/**
 * Gather double values from dictionary using AVX-512 gather instructions.
 * Note: double and int64 are both 8 bytes, so we reuse gather_i64 via cast.
 */
void carquet_avx512_gather_double(const double* dict, const uint32_t* indices,
                                   int64_t count, double* output) {
    /* Data movement doesn't care about type - reuse int64 implementation */
    carquet_avx512_gather_i64((const int64_t*)dict, indices, count, (int64_t*)output);
}

bool carquet_avx512_checked_gather_i32(const int32_t* dict, int32_t dict_count,
                                        const uint32_t* indices, int64_t count,
                                        int32_t* output) {
    int64_t i = 0;
    __m512i limit = _mm512_set1_epi32(dict_count);

    for (; i + 16 <= count; i += 16) {
        __m512i idx = _mm512_loadu_si512((const void*)(indices + i));
        __mmask16 valid = _mm512_cmp_epu32_mask(idx, limit, _MM_CMPINT_LT);
        if (valid != 0xFFFFu) {
            return false;
        }
        __m512i result = _mm512_i32gather_epi32(idx, dict, 4);
        _mm512_storeu_si512((void*)(output + i), result);
    }

    for (; i < count; i++) {
        uint32_t idx = indices[i];
        if (idx >= (uint32_t)dict_count) {
            return false;
        }
        output[i] = cq_loadu(dict + (idx));
    }

    return true;
}

bool carquet_avx512_checked_gather_i64(const int64_t* dict, int32_t dict_count,
                                        const uint32_t* indices, int64_t count,
                                        int64_t* output) {
    int64_t i = 0;
    __m256i limit = _mm256_set1_epi32(dict_count);

    for (; i + 8 <= count; i += 8) {
        __m256i idx = _mm256_loadu_si256((const __m256i*)(indices + i));
        __mmask8 valid = _mm256_cmp_epu32_mask(idx, limit, _MM_CMPINT_LT);
        if (valid != 0xFFu) {
            return false;
        }
        __m512i result = _mm512_i32gather_epi64(idx, dict, 8);
        _mm512_storeu_si512((void*)(output + i), result);
    }

    for (; i < count; i++) {
        uint32_t idx = indices[i];
        if (idx >= (uint32_t)dict_count) {
            return false;
        }
        output[i] = cq_loadu(dict + (idx));
    }

    return true;
}

bool carquet_avx512_checked_gather_float(const float* dict, int32_t dict_count,
                                          const uint32_t* indices, int64_t count,
                                          float* output) {
    return carquet_avx512_checked_gather_i32(
        (const int32_t*)dict, dict_count, indices, count, (int32_t*)output);
}

bool carquet_avx512_checked_gather_double(const double* dict, int32_t dict_count,
                                           const uint32_t* indices, int64_t count,
                                           double* output) {
    return carquet_avx512_checked_gather_i64(
        (const int64_t*)dict, dict_count, indices, count, (int64_t*)output);
}

/* ============================================================================
 * Memcpy/Memset - AVX-512 Optimized
 * ============================================================================
 */

/**
 * Fast memset for large buffers using AVX-512.
 */
void carquet_avx512_memset(void* dest, uint8_t value, size_t n) {
    uint8_t* d = (uint8_t*)dest;
    __m512i v = _mm512_set1_epi8((char)value);

    while (n >= 256) {
        _mm512_storeu_si512((__m512i*)(d + 0), v);
        _mm512_storeu_si512((__m512i*)(d + 64), v);
        _mm512_storeu_si512((__m512i*)(d + 128), v);
        _mm512_storeu_si512((__m512i*)(d + 192), v);
        d += 256;
        n -= 256;
    }

    while (n >= 64) {
        _mm512_storeu_si512((__m512i*)d, v);
        d += 64;
        n -= 64;
    }

    /* Handle tail with AVX2/SSE */
    __m256i v256 = _mm256_set1_epi8((char)value);
    while (n >= 32) {
        _mm256_storeu_si256((__m256i*)d, v256);
        d += 32;
        n -= 32;
    }

    __m128i v128 = _mm_set1_epi8((char)value);
    while (n >= 16) {
        _mm_storeu_si128((__m128i*)d, v128);
        d += 16;
        n -= 16;
    }

    while (n > 0) {
        *d++ = value;
        n--;
    }
}

/**
 * Fast memcpy for large buffers using AVX-512.
 */
void carquet_avx512_memcpy(void* dest, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dest;
    const uint8_t* s = (const uint8_t*)src;

    while (n >= 256) {
        __m512i v0 = _mm512_loadu_si512((const __m512i*)(s + 0));
        __m512i v1 = _mm512_loadu_si512((const __m512i*)(s + 64));
        __m512i v2 = _mm512_loadu_si512((const __m512i*)(s + 128));
        __m512i v3 = _mm512_loadu_si512((const __m512i*)(s + 192));
        _mm512_storeu_si512((__m512i*)(d + 0), v0);
        _mm512_storeu_si512((__m512i*)(d + 64), v1);
        _mm512_storeu_si512((__m512i*)(d + 128), v2);
        _mm512_storeu_si512((__m512i*)(d + 192), v3);
        d += 256;
        s += 256;
        n -= 256;
    }

    while (n >= 64) {
        _mm512_storeu_si512((__m512i*)d, _mm512_loadu_si512((const __m512i*)s));
        d += 64;
        s += 64;
        n -= 64;
    }

    while (n >= 32) {
        _mm256_storeu_si256((__m256i*)d, _mm256_loadu_si256((const __m256i*)s));
        d += 32;
        s += 32;
        n -= 32;
    }

    while (n >= 16) {
        _mm_storeu_si128((__m128i*)d, _mm_loadu_si128((const __m128i*)s));
        d += 16;
        s += 16;
        n -= 16;
    }

    while (n > 0) {
        *d++ = *s++;
        n--;
    }
}

void carquet_avx512_match_copy(uint8_t* dst, const uint8_t* src, size_t len, size_t offset) {
    if (offset >= 64) {
        while (len >= 64) {
            _mm512_storeu_si512((void*)dst, _mm512_loadu_si512((const void*)src));
            dst += 64;
            src += 64;
            len -= 64;
        }
        while (len >= 32) {
            _mm256_storeu_si256((__m256i*)dst, _mm256_loadu_si256((const __m256i*)src));
            dst += 32;
            src += 32;
            len -= 32;
        }
        while (len >= 16) {
            _mm_storeu_si128((__m128i*)dst, _mm_loadu_si128((const __m128i*)src));
            dst += 16;
            src += 16;
            len -= 16;
        }
    } else if (offset >= 32) {
        while (len >= 32) {
            _mm256_storeu_si256((__m256i*)dst, _mm256_loadu_si256((const __m256i*)src));
            dst += 32;
            src += 32;
            len -= 32;
        }
        while (len >= 16) {
            _mm_storeu_si128((__m128i*)dst, _mm_loadu_si128((const __m128i*)src));
            dst += 16;
            src += 16;
            len -= 16;
        }
    } else if (offset >= 16) {
        while (len >= 16) {
            _mm_storeu_si128((__m128i*)dst, _mm_loadu_si128((const __m128i*)src));
            dst += 16;
            src += 16;
            len -= 16;
        }
    } else if (offset == 1) {
        __m512i v = _mm512_set1_epi8((char)*src);
        while (len >= 64) {
            _mm512_storeu_si512((void*)dst, v);
            dst += 64;
            len -= 64;
        }
        while (len >= 16) {
            _mm_storeu_si128((__m128i*)dst, _mm512_castsi512_si128(v));
            dst += 16;
            len -= 16;
        }
    } else if (offset == 2) {
        uint16_t pattern;
        memcpy(&pattern, src, sizeof(pattern));
        __m512i v = _mm512_set1_epi16((short)pattern);
        while (len >= 64) {
            _mm512_storeu_si512((void*)dst, v);
            dst += 64;
            len -= 64;
        }
        while (len >= 16) {
            _mm_storeu_si128((__m128i*)dst, _mm512_castsi512_si128(v));
            dst += 16;
            len -= 16;
        }
        while (len >= 2) {
            memcpy(dst, &pattern, sizeof(pattern));
            dst += 2;
            len -= 2;
        }
        if (len) *dst = (uint8_t)pattern;
        return;
    } else if (offset == 4) {
        uint32_t pattern;
        memcpy(&pattern, src, sizeof(pattern));
        __m512i v = _mm512_set1_epi32((int32_t)pattern);
        while (len >= 64) {
            _mm512_storeu_si512((void*)dst, v);
            dst += 64;
            len -= 64;
        }
        while (len >= 16) {
            _mm_storeu_si128((__m128i*)dst, _mm512_castsi512_si128(v));
            dst += 16;
            len -= 16;
        }
    } else if (offset == 8) {
        uint64_t pattern;
        memcpy(&pattern, src, sizeof(pattern));
        __m512i v = _mm512_set1_epi64((long long)pattern);
        while (len >= 64) {
            _mm512_storeu_si512((void*)dst, v);
            dst += 64;
            len -= 64;
        }
        while (len >= 16) {
            _mm_storeu_si128((__m128i*)dst, _mm512_castsi512_si128(v));
            dst += 16;
            len -= 16;
        }
    }

    while (len > 0) {
        *dst++ = *src++;
        len--;
    }
}

size_t carquet_avx512_match_length(const uint8_t* p, const uint8_t* match, const uint8_t* limit) {
    const uint8_t* start = p;

    while (p + 64 <= limit) {
        __m512i a = _mm512_loadu_si512((const void*)p);
        __m512i b = _mm512_loadu_si512((const void*)match);
        __mmask64 mask = _mm512_cmpeq_epi8_mask(a, b);
        if (mask != ~0ULL) {
            return (size_t)(p - start) + (size_t)portable_ctz64(~mask);
        }
        p += 64;
        match += 64;
    }

    while (p < limit && *p == *match) {
        p++;
        match++;
    }

    return (size_t)(p - start);
}

/* ============================================================================
 * Boolean Operations - AVX-512 Optimized
 * ============================================================================
 */

/**
 * Unpack boolean values from packed bits to byte array using AVX-512.
 */
void carquet_avx512_unpack_bools(const uint8_t* input, uint8_t* output, int64_t count) {
    int64_t i = 0;

    /* Process 64 bools (8 bytes) at a time using AVX-512 mask */
    for (; i + 64 <= count; i += 64) {
        int byte_idx = (int)(i / 8);
        uint64_t packed;
        memcpy(&packed, input + byte_idx, 8);

        /* Convert to mask and create result with maskz_set1 (1 where set, 0 otherwise) */
        __m512i result = _mm512_maskz_set1_epi8((__mmask64)packed, 1);

        _mm512_storeu_si512((__m512i*)(output + i), result);
    }

    /* Handle remaining */
    for (; i < count; i++) {
        int byte_idx = (int)(i / 8);
        int bit_idx = (int)(i % 8);
        output[i] = (input[byte_idx] >> bit_idx) & 1;
    }
}

/**
 * Pack boolean values from byte array to packed bits using AVX-512.
 */
void carquet_avx512_pack_bools(const uint8_t* input, uint8_t* output, int64_t count) {
    int64_t i = 0;

    /* Process 64 bools at a time */
    for (; i + 64 <= count; i += 64) {
        __m512i bools = _mm512_loadu_si512((const __m512i*)(input + i));

        /* Use test_epi8_mask: bit is set if (a & b) != 0, i.e., if bool is non-zero */
        __mmask64 mask = _mm512_test_epi8_mask(bools, bools);

        /* Store mask as 8 bytes */
        uint64_t packed = (uint64_t)mask;
        memcpy(output + i / 8, &packed, 8);
    }

    /* Handle remaining elements with masked load */
    if (i < count) {
        int64_t remaining = count - i;
        /* Create mask for remaining elements: set bits 0..(remaining-1) */
        __mmask64 load_mask = (remaining >= 64) ? ~0ULL : ((1ULL << remaining) - 1);

        /* Masked load zeros out elements beyond the mask */
        __m512i bools = _mm512_maskz_loadu_epi8(load_mask, input + i);

        /* Test for non-zero values */
        __mmask64 result_mask = _mm512_test_epi8_mask(bools, bools);

        /* Write only the bytes we need */
        int64_t bytes_to_write = (remaining + 7) / 8;
        uint64_t packed = (uint64_t)result_mask;
        memcpy(output + i / 8, &packed, (size_t)bytes_to_write);
    }
}

/* ============================================================================
 * Run Detection - AVX-512 Optimized
 * ============================================================================
 */

/**
 * Find the length of a run of repeated int32 values.
 */
int64_t carquet_avx512_find_run_length_i32(const int32_t* values, int64_t count) {
    if (count == 0) return 0;

    int32_t first = values[0];
    __m512i target = _mm512_set1_epi32(first);
    int64_t i = 0;

    /* Check 16 at a time */
    for (; i + 16 <= count; i += 16) {
        __m512i v = _mm512_loadu_si512((const __m512i*)(values + i));
        __mmask16 cmp = _mm512_cmpeq_epi32_mask(v, target);

        if (cmp != 0xFFFF) {  /* Not all equal */
            /* Find first mismatch using trailing zeros */
            int tz = portable_ctz(~cmp);
            return i + tz;
        }
    }

    /* Handle remaining */
    for (; i < count; i++) {
        if (values[i] != first) {
            return i;
        }
    }

    return count;
}

int64_t carquet_avx512_count_non_nulls(const int16_t* def_levels, int64_t count, int16_t max_def_level) {
    int64_t non_null_count = 0;
    int64_t i = 0;
    __m512i max_vec = _mm512_set1_epi16(max_def_level);

    for (; i + 128 <= count; i += 128) {
        __mmask32 m0 = _mm512_cmpeq_epi16_mask(_mm512_loadu_si512((const void*)(def_levels + i)), max_vec);
        __mmask32 m1 = _mm512_cmpeq_epi16_mask(_mm512_loadu_si512((const void*)(def_levels + i + 32)), max_vec);
        __mmask32 m2 = _mm512_cmpeq_epi16_mask(_mm512_loadu_si512((const void*)(def_levels + i + 64)), max_vec);
        __mmask32 m3 = _mm512_cmpeq_epi16_mask(_mm512_loadu_si512((const void*)(def_levels + i + 96)), max_vec);
        uint64_t p0 = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
        uint64_t p1 = (uint64_t)(uint32_t)m2 | ((uint64_t)(uint32_t)m3 << 32);
        non_null_count += portable_popcount64(p0) + portable_popcount64(p1);
    }

    for (; i + 32 <= count; i += 32) {
        __m512i levels = _mm512_loadu_si512((const void*)(def_levels + i));
        __mmask32 mask = _mm512_cmpeq_epi16_mask(levels, max_vec);
        non_null_count += portable_popcount((unsigned int)mask);
    }

    for (; i < count; i++) {
        if (def_levels[i] == max_def_level) {
            non_null_count++;
        }
    }

    return non_null_count;
}

void carquet_avx512_build_null_bitmap(const int16_t* def_levels, int64_t count,
                                       int16_t max_def_level, uint8_t* null_bitmap) {
    int64_t i = 0;
    int64_t byte_index = 0;
    __m512i max_vec = _mm512_set1_epi16(max_def_level);

    for (; i + 64 <= count; i += 64, byte_index += 8) {
        __mmask32 m0 = _mm512_cmpeq_epi16_mask(_mm512_loadu_si512((const void*)(def_levels + i)), max_vec);
        __mmask32 m1 = _mm512_cmpeq_epi16_mask(_mm512_loadu_si512((const void*)(def_levels + i + 32)), max_vec);
        uint64_t bits = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
        memcpy(null_bitmap + byte_index, &bits, sizeof(bits));
    }

    for (; i + 32 <= count; i += 32, byte_index += 4) {
        __m512i levels = _mm512_loadu_si512((const void*)(def_levels + i));
        __mmask32 mask = _mm512_cmpeq_epi16_mask(levels, max_vec);
        uint32_t bits = (uint32_t)mask;
        memcpy(null_bitmap + byte_index, &bits, sizeof(bits));
    }

    for (; i < count; byte_index++) {
        uint8_t bits = 0;
        for (int j = 0; j < 8 && i < count; j++, i++) {
            if (def_levels[i] == max_def_level) {
                bits |= (uint8_t)(1u << j);
            }
        }
        null_bitmap[byte_index] = bits;
    }
}

void carquet_avx512_fill_def_levels(int16_t* def_levels, int64_t count, int16_t value) {
    int64_t i = 0;
    __m512i val_vec = _mm512_set1_epi16(value);

    for (; i + 128 <= count; i += 128) {
        _mm512_storeu_si512((void*)(def_levels + i), val_vec);
        _mm512_storeu_si512((void*)(def_levels + i + 32), val_vec);
        _mm512_storeu_si512((void*)(def_levels + i + 64), val_vec);
        _mm512_storeu_si512((void*)(def_levels + i + 96), val_vec);
    }
    for (; i + 32 <= count; i += 32) {
        _mm512_storeu_si512((void*)(def_levels + i), val_vec);
    }
    for (; i < count; i++) {
        def_levels[i] = value;
    }
}

bool carquet_avx512_levels_to_bits(const int16_t* levels, int64_t count, uint64_t* bits) {
    const __m512i one = _mm512_set1_epi16(1);
    __mmask32 bad = 0;
    int64_t i = 0;
    int64_t w = 0;

    for (; i + 64 <= count; i += 64, w++) {
        __m512i v0 = _mm512_loadu_si512((const void*)(levels + i));
        __m512i v1 = _mm512_loadu_si512((const void*)(levels + i + 32));
        bad |= _mm512_cmpgt_epu16_mask(v0, one);
        bad |= _mm512_cmpgt_epu16_mask(v1, one);
        __mmask32 m0 = _mm512_cmpeq_epi16_mask(v0, one);
        __mmask32 m1 = _mm512_cmpeq_epi16_mask(v1, one);
        bits[w] = (uint64_t)(uint32_t)m0 | ((uint64_t)(uint32_t)m1 << 32);
    }

    if (i < count) {
        int64_t rem = count - i;
        uint64_t word = 0;
        if (rem >= 32) {
            __m512i v0 = _mm512_loadu_si512((const void*)(levels + i));
            bad |= _mm512_cmpgt_epu16_mask(v0, one);
            word = (uint64_t)(uint32_t)_mm512_cmpeq_epi16_mask(v0, one);
            i += 32;
            rem -= 32;
            if (rem > 0) {
                __mmask32 lm = (__mmask32)((1ULL << rem) - 1);
                __m512i v1 = _mm512_maskz_loadu_epi16(lm, levels + i);
                bad |= _mm512_cmpgt_epu16_mask(v1, one);
                word |= (uint64_t)(uint32_t)_mm512_cmpeq_epi16_mask(v1, one) << 32;
            }
        } else {
            __mmask32 lm = (__mmask32)((1ULL << rem) - 1);
            __m512i v0 = _mm512_maskz_loadu_epi16(lm, levels + i);
            bad |= _mm512_cmpgt_epu16_mask(v0, one);
            word = (uint64_t)(uint32_t)_mm512_cmpeq_epi16_mask(v0, one);
        }
        bits[w] = word;
    }

    return bad == 0;
}

/* ============================================================================
 * Expand dense values to rows by validity bitmap (hardware vpexpandd/vpexpandq)
 * ============================================================================
 */

static inline uint16_t avx512_bitmap_16(const uint8_t* bm, int64_t pos) {
    const uint8_t* p = bm + (pos >> 3);
    unsigned sh = (unsigned)(pos & 7);
    if (!sh) {
        uint16_t w;
        memcpy(&w, p, 2);
        return w;
    }
    uint32_t w = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (uint16_t)(w >> sh);
}

static inline uint8_t avx512_bitmap_8(const uint8_t* bm, int64_t pos) {
    const uint8_t* p = bm + (pos >> 3);
    unsigned sh = (unsigned)(pos & 7);
    return sh ? (uint8_t)(((unsigned)p[0] | ((unsigned)p[1] << 8)) >> sh) : p[0];
}

int64_t carquet_avx512_expand_bits_32(uint32_t* dst, const uint8_t* src, int64_t ndense,
                                      const uint8_t* bm, int64_t at, int64_t n,
                                      int64_t* consumed) {
    int64_t i = 0, k = 0;
    for (; i + 16 <= n && k + 16 <= ndense; i += 16) {
        uint16_t mask = avx512_bitmap_16(bm, at + i);
        __m512i dense = _mm512_loadu_si512((const void*)(src + (size_t)k * 4));
        __m512i expanded = _mm512_maskz_expand_epi32((__mmask16)mask, dense);
        _mm512_storeu_si512((void*)(dst + i), expanded);
        k += (int64_t)portable_popcount(mask);
    }
    for (; i + 8 <= n && k + 8 <= ndense; i += 8) {
        uint8_t mask = avx512_bitmap_8(bm, at + i);
        __m256i dense = _mm256_loadu_si256((const __m256i*)(const void*)(src + (size_t)k * 4));
        __m256i expanded = _mm256_maskz_expand_epi32((__mmask8)mask, dense);
        _mm256_storeu_si256((__m256i*)(void*)(dst + i), expanded);
        k += (int64_t)portable_popcount(mask);
    }
    *consumed = k;
    return i;
}

int64_t carquet_avx512_expand_bits_64(uint64_t* dst, const uint8_t* src, int64_t ndense,
                                      const uint8_t* bm, int64_t at, int64_t n,
                                      int64_t* consumed) {
    int64_t i = 0, k = 0;
    for (; i + 16 <= n && k + 16 <= ndense; i += 16) {
        uint16_t mask16 = avx512_bitmap_16(bm, at + i);
        uint8_t m0 = (uint8_t)(mask16 & 0xFFu);
        uint8_t m1 = (uint8_t)(mask16 >> 8);
        __m512i d0 = _mm512_loadu_si512((const void*)(src + (size_t)k * 8));
        _mm512_storeu_si512((void*)(dst + i), _mm512_maskz_expand_epi64((__mmask8)m0, d0));
        k += (int64_t)portable_popcount(m0);
        __m512i d1 = _mm512_loadu_si512((const void*)(src + (size_t)k * 8));
        _mm512_storeu_si512((void*)(dst + i + 8), _mm512_maskz_expand_epi64((__mmask8)m1, d1));
        k += (int64_t)portable_popcount(m1);
    }
    for (; i + 8 <= n && k + 8 <= ndense; i += 8) {
        uint8_t mask = avx512_bitmap_8(bm, at + i);
        __m512i dense = _mm512_loadu_si512((const void*)(src + (size_t)k * 8));
        _mm512_storeu_si512((void*)(dst + i), _mm512_maskz_expand_epi64((__mmask8)mask, dense));
        k += (int64_t)portable_popcount(mask);
    }
    *consumed = k;
    return i;
}

/* ============================================================================
 * Nullable dictionary gather by validity bitmap (vpexpandd + masked vpgather)
 * ============================================================================
 */

int64_t carquet_avx512_gather_bits_32(uint32_t* dst, const void* dict,
                                      const uint32_t* idx, int64_t nidx,
                                      const uint8_t* bm, int64_t at, int64_t n,
                                      int64_t* consumed) {
    const __m512i zero = _mm512_setzero_si512();
    int64_t i = 0, k = 0;
    for (; i + 16 <= n && k + 16 <= nidx; i += 16) {
        uint16_t mask = avx512_bitmap_16(bm, at + i);
        __m512i raw_idx = _mm512_loadu_si512((const void*)(idx + k));
        __m512i exp_idx = _mm512_maskz_expand_epi32((__mmask16)mask, raw_idx);
        __m512i vals = _mm512_mask_i32gather_epi32(zero, (__mmask16)mask, exp_idx, dict, 4);
        _mm512_storeu_si512((void*)(dst + i), vals);
        k += (int64_t)portable_popcount(mask);
    }
    for (; i + 8 <= n && k + 8 <= nidx; i += 8) {
        uint8_t mask = avx512_bitmap_8(bm, at + i);
        __m256i raw_idx = _mm256_loadu_si256((const __m256i*)(const void*)(idx + k));
        __m256i exp_idx = _mm256_maskz_expand_epi32((__mmask8)mask, raw_idx);
        __m256i vals = _mm256_mmask_i32gather_epi32(_mm256_setzero_si256(), (__mmask8)mask,
                                                    exp_idx, dict, 4);
        _mm256_storeu_si256((__m256i*)(void*)(dst + i), vals);
        k += (int64_t)portable_popcount(mask);
    }
    *consumed = k;
    return i;
}

int64_t carquet_avx512_gather_bits_64(uint64_t* dst, const void* dict,
                                      const uint32_t* idx, int64_t nidx,
                                      const uint8_t* bm, int64_t at, int64_t n,
                                      int64_t* consumed) {
    const __m512i zero = _mm512_setzero_si512();
    int64_t i = 0, k = 0;
    for (; i + 16 <= n && k + 16 <= nidx; i += 16) {
        uint16_t mask16 = avx512_bitmap_16(bm, at + i);
        uint8_t m0 = (uint8_t)(mask16 & 0xFFu);
        uint8_t m1 = (uint8_t)(mask16 >> 8);
        __m256i raw0 = _mm256_loadu_si256((const __m256i*)(const void*)(idx + k));
        __m256i exp0 = _mm256_maskz_expand_epi32((__mmask8)m0, raw0);
        __m512i v0 = _mm512_mask_i32gather_epi64(zero, (__mmask8)m0, exp0, dict, 8);
        _mm512_storeu_si512((void*)(dst + i), v0);
        k += (int64_t)portable_popcount(m0);

        __m256i raw1 = _mm256_loadu_si256((const __m256i*)(const void*)(idx + k));
        __m256i exp1 = _mm256_maskz_expand_epi32((__mmask8)m1, raw1);
        __m512i v1 = _mm512_mask_i32gather_epi64(zero, (__mmask8)m1, exp1, dict, 8);
        _mm512_storeu_si512((void*)(dst + i + 8), v1);
        k += (int64_t)portable_popcount(m1);
    }
    for (; i + 8 <= n && k + 8 <= nidx; i += 8) {
        uint8_t mask = avx512_bitmap_8(bm, at + i);
        __m256i raw_idx = _mm256_loadu_si256((const __m256i*)(const void*)(idx + k));
        __m256i exp_idx = _mm256_maskz_expand_epi32((__mmask8)mask, raw_idx);
        __m512i vals = _mm512_mask_i32gather_epi64(zero, (__mmask8)mask, exp_idx, dict, 8);
        _mm512_storeu_si512((void*)(dst + i), vals);
        k += (int64_t)portable_popcount(mask);
    }
    *consumed = k;
    return i;
}

/* ============================================================================
 * MinMax & Copy+MinMax - AVX-512F 4x-unrolled
 * ============================================================================
 */

void carquet_avx512_minmax_i32(const int32_t* values, int64_t count,
                                int32_t* min_value, int32_t* max_value) {
    int32_t min_v = values[0];
    int32_t max_v = values[0];
    __m512i min0 = _mm512_set1_epi32(min_v);
    __m512i max0 = _mm512_set1_epi32(max_v);
    int64_t i = 1;

    if (i + 64 <= count) {
        __m512i min1 = min0, min2 = min0, min3 = min0;
        __m512i max1 = max0, max2 = max0, max3 = max0;
        for (; i + 64 <= count; i += 64) {
            __m512i v0 = _mm512_loadu_si512((const void*)(values + i));
            __m512i v1 = _mm512_loadu_si512((const void*)(values + i + 16));
            __m512i v2 = _mm512_loadu_si512((const void*)(values + i + 32));
            __m512i v3 = _mm512_loadu_si512((const void*)(values + i + 48));
            min0 = _mm512_min_epi32(min0, v0); max0 = _mm512_max_epi32(max0, v0);
            min1 = _mm512_min_epi32(min1, v1); max1 = _mm512_max_epi32(max1, v1);
            min2 = _mm512_min_epi32(min2, v2); max2 = _mm512_max_epi32(max2, v2);
            min3 = _mm512_min_epi32(min3, v3); max3 = _mm512_max_epi32(max3, v3);
        }
        min0 = _mm512_min_epi32(_mm512_min_epi32(min0, min1), _mm512_min_epi32(min2, min3));
        max0 = _mm512_max_epi32(_mm512_max_epi32(max0, max1), _mm512_max_epi32(max2, max3));
    }
    for (; i + 16 <= count; i += 16) {
        __m512i v = _mm512_loadu_si512((const void*)(values + i));
        min0 = _mm512_min_epi32(min0, v);
        max0 = _mm512_max_epi32(max0, v);
    }

    min_v = _mm512_reduce_min_epi32(min0);
    max_v = _mm512_reduce_max_epi32(max0);
    for (; i < count; i++) {
        if (values[i] < min_v) min_v = values[i];
        if (values[i] > max_v) max_v = values[i];
    }
    *min_value = min_v;
    *max_value = max_v;
}

void carquet_avx512_minmax_i64(const int64_t* values, int64_t count,
                                int64_t* min_value, int64_t* max_value) {
    int64_t min_v = values[0];
    int64_t max_v = values[0];
    __m512i min0 = _mm512_set1_epi64(min_v);
    __m512i max0 = _mm512_set1_epi64(max_v);
    int64_t i = 1;

    if (i + 32 <= count) {
        __m512i min1 = min0, min2 = min0, min3 = min0;
        __m512i max1 = max0, max2 = max0, max3 = max0;
        for (; i + 32 <= count; i += 32) {
            __m512i v0 = _mm512_loadu_si512((const void*)(values + i));
            __m512i v1 = _mm512_loadu_si512((const void*)(values + i + 8));
            __m512i v2 = _mm512_loadu_si512((const void*)(values + i + 16));
            __m512i v3 = _mm512_loadu_si512((const void*)(values + i + 24));
            min0 = _mm512_min_epi64(min0, v0); max0 = _mm512_max_epi64(max0, v0);
            min1 = _mm512_min_epi64(min1, v1); max1 = _mm512_max_epi64(max1, v1);
            min2 = _mm512_min_epi64(min2, v2); max2 = _mm512_max_epi64(max2, v2);
            min3 = _mm512_min_epi64(min3, v3); max3 = _mm512_max_epi64(max3, v3);
        }
        min0 = _mm512_min_epi64(_mm512_min_epi64(min0, min1), _mm512_min_epi64(min2, min3));
        max0 = _mm512_max_epi64(_mm512_max_epi64(max0, max1), _mm512_max_epi64(max2, max3));
    }
    for (; i + 8 <= count; i += 8) {
        __m512i v = _mm512_loadu_si512((const void*)(values + i));
        min0 = _mm512_min_epi64(min0, v);
        max0 = _mm512_max_epi64(max0, v);
    }

    min_v = _mm512_reduce_min_epi64(min0);
    max_v = _mm512_reduce_max_epi64(max0);
    for (; i < count; i++) {
        if (values[i] < min_v) min_v = values[i];
        if (values[i] > max_v) max_v = values[i];
    }
    *min_value = min_v;
    *max_value = max_v;
}

/* Note on x86 vminps/vmaxps NaN semantics: vminps(src1, src2) returns src2
 * whenever either operand is NaN. Keeping the accumulator as src2 means:
 *   - if values[0] is finite, NaNs in src1 are skipped and the result is the
 *     exact min/max of all non-NaN values;
 *   - if values[0] is NaN, the accumulator stays NaN (signaling caller rescan).
 * Both satisfy the NaN statistics contract (test_dispatch_minmax_nan). */
void carquet_avx512_minmax_float(const float* values, int64_t count,
                                  float* min_value, float* max_value) {
    float min_v = values[0];
    float max_v = values[0];
    __m512 min0 = _mm512_set1_ps(min_v);
    __m512 max0 = _mm512_set1_ps(max_v);
    int64_t i = 1;

    if (i + 64 <= count) {
        __m512 min1 = min0, min2 = min0, min3 = min0;
        __m512 max1 = max0, max2 = max0, max3 = max0;
        for (; i + 64 <= count; i += 64) {
            __m512 v0 = _mm512_loadu_ps(values + i);
            __m512 v1 = _mm512_loadu_ps(values + i + 16);
            __m512 v2 = _mm512_loadu_ps(values + i + 32);
            __m512 v3 = _mm512_loadu_ps(values + i + 48);
            min0 = _mm512_min_ps(v0, min0); max0 = _mm512_max_ps(v0, max0);
            min1 = _mm512_min_ps(v1, min1); max1 = _mm512_max_ps(v1, max1);
            min2 = _mm512_min_ps(v2, min2); max2 = _mm512_max_ps(v2, max2);
            min3 = _mm512_min_ps(v3, min3); max3 = _mm512_max_ps(v3, max3);
        }
        min0 = _mm512_min_ps(_mm512_min_ps(min1, min0), _mm512_min_ps(min3, min2));
        max0 = _mm512_max_ps(_mm512_max_ps(max1, max0), _mm512_max_ps(max3, max2));
    }
    for (; i + 16 <= count; i += 16) {
        __m512 v = _mm512_loadu_ps(values + i);
        min0 = _mm512_min_ps(v, min0);
        max0 = _mm512_max_ps(v, max0);
    }

    float tmp_min[16];
    float tmp_max[16];
    _mm512_storeu_ps(tmp_min, min0);
    _mm512_storeu_ps(tmp_max, max0);
    for (int j = 0; j < 16; j++) {
        if (tmp_min[j] < min_v) min_v = tmp_min[j];
        if (tmp_max[j] > max_v) max_v = tmp_max[j];
    }
    for (; i < count; i++) {
        if (values[i] < min_v) min_v = values[i];
        if (values[i] > max_v) max_v = values[i];
    }
    *min_value = min_v;
    *max_value = max_v;
}

void carquet_avx512_minmax_double(const double* values, int64_t count,
                                   double* min_value, double* max_value) {
    double min_v = values[0];
    double max_v = values[0];
    __m512d min0 = _mm512_set1_pd(min_v);
    __m512d max0 = _mm512_set1_pd(max_v);
    int64_t i = 1;

    if (i + 32 <= count) {
        __m512d min1 = min0, min2 = min0, min3 = min0;
        __m512d max1 = max0, max2 = max0, max3 = max0;
        for (; i + 32 <= count; i += 32) {
            __m512d v0 = _mm512_loadu_pd(values + i);
            __m512d v1 = _mm512_loadu_pd(values + i + 8);
            __m512d v2 = _mm512_loadu_pd(values + i + 16);
            __m512d v3 = _mm512_loadu_pd(values + i + 24);
            min0 = _mm512_min_pd(v0, min0); max0 = _mm512_max_pd(v0, max0);
            min1 = _mm512_min_pd(v1, min1); max1 = _mm512_max_pd(v1, max1);
            min2 = _mm512_min_pd(v2, min2); max2 = _mm512_max_pd(v2, max2);
            min3 = _mm512_min_pd(v3, min3); max3 = _mm512_max_pd(v3, max3);
        }
        min0 = _mm512_min_pd(_mm512_min_pd(min1, min0), _mm512_min_pd(min3, min2));
        max0 = _mm512_max_pd(_mm512_max_pd(max1, max0), _mm512_max_pd(max3, max2));
    }
    for (; i + 8 <= count; i += 8) {
        __m512d v = _mm512_loadu_pd(values + i);
        min0 = _mm512_min_pd(v, min0);
        max0 = _mm512_max_pd(v, max0);
    }

    double tmp_min[8];
    double tmp_max[8];
    _mm512_storeu_pd(tmp_min, min0);
    _mm512_storeu_pd(tmp_max, max0);
    for (int j = 0; j < 8; j++) {
        if (tmp_min[j] < min_v) min_v = tmp_min[j];
        if (tmp_max[j] > max_v) max_v = tmp_max[j];
    }
    for (; i < count; i++) {
        if (values[i] < min_v) min_v = values[i];
        if (values[i] > max_v) max_v = values[i];
    }
    *min_value = min_v;
    *max_value = max_v;
}

void carquet_avx512_copy_minmax_i32(const int32_t* values, int64_t count, int32_t* output,
                                     int32_t* min_value, int32_t* max_value) {
    int32_t min_v = values[0];
    int32_t max_v = values[0];
    __m512i min0 = _mm512_set1_epi32(min_v);
    __m512i max0 = _mm512_set1_epi32(max_v);
    int64_t i = 0;

    if (count >= 64) {
        __m512i min1 = min0, min2 = min0, min3 = min0;
        __m512i max1 = max0, max2 = max0, max3 = max0;
        for (; i + 64 <= count; i += 64) {
            __m512i v0 = _mm512_loadu_si512((const void*)(values + i));
            __m512i v1 = _mm512_loadu_si512((const void*)(values + i + 16));
            __m512i v2 = _mm512_loadu_si512((const void*)(values + i + 32));
            __m512i v3 = _mm512_loadu_si512((const void*)(values + i + 48));
            _mm512_storeu_si512((void*)(output + i), v0);
            _mm512_storeu_si512((void*)(output + i + 16), v1);
            _mm512_storeu_si512((void*)(output + i + 32), v2);
            _mm512_storeu_si512((void*)(output + i + 48), v3);
            min0 = _mm512_min_epi32(min0, v0); max0 = _mm512_max_epi32(max0, v0);
            min1 = _mm512_min_epi32(min1, v1); max1 = _mm512_max_epi32(max1, v1);
            min2 = _mm512_min_epi32(min2, v2); max2 = _mm512_max_epi32(max2, v2);
            min3 = _mm512_min_epi32(min3, v3); max3 = _mm512_max_epi32(max3, v3);
        }
        min0 = _mm512_min_epi32(_mm512_min_epi32(min0, min1), _mm512_min_epi32(min2, min3));
        max0 = _mm512_max_epi32(_mm512_max_epi32(max0, max1), _mm512_max_epi32(max2, max3));
    }
    for (; i + 16 <= count; i += 16) {
        __m512i v = _mm512_loadu_si512((const void*)(values + i));
        _mm512_storeu_si512((void*)(output + i), v);
        min0 = _mm512_min_epi32(min0, v);
        max0 = _mm512_max_epi32(max0, v);
    }

    min_v = _mm512_reduce_min_epi32(min0);
    max_v = _mm512_reduce_max_epi32(max0);
    for (; i < count; i++) {
        int32_t v = values[i];
        output[i] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    *min_value = min_v;
    *max_value = max_v;
}

void carquet_avx512_copy_minmax_i64(const int64_t* values, int64_t count, int64_t* output,
                                     int64_t* min_value, int64_t* max_value) {
    int64_t min_v = values[0];
    int64_t max_v = values[0];
    __m512i min0 = _mm512_set1_epi64(min_v);
    __m512i max0 = _mm512_set1_epi64(max_v);
    int64_t i = 0;

    if (count >= 32) {
        __m512i min1 = min0, min2 = min0, min3 = min0;
        __m512i max1 = max0, max2 = max0, max3 = max0;
        for (; i + 32 <= count; i += 32) {
            __m512i v0 = _mm512_loadu_si512((const void*)(values + i));
            __m512i v1 = _mm512_loadu_si512((const void*)(values + i + 8));
            __m512i v2 = _mm512_loadu_si512((const void*)(values + i + 16));
            __m512i v3 = _mm512_loadu_si512((const void*)(values + i + 24));
            _mm512_storeu_si512((void*)(output + i), v0);
            _mm512_storeu_si512((void*)(output + i + 8), v1);
            _mm512_storeu_si512((void*)(output + i + 16), v2);
            _mm512_storeu_si512((void*)(output + i + 24), v3);
            min0 = _mm512_min_epi64(min0, v0); max0 = _mm512_max_epi64(max0, v0);
            min1 = _mm512_min_epi64(min1, v1); max1 = _mm512_max_epi64(max1, v1);
            min2 = _mm512_min_epi64(min2, v2); max2 = _mm512_max_epi64(max2, v2);
            min3 = _mm512_min_epi64(min3, v3); max3 = _mm512_max_epi64(max3, v3);
        }
        min0 = _mm512_min_epi64(_mm512_min_epi64(min0, min1), _mm512_min_epi64(min2, min3));
        max0 = _mm512_max_epi64(_mm512_max_epi64(max0, max1), _mm512_max_epi64(max2, max3));
    }
    for (; i + 8 <= count; i += 8) {
        __m512i v = _mm512_loadu_si512((const void*)(values + i));
        _mm512_storeu_si512((void*)(output + i), v);
        min0 = _mm512_min_epi64(min0, v);
        max0 = _mm512_max_epi64(max0, v);
    }

    min_v = _mm512_reduce_min_epi64(min0);
    max_v = _mm512_reduce_max_epi64(max0);
    for (; i < count; i++) {
        int64_t v = values[i];
        output[i] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    *min_value = min_v;
    *max_value = max_v;
}

void carquet_avx512_copy_minmax_float(const float* values, int64_t count, float* output,
                                       float* min_value, float* max_value) {
    float min_v = values[0];
    float max_v = values[0];
    __m512 min0 = _mm512_set1_ps(min_v);
    __m512 max0 = _mm512_set1_ps(max_v);
    int64_t i = 0;

    if (count >= 64) {
        __m512 min1 = min0, min2 = min0, min3 = min0;
        __m512 max1 = max0, max2 = max0, max3 = max0;
        for (; i + 64 <= count; i += 64) {
            __m512 v0 = _mm512_loadu_ps(values + i);
            __m512 v1 = _mm512_loadu_ps(values + i + 16);
            __m512 v2 = _mm512_loadu_ps(values + i + 32);
            __m512 v3 = _mm512_loadu_ps(values + i + 48);
            _mm512_storeu_ps(output + i, v0);
            _mm512_storeu_ps(output + i + 16, v1);
            _mm512_storeu_ps(output + i + 32, v2);
            _mm512_storeu_ps(output + i + 48, v3);
            min0 = _mm512_min_ps(v0, min0); max0 = _mm512_max_ps(v0, max0);
            min1 = _mm512_min_ps(v1, min1); max1 = _mm512_max_ps(v1, max1);
            min2 = _mm512_min_ps(v2, min2); max2 = _mm512_max_ps(v2, max2);
            min3 = _mm512_min_ps(v3, min3); max3 = _mm512_max_ps(v3, max3);
        }
        min0 = _mm512_min_ps(_mm512_min_ps(min1, min0), _mm512_min_ps(min3, min2));
        max0 = _mm512_max_ps(_mm512_max_ps(max1, max0), _mm512_max_ps(max3, max2));
    }
    for (; i + 16 <= count; i += 16) {
        __m512 v = _mm512_loadu_ps(values + i);
        _mm512_storeu_ps(output + i, v);
        min0 = _mm512_min_ps(v, min0);
        max0 = _mm512_max_ps(v, max0);
    }

    float tmp_min[16];
    float tmp_max[16];
    _mm512_storeu_ps(tmp_min, min0);
    _mm512_storeu_ps(tmp_max, max0);
    for (int j = 0; j < 16; j++) {
        if (tmp_min[j] < min_v) min_v = tmp_min[j];
        if (tmp_max[j] > max_v) max_v = tmp_max[j];
    }
    for (; i < count; i++) {
        float v = values[i];
        output[i] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    *min_value = min_v;
    *max_value = max_v;
}

void carquet_avx512_copy_minmax_double(const double* values, int64_t count, double* output,
                                        double* min_value, double* max_value) {
    double min_v = values[0];
    double max_v = values[0];
    __m512d min0 = _mm512_set1_pd(min_v);
    __m512d max0 = _mm512_set1_pd(max_v);
    int64_t i = 0;

    if (count >= 32) {
        __m512d min1 = min0, min2 = min0, min3 = min0;
        __m512d max1 = max0, max2 = max0, max3 = max0;
        for (; i + 32 <= count; i += 32) {
            __m512d v0 = _mm512_loadu_pd(values + i);
            __m512d v1 = _mm512_loadu_pd(values + i + 8);
            __m512d v2 = _mm512_loadu_pd(values + i + 16);
            __m512d v3 = _mm512_loadu_pd(values + i + 24);
            _mm512_storeu_pd(output + i, v0);
            _mm512_storeu_pd(output + i + 8, v1);
            _mm512_storeu_pd(output + i + 16, v2);
            _mm512_storeu_pd(output + i + 24, v3);
            min0 = _mm512_min_pd(v0, min0); max0 = _mm512_max_pd(v0, max0);
            min1 = _mm512_min_pd(v1, min1); max1 = _mm512_max_pd(v1, max1);
            min2 = _mm512_min_pd(v2, min2); max2 = _mm512_max_pd(v2, max2);
            min3 = _mm512_min_pd(v3, min3); max3 = _mm512_max_pd(v3, max3);
        }
        min0 = _mm512_min_pd(_mm512_min_pd(min1, min0), _mm512_min_pd(min3, min2));
        max0 = _mm512_max_pd(_mm512_max_pd(max1, max0), _mm512_max_pd(max3, max2));
    }
    for (; i + 8 <= count; i += 8) {
        __m512d v = _mm512_loadu_pd(values + i);
        _mm512_storeu_pd(output + i, v);
        min0 = _mm512_min_pd(v, min0);
        max0 = _mm512_max_pd(v, max0);
    }

    double tmp_min[8];
    double tmp_max[8];
    _mm512_storeu_pd(tmp_min, min0);
    _mm512_storeu_pd(tmp_max, max0);
    for (int j = 0; j < 8; j++) {
        if (tmp_min[j] < min_v) min_v = tmp_min[j];
        if (tmp_max[j] > max_v) max_v = tmp_max[j];
    }
    for (; i < count; i++) {
        double v = values[i];
        output[i] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    *min_value = min_v;
    *max_value = max_v;
}

/* ============================================================================
 * Conflict Detection - AVX-512 Specific
 * ============================================================================
 */

#ifdef __AVX512CD__

/**
 * Detect conflicts in indices for scatter operations.
 * Returns a mask where bit i is set if indices[i] conflicts with any earlier index.
 */
__mmask16 carquet_avx512_detect_conflicts_i32(const uint32_t* indices) {
    __m512i idx = _mm512_loadu_si512((const __m512i*)indices);
    __m512i conflicts = _mm512_conflict_epi32(idx);

    /* Non-zero conflict value means there's a conflict */
    return _mm512_cmpneq_epi32_mask(conflicts, _mm512_setzero_si512());
}

#endif /* __AVX512CD__ */

#endif /* __AVX512F__ */
#endif /* x86_64 */

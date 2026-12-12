/**
 * @file crc32.c
 * @brief CRC32 checksum for Parquet page checksums
 *
 * Parquet page CRCs use the standard IEEE CRC32 polynomial (0x04C11DB7,
 * reflected 0xEDB88320), the one zlib and gzip use, computed over the
 * serialized page body and excluding the page header.
 *
 * Upstream zlib computes it in software (a few GB/s). Where the CPU has the
 * instructions, it is computed here instead:
 *   - x86-64 with PCLMULQDQ + SSE4.1: carry-less multiplication folding
 *     (Intel, "Fast CRC Computation for Generic Polynomials Using PCLMULQDQ
 *     Instruction"; the same constants as the Linux kernel and Chromium's
 *     zlib), checked at run time;
 *   - ARMv8 Linux with the CRC32 extension (checked at run time): the
 *     crc32b/x instructions compute this polynomial (the crc32c* ones
 *     compute Castagnoli), about 7.5 GB/s against 1-2 for software zlib.
 *     Apple's zlib already folds with PMULL (30 GB/s on an M3), so macOS
 *     keeps it.
 * Every other case, and the tails the fold leaves, go to zlib. The result is
 * bit-identical to zlib's crc32() (tests/test_utils.c compares them).
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include <zlib.h>

static uint32_t crc32_zlib(uint32_t crc, const uint8_t* data, size_t length) {
    /* zlib's crc32 takes uInt (32-bit) lengths; chunk if needed. */
    uLong c = (uLong)crc;
    while (length > 0) {
        uInt chunk = length > (size_t)0xFFFFFFF0u ? (uInt)0xFFFFFFF0u : (uInt)length;
        c = crc32(c, (const Bytef*)data, chunk);
        data += chunk;
        length -= chunk;
    }
    return (uint32_t)c;
}

/* ============================================================================
 * x86-64: PCLMULQDQ folding
 * ============================================================================ */

#if (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER))
#define CARQUET_CRC32_PCLMUL 1
#include <immintrin.h>
#include <wmmintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define CRC32_TARGET
#if _MSC_VER >= 1920
#define CARQUET_CRC32_VPCLMUL 1
#define CRC32_VPCLMUL_TARGET
#endif
#else
#include <cpuid.h>
#define CRC32_TARGET __attribute__((target("pclmul,sse4.1")))
#if (defined(__GNUC__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 9)
#define CARQUET_CRC32_VPCLMUL 1
#define CRC32_VPCLMUL_TARGET __attribute__((target("avx512f,avx512vl,vpclmulqdq,pclmul,sse4.1")))
#endif
#endif

static int cpu_has_pclmul_sse41(void) {
#if defined(_MSC_VER) && !defined(__clang__)
    int info[4];
    __cpuid(info, 1);
    unsigned ecx = (unsigned)info[2];
#else
    unsigned eax, ebx, ecx = 0, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return 0;
#endif
    return ((ecx >> 1) & 1) && ((ecx >> 19) & 1);   /* PCLMULQDQ, SSE4.1 */
}

#if defined(CARQUET_CRC32_VPCLMUL)
static int cpu_has_avx512_vpclmul(void) {
    unsigned ecx1 = 0, ebx7 = 0, ecx7 = 0;
#if defined(_MSC_VER) && !defined(__clang__)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return 0;
    __cpuid(info, 1);
    ecx1 = (unsigned)info[2];
    if (!((ecx1 >> 27) & 1) || !((ecx1 >> 28) & 1)) return 0;
    uint64_t xcr0 = (uint64_t)_xgetbv(0);
    if ((xcr0 & 0xE6u) != 0xE6u) return 0;
    __cpuidex(info, 7, 0);
    ebx7 = (unsigned)info[1];
    ecx7 = (unsigned)info[2];
#else
    unsigned eax = 0, ebx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx1, &edx) || eax < 7) return 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx1, &edx)) return 0;
    if (!((ecx1 >> 27) & 1) || !((ecx1 >> 28) & 1)) return 0;
    uint32_t xlo, xhi;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    uint64_t xcr0 = ((uint64_t)xhi << 32) | xlo;
    if ((xcr0 & 0xE6u) != 0xE6u) return 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx7, &ecx7, &edx)) return 0;
#endif
    /* AVX512F (ebx bit 16), AVX512VL (ebx bit 31), VPCLMULQDQ (ecx bit 10),
     * plus PCLMULQDQ + SSE4.1 for the 128-bit tail reduction. */
    return cpu_has_pclmul_sse41() &&
           ((ebx7 >> 16) & 1) && ((ebx7 >> 31) & 1) && ((ecx7 >> 10) & 1);
}

/* 512-bit 4-way VPCLMULQDQ folding (256 bytes/iter). Requires len >= 256, multiple of 16. */
CRC32_VPCLMUL_TARGET
static uint32_t crc32_fold_vpclmul(const uint8_t* buf, size_t len, uint32_t crc) {
    /* 256-byte (2048-bit) fold constants: x^(2048-32) and x^(2048+32) mod P, reflected<<1 */
    const __m512i k256 = _mm512_broadcast_i32x4(_mm_set_epi64x(0x01322d1430LL, 0x011542778aLL));
    /* 64-byte (512-bit) fold constants (same as k1k2 in 128-bit path) */
    const __m512i k64  = _mm512_broadcast_i32x4(_mm_set_epi64x(0x01c6e41596LL, 0x0154442bd4LL));
    const __m128i k3k4 = _mm_set_epi64x(0x00ccaa009eLL, 0x01751997d0LL);
    const __m128i k5k0 = _mm_set_epi64x(0, 0x0163cd6124LL);
    const __m128i poly = _mm_set_epi64x(0x01f7011641LL, 0x01db710641LL);

    __m512i z0 = _mm512_loadu_si512((const void*)(buf + 0));
    __m512i z1 = _mm512_loadu_si512((const void*)(buf + 64));
    __m512i z2 = _mm512_loadu_si512((const void*)(buf + 128));
    __m512i z3 = _mm512_loadu_si512((const void*)(buf + 192));
    z0 = _mm512_xor_si512(z0, _mm512_zextsi128_si512(_mm_cvtsi32_si128((int)crc)));
    buf += 256;
    len -= 256;

    /* Four 512-bit lanes folded 256 bytes at a time using vpternlogq (0x96 = a^b^c). */
    while (len >= 256) {
        __m512i lo0 = _mm512_clmulepi64_epi128(z0, k256, 0x00);
        __m512i lo1 = _mm512_clmulepi64_epi128(z1, k256, 0x00);
        __m512i lo2 = _mm512_clmulepi64_epi128(z2, k256, 0x00);
        __m512i lo3 = _mm512_clmulepi64_epi128(z3, k256, 0x00);
        __m512i hi0 = _mm512_clmulepi64_epi128(z0, k256, 0x11);
        __m512i hi1 = _mm512_clmulepi64_epi128(z1, k256, 0x11);
        __m512i hi2 = _mm512_clmulepi64_epi128(z2, k256, 0x11);
        __m512i hi3 = _mm512_clmulepi64_epi128(z3, k256, 0x11);
        __m512i d0  = _mm512_loadu_si512((const void*)(buf + 0));
        __m512i d1  = _mm512_loadu_si512((const void*)(buf + 64));
        __m512i d2  = _mm512_loadu_si512((const void*)(buf + 128));
        __m512i d3  = _mm512_loadu_si512((const void*)(buf + 192));
        z0 = _mm512_ternarylogic_epi64(lo0, hi0, d0, 0x96);
        z1 = _mm512_ternarylogic_epi64(lo1, hi1, d1, 0x96);
        z2 = _mm512_ternarylogic_epi64(lo2, hi2, d2, 0x96);
        z3 = _mm512_ternarylogic_epi64(lo3, hi3, d3, 0x96);
        buf += 256;
        len -= 256;
    }

    /* Fold 4 ZMMs -> 1 ZMM (64 bytes per step) */
    z0 = _mm512_ternarylogic_epi64(
        _mm512_clmulepi64_epi128(z0, k64, 0x00),
        _mm512_clmulepi64_epi128(z0, k64, 0x11), z1, 0x96);
    z0 = _mm512_ternarylogic_epi64(
        _mm512_clmulepi64_epi128(z0, k64, 0x00),
        _mm512_clmulepi64_epi128(z0, k64, 0x11), z2, 0x96);
    z0 = _mm512_ternarylogic_epi64(
        _mm512_clmulepi64_epi128(z0, k64, 0x00),
        _mm512_clmulepi64_epi128(z0, k64, 0x11), z3, 0x96);

    /* Remaining 64-byte blocks */
    while (len >= 64) {
        __m512i d = _mm512_loadu_si512((const void*)buf);
        z0 = _mm512_ternarylogic_epi64(
            _mm512_clmulepi64_epi128(z0, k64, 0x00),
            _mm512_clmulepi64_epi128(z0, k64, 0x11), d, 0x96);
        buf += 64;
        len -= 64;
    }

    /* Fold the 4 128-bit lanes of z0 into one 128-bit accumulator */
    __m128i x1 = _mm512_castsi512_si128(z0);
    __m128i x2 = _mm512_extracti32x4_epi32(z0, 1);
    __m128i x3 = _mm512_extracti32x4_epi32(z0, 2);
    __m128i x4 = _mm512_extracti32x4_epi32(z0, 3);
    __m128i x0 = k3k4;
    __m128i x5;
    x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
    x1 = _mm_xor_si128(_mm_xor_si128(x1, x2), x5);
    x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
    x1 = _mm_xor_si128(_mm_xor_si128(x1, x3), x5);
    x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
    x1 = _mm_xor_si128(_mm_xor_si128(x1, x4), x5);

    /* Remaining 16-byte blocks */
    while (len >= 16) {
        x2 = _mm_loadu_si128((const __m128i*)buf);
        x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
        x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
        x1 = _mm_xor_si128(_mm_xor_si128(x1, x2), x5);
        buf += 16;
        len -= 16;
    }

    /* 128 -> 64 bits */
    x2 = _mm_clmulepi64_si128(x1, x0, 0x10);
    x3 = _mm_setr_epi32(~0, 0, ~0, 0);
    x1 = _mm_srli_si128(x1, 8);
    x1 = _mm_xor_si128(x1, x2);
    x0 = k5k0;
    x2 = _mm_srli_si128(x1, 4);
    x1 = _mm_and_si128(x1, x3);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_xor_si128(x1, x2);

    /* Barrett reduction to 32 bits */
    x0 = poly;
    x2 = _mm_and_si128(x1, x3);
    x2 = _mm_clmulepi64_si128(x2, x0, 0x10);
    x2 = _mm_and_si128(x2, x3);
    x2 = _mm_clmulepi64_si128(x2, x0, 0x00);
    x1 = _mm_xor_si128(x1, x2);
    return (uint32_t)_mm_extract_epi32(x1, 1);
}
#endif /* CARQUET_CRC32_VPCLMUL */

/* CRC of `len` bytes (len >= 64, a multiple of 16), on the inverted register
 * as zlib keeps it internally (pass ~crc, get ~crc back). */
CRC32_TARGET
static uint32_t crc32_fold_pclmul(const uint8_t* buf, size_t len, uint32_t crc) {
    const __m128i k1k2 = _mm_set_epi64x(0x01c6e41596LL, 0x0154442bd4LL);
    const __m128i k3k4 = _mm_set_epi64x(0x00ccaa009eLL, 0x01751997d0LL);
    const __m128i k5k0 = _mm_set_epi64x(0, 0x0163cd6124LL);
    const __m128i poly = _mm_set_epi64x(0x01f7011641LL, 0x01db710641LL);
    __m128i x0, x1, x2, x3, x4, x5, x6, x7, x8, y5, y6, y7, y8;

    x1 = _mm_loadu_si128((const __m128i*)(buf + 0x00));
    x2 = _mm_loadu_si128((const __m128i*)(buf + 0x10));
    x3 = _mm_loadu_si128((const __m128i*)(buf + 0x20));
    x4 = _mm_loadu_si128((const __m128i*)(buf + 0x30));
    x1 = _mm_xor_si128(x1, _mm_cvtsi32_si128((int)crc));
    x0 = k1k2;
    buf += 64;
    len -= 64;

    /* Four 128-bit lanes folded 64 bytes at a time. */
    while (len >= 64) {
        x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
        x6 = _mm_clmulepi64_si128(x2, x0, 0x00);
        x7 = _mm_clmulepi64_si128(x3, x0, 0x00);
        x8 = _mm_clmulepi64_si128(x4, x0, 0x00);
        x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
        x2 = _mm_clmulepi64_si128(x2, x0, 0x11);
        x3 = _mm_clmulepi64_si128(x3, x0, 0x11);
        x4 = _mm_clmulepi64_si128(x4, x0, 0x11);
        y5 = _mm_loadu_si128((const __m128i*)(buf + 0x00));
        y6 = _mm_loadu_si128((const __m128i*)(buf + 0x10));
        y7 = _mm_loadu_si128((const __m128i*)(buf + 0x20));
        y8 = _mm_loadu_si128((const __m128i*)(buf + 0x30));
        x1 = _mm_xor_si128(_mm_xor_si128(x1, x5), y5);
        x2 = _mm_xor_si128(_mm_xor_si128(x2, x6), y6);
        x3 = _mm_xor_si128(_mm_xor_si128(x3, x7), y7);
        x4 = _mm_xor_si128(_mm_xor_si128(x4, x8), y8);
        buf += 64;
        len -= 64;
    }

    /* Fold the four lanes into one. */
    x0 = k3k4;
    x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
    x1 = _mm_xor_si128(_mm_xor_si128(x1, x2), x5);
    x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
    x1 = _mm_xor_si128(_mm_xor_si128(x1, x3), x5);
    x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
    x1 = _mm_xor_si128(_mm_xor_si128(x1, x4), x5);

    /* Remaining 16-byte blocks. */
    while (len >= 16) {
        x2 = _mm_loadu_si128((const __m128i*)buf);
        x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
        x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
        x1 = _mm_xor_si128(_mm_xor_si128(x1, x2), x5);
        buf += 16;
        len -= 16;
    }

    /* 128 -> 64 bits. */
    x2 = _mm_clmulepi64_si128(x1, x0, 0x10);
    x3 = _mm_setr_epi32(~0, 0, ~0, 0);
    x1 = _mm_srli_si128(x1, 8);
    x1 = _mm_xor_si128(x1, x2);
    x0 = k5k0;
    x2 = _mm_srli_si128(x1, 4);
    x1 = _mm_and_si128(x1, x3);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_xor_si128(x1, x2);

    /* Barrett reduction to 32 bits. */
    x0 = poly;
    x2 = _mm_and_si128(x1, x3);
    x2 = _mm_clmulepi64_si128(x2, x0, 0x10);
    x2 = _mm_and_si128(x2, x3);
    x2 = _mm_clmulepi64_si128(x2, x0, 0x00);
    x1 = _mm_xor_si128(x1, x2);
    return (uint32_t)_mm_extract_epi32(x1, 1);
}
#endif

/* ============================================================================
 * ARMv8: CRC32 + 4-way PMULL (+ optional ARMv8.2 EOR3)
 * ============================================================================ */

#if defined(__aarch64__) && (defined(__linux__) || defined(__APPLE__)) && \
    (defined(__GNUC__) || defined(__clang__))
#define CARQUET_CRC32_ARMV8 1
#include <arm_acle.h>
#include <arm_neon.h>

#if (defined(__clang__) && (__clang_major__ >= 10)) || \
    (!defined(__clang__) && defined(__GNUC__) && (__GNUC__ >= 9))
#define CARQUET_CRC32_ARMV8_EOR3 1
#ifdef __clang__
#define CARQUET_TARGET_ARMV8_EOR3 __attribute__((target("+crc+crypto+sha3")))
#else
#define CARQUET_TARGET_ARMV8_EOR3 __attribute__((target("arch=armv8.2-a+crc+crypto+sha3")))
#endif
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>

static int apple_sysctl_bool(const char* name) {
    int val = 0;
    size_t sz = sizeof(val);
    return (sysctlbyname(name, &val, &sz, NULL, 0) == 0 && val != 0);
}

static int cpu_has_armv8_crc(void) {
    return apple_sysctl_bool("hw.optional.arm.FEAT_CRC32") ||
           apple_sysctl_bool("hw.optional.armv8_crc32");
}

static int cpu_has_armv8_pmull(void) {
    return cpu_has_armv8_crc() &&
           apple_sysctl_bool("hw.optional.arm.FEAT_PMULL");
}

#ifdef CARQUET_CRC32_ARMV8_EOR3
static int cpu_has_armv8_sha3(void) {
    return cpu_has_armv8_pmull() &&
           (apple_sysctl_bool("hw.optional.arm.FEAT_SHA3") ||
            apple_sysctl_bool("hw.optional.armv8_2_sha3"));
}
#endif

#elif defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_PMULL
#define HWCAP_PMULL (1 << 4)
#endif
#ifndef HWCAP_CRC32
#define HWCAP_CRC32 (1 << 7)
#endif
#ifndef HWCAP_SHA3
#define HWCAP_SHA3 (1 << 17)
#endif

static int cpu_has_armv8_crc(void) {
    return (getauxval(AT_HWCAP) & HWCAP_CRC32) != 0;
}

static int cpu_has_armv8_pmull(void) {
    unsigned long hw = getauxval(AT_HWCAP);
    return (hw & (HWCAP_CRC32 | HWCAP_PMULL)) == (HWCAP_CRC32 | HWCAP_PMULL);
}

#ifdef CARQUET_CRC32_ARMV8_EOR3
static int cpu_has_armv8_sha3(void) {
    unsigned long hw = getauxval(AT_HWCAP);
    return (hw & (HWCAP_CRC32 | HWCAP_PMULL | HWCAP_SHA3)) ==
           (HWCAP_CRC32 | HWCAP_PMULL | HWCAP_SHA3);
}
#endif
#endif

__attribute__((target("+crc")))
static uint32_t crc32_armv8(uint32_t crc, const uint8_t* p, size_t n) {
    crc = ~crc;
    while (n > 0 && ((uintptr_t)p & 7)) {
        crc = __crc32b(crc, *p++);
        n--;
    }
    while (n >= 32) {
        uint64_t a, b, c, d;
        memcpy(&a, p, 8); memcpy(&b, p + 8, 8);
        memcpy(&c, p + 16, 8); memcpy(&d, p + 24, 8);
        crc = __crc32d(crc, a);
        crc = __crc32d(crc, b);
        crc = __crc32d(crc, c);
        crc = __crc32d(crc, d);
        p += 32;
        n -= 32;
    }
    while (n >= 8) {
        uint64_t a;
        memcpy(&a, p, 8);
        crc = __crc32d(crc, a);
        p += 8;
        n -= 8;
    }
    while (n > 0) {
        crc = __crc32b(crc, *p++);
        n--;
    }
    return ~crc;
}

#define CARQUET_CRC32_LOAD_U64X2(ptr) vreinterpretq_u64_u8(vld1q_u8(ptr))

/* Reflected IEEE CRC32 folding constants (64-byte and 16-byte distances). */
#define CARQUET_CRC32_K1 0x154442bd4ULL /* x^(512+32) mod P(x) */
#define CARQUET_CRC32_K2 0x1c6e41596ULL /* x^(512-32) mod P(x) */
#define CARQUET_CRC32_K3 0x1751997d0ULL /* x^(128+32) mod P(x) */
#define CARQUET_CRC32_K4 0x0ccaa009eULL /* x^(128-32) mod P(x) */

#define CARQUET_CRC32_FOLD_PMULL(x, d, kv) do {                                   \
    poly64x2_t _xp = vreinterpretq_p64_u64(x);                                    \
    uint64x2_t _lo = vreinterpretq_u64_p128(                                      \
        vmull_p64(vgetq_lane_p64(_xp, 0), vgetq_lane_p64((kv), 0)));              \
    uint64x2_t _hi = vreinterpretq_u64_p128(vmull_high_p64(_xp, (kv)));           \
    (x) = veorq_u64(veorq_u64(_lo, _hi), (d));                                    \
} while (0)

__attribute__((target("+crc+crypto")))
static uint32_t crc32_armv8_pmull(uint32_t crc, const uint8_t* p, size_t n) {
    if (n < 64) {
        return crc32_armv8(crc, p, n);
    }

    const poly64x2_t k1k2 = vreinterpretq_p64_u64(
        vcombine_u64(vcreate_u64(CARQUET_CRC32_K1), vcreate_u64(CARQUET_CRC32_K2)));
    const poly64x2_t k3k4 = vreinterpretq_p64_u64(
        vcombine_u64(vcreate_u64(CARQUET_CRC32_K3), vcreate_u64(CARQUET_CRC32_K4)));

    uint64x2_t init_v = vsetq_lane_u64(0, vdupq_n_u64((uint64_t)(~crc)), 1);
    uint64x2_t x0 = veorq_u64(CARQUET_CRC32_LOAD_U64X2(p), init_v);
    uint64x2_t x1 = CARQUET_CRC32_LOAD_U64X2(p + 16);
    uint64x2_t x2 = CARQUET_CRC32_LOAD_U64X2(p + 32);
    uint64x2_t x3 = CARQUET_CRC32_LOAD_U64X2(p + 48);
    p += 64;
    n -= 64;

    while (n >= 64) {
        uint64x2_t d0 = CARQUET_CRC32_LOAD_U64X2(p);
        uint64x2_t d1 = CARQUET_CRC32_LOAD_U64X2(p + 16);
        uint64x2_t d2 = CARQUET_CRC32_LOAD_U64X2(p + 32);
        uint64x2_t d3 = CARQUET_CRC32_LOAD_U64X2(p + 48);
        CARQUET_CRC32_FOLD_PMULL(x0, d0, k1k2);
        CARQUET_CRC32_FOLD_PMULL(x1, d1, k1k2);
        CARQUET_CRC32_FOLD_PMULL(x2, d2, k1k2);
        CARQUET_CRC32_FOLD_PMULL(x3, d3, k1k2);
        p += 64;
        n -= 64;
    }

    CARQUET_CRC32_FOLD_PMULL(x0, x1, k3k4);
    CARQUET_CRC32_FOLD_PMULL(x0, x2, k3k4);
    CARQUET_CRC32_FOLD_PMULL(x0, x3, k3k4);

    while (n >= 16) {
        uint64x2_t d = CARQUET_CRC32_LOAD_U64X2(p);
        CARQUET_CRC32_FOLD_PMULL(x0, d, k3k4);
        p += 16;
        n -= 16;
    }

    uint32_t c = __crc32d(0, vgetq_lane_u64(x0, 0));
    c = __crc32d(c, vgetq_lane_u64(x0, 1));
    while (n >= 8) {
        uint64_t a;
        memcpy(&a, p, 8);
        c = __crc32d(c, a);
        p += 8;
        n -= 8;
    }
    while (n > 0) {
        c = __crc32b(c, *p++);
        n--;
    }
    return ~c;
}

#ifdef CARQUET_CRC32_ARMV8_EOR3
#define CARQUET_CRC32_FOLD_EOR3(x, d, kv) do {                                    \
    poly64x2_t _xp = vreinterpretq_p64_u64(x);                                    \
    uint64x2_t _lo = vreinterpretq_u64_p128(                                      \
        vmull_p64(vgetq_lane_p64(_xp, 0), vgetq_lane_p64((kv), 0)));              \
    uint64x2_t _hi = vreinterpretq_u64_p128(vmull_high_p64(_xp, (kv)));           \
    (x) = veor3q_u64(_lo, _hi, (d));                                              \
} while (0)

CARQUET_TARGET_ARMV8_EOR3
static uint32_t crc32_armv8_pmull_eor3(uint32_t crc, const uint8_t* p, size_t n) {
    if (n < 64) {
        return crc32_armv8(crc, p, n);
    }

    const poly64x2_t k1k2 = vreinterpretq_p64_u64(
        vcombine_u64(vcreate_u64(CARQUET_CRC32_K1), vcreate_u64(CARQUET_CRC32_K2)));
    const poly64x2_t k3k4 = vreinterpretq_p64_u64(
        vcombine_u64(vcreate_u64(CARQUET_CRC32_K3), vcreate_u64(CARQUET_CRC32_K4)));

    uint64x2_t init_v = vsetq_lane_u64(0, vdupq_n_u64((uint64_t)(~crc)), 1);
    uint64x2_t x0 = veorq_u64(CARQUET_CRC32_LOAD_U64X2(p), init_v);
    uint64x2_t x1 = CARQUET_CRC32_LOAD_U64X2(p + 16);
    uint64x2_t x2 = CARQUET_CRC32_LOAD_U64X2(p + 32);
    uint64x2_t x3 = CARQUET_CRC32_LOAD_U64X2(p + 48);
    p += 64;
    n -= 64;

    while (n >= 64) {
        uint64x2_t d0 = CARQUET_CRC32_LOAD_U64X2(p);
        uint64x2_t d1 = CARQUET_CRC32_LOAD_U64X2(p + 16);
        uint64x2_t d2 = CARQUET_CRC32_LOAD_U64X2(p + 32);
        uint64x2_t d3 = CARQUET_CRC32_LOAD_U64X2(p + 48);
        CARQUET_CRC32_FOLD_EOR3(x0, d0, k1k2);
        CARQUET_CRC32_FOLD_EOR3(x1, d1, k1k2);
        CARQUET_CRC32_FOLD_EOR3(x2, d2, k1k2);
        CARQUET_CRC32_FOLD_EOR3(x3, d3, k1k2);
        p += 64;
        n -= 64;
    }

    CARQUET_CRC32_FOLD_EOR3(x0, x1, k3k4);
    CARQUET_CRC32_FOLD_EOR3(x0, x2, k3k4);
    CARQUET_CRC32_FOLD_EOR3(x0, x3, k3k4);

    while (n >= 16) {
        uint64x2_t d = CARQUET_CRC32_LOAD_U64X2(p);
        CARQUET_CRC32_FOLD_EOR3(x0, d, k3k4);
        p += 16;
        n -= 16;
    }

    uint32_t c = __crc32d(0, vgetq_lane_u64(x0, 0));
    c = __crc32d(c, vgetq_lane_u64(x0, 1));
    while (n >= 8) {
        uint64_t a;
        memcpy(&a, p, 8);
        c = __crc32d(c, a);
        p += 8;
        n -= 8;
    }
    while (n > 0) {
        c = __crc32b(c, *p++);
        n--;
    }
    return ~c;
}
#endif
#endif

/* ============================================================================
 * Dispatch
 * ============================================================================ */

/* 0 = not checked yet, 1 = zlib, 2 = PCLMUL, 3 = ARMv8 CRC, 4 = AVX512+VPCLMUL,
 * 5 = ARMv8 PMULL, 6 = ARMv8 PMULL+EOR3.
 * Threads checking at the same time store the same value using atomics to
 * avoid C11 data races. */
#if defined(_MSC_VER) && !defined(__clang__)
static volatile long g_crc32_impl;
static int crc32_load_impl(void) {
    return (int)_InterlockedCompareExchange(&g_crc32_impl, 0, 0);
}
static void crc32_store_impl(int v) {
    _InterlockedExchange(&g_crc32_impl, (long)v);
}
#elif defined(__GNUC__) || defined(__clang__)
static int g_crc32_impl;
static int crc32_load_impl(void) {
    return __atomic_load_n(&g_crc32_impl, __ATOMIC_RELAXED);
}
static void crc32_store_impl(int v) {
    __atomic_store_n(&g_crc32_impl, v, __ATOMIC_RELAXED);
}
#else
static volatile int g_crc32_impl;
static int crc32_load_impl(void) { return g_crc32_impl; }
static void crc32_store_impl(int v) { g_crc32_impl = v; }
#endif

static int crc32_impl(void) {
    int impl = crc32_load_impl();
    if (impl == 0) {
        impl = 1;
#if defined(CARQUET_CRC32_PCLMUL)
#if defined(CARQUET_CRC32_VPCLMUL)
        if (cpu_has_avx512_vpclmul()) impl = 4;
        else
#endif
        if (cpu_has_pclmul_sse41()) impl = 2;
#elif defined(CARQUET_CRC32_ARMV8)
#ifdef CARQUET_CRC32_ARMV8_EOR3
        if (cpu_has_armv8_sha3()) impl = 6;
        else
#endif
        if (cpu_has_armv8_pmull()) impl = 5;
        else if (cpu_has_armv8_crc()) impl = 3;
#endif
        crc32_store_impl(impl);
    }
    return impl;
}

uint32_t carquet_crc32_update(uint32_t crc, const uint8_t* data, size_t length) {
    int impl = crc32_impl();
#if defined(CARQUET_CRC32_VPCLMUL)
    if (impl == 4 && length >= 256) {
        size_t chunk = length & ~(size_t)15;
        crc = ~crc32_fold_vpclmul(data, chunk, ~crc);
        data += chunk;
        length -= chunk;
    }
#endif
#if defined(CARQUET_CRC32_PCLMUL)
    if ((impl == 2 || impl == 4) && length >= 64) {
        size_t chunk = length & ~(size_t)15;
        crc = ~crc32_fold_pclmul(data, chunk, ~crc);
        data += chunk;
        length -= chunk;
    }
#endif
#if defined(CARQUET_CRC32_ARMV8)
#ifdef CARQUET_CRC32_ARMV8_EOR3
    if (impl == 6) {
        return crc32_armv8_pmull_eor3(crc, data, length);
    }
#endif
    if (impl == 5) {
        return crc32_armv8_pmull(crc, data, length);
    }
    if (impl == 3) {
        return crc32_armv8(crc, data, length);
    }
#endif
    (void)impl;
    return length ? crc32_zlib(crc, data, length) : crc;
}

uint32_t carquet_crc32(const uint8_t* data, size_t length) {
    return carquet_crc32_update(0, data, length);
}

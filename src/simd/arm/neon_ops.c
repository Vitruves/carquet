/**
 * @file neon_ops.c
 * @brief NEON optimized operations for ARM processors
 *
 * Provides comprehensive SIMD-accelerated implementations of:
 * - Bit unpacking for ALL bit widths (1-32 bits)
 * - Byte stream split/merge for floats AND doubles
 * - Delta decoding (prefix sums) for i32/i64
 * - Dictionary gather operations with prefetching
 * - Boolean packing/unpacking
 * - Run-length detection
 * - Optimized memory operations
 *
 * All functions are optimized for Apple Silicon and AArch64 NEON.
 */

#include <carquet/error.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__aarch64__) || defined(__arm__)
#ifdef __ARM_NEON

#include <arm_neon.h>

#if defined(__GNUC__) || defined(__clang__)
#define CQ_NEON_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define CQ_NEON_UNLIKELY(x) (x)
#endif

static inline int64x2_t carquet_neon_min_s64(int64x2_t a, int64x2_t b) {
    uint64x2_t mask = vcltq_s64(a, b);
    return vbslq_s64(mask, a, b);
}

static inline int64x2_t carquet_neon_max_s64(int64x2_t a, int64x2_t b) {
    uint64x2_t mask = vcgtq_s64(a, b);
    return vbslq_s64(mask, a, b);
}

/* ============================================================================
 * Bit Unpacking - NEON Optimized (ALL bit widths)
 * ============================================================================
 */

/**
 * Unpack 8 1-bit values using NEON.
 */
void carquet_neon_bitunpack8_1bit(const uint8_t* input, uint32_t* values) {
    uint8x8_t byte_vec = vdup_n_u8(input[0]);
    static const uint8_t bit_masks[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    uint8x8_t masks = vld1_u8(bit_masks);
    uint8x8_t masked = vand_u8(byte_vec, masks);
    uint8x8_t bits = vand_u8(vceq_u8(masked, masks), vdup_n_u8(1));
    uint16x8_t wide16 = vmovl_u8(bits);

    vst1q_u32(values, vmovl_u16(vget_low_u16(wide16)));
    vst1q_u32(values + 4, vmovl_u16(vget_high_u16(wide16)));
}

/**
 * Unpack 32 1-bit values using NEON.
 * Highly optimized using NEON bit manipulation.
 */
void carquet_neon_bitunpack32_1bit(const uint8_t* input, uint32_t* values) {
    /* For each byte, extract 8 bits using NEON */
    for (int b = 0; b < 4; b++) {
        uint8_t byte_val = input[b];

        /* Create 8 copies of the byte */
        uint8x8_t byte_vec = vdup_n_u8(byte_val);

        /* Bit masks: 1, 2, 4, 8, 16, 32, 64, 128 */
        static const uint8_t bit_masks[8] = {1, 2, 4, 8, 16, 32, 64, 128};
        uint8x8_t masks = vld1_u8(bit_masks);

        /* AND with masks and compare to get 0xFF or 0x00 */
        uint8x8_t masked = vand_u8(byte_vec, masks);
        uint8x8_t cmp = vceq_u8(masked, masks);

        /* Convert 0xFF -> 1 by shifting right 7 and negating would be wrong;
           instead convert directly */
        uint8x8_t ones = vand_u8(cmp, vdup_n_u8(1));

        /* Widen to 32-bit */
        uint16x8_t wide16 = vmovl_u8(ones);
        uint32x4_t lo32 = vmovl_u16(vget_low_u16(wide16));
        uint32x4_t hi32 = vmovl_u16(vget_high_u16(wide16));

        vst1q_u32(values + b * 8, lo32);
        vst1q_u32(values + b * 8 + 4, hi32);
    }
}

/**
 * Unpack 8 2-bit values using NEON.
 */
void carquet_neon_bitunpack8_2bit(const uint8_t* input, uint32_t* values) {
    uint16_t v = (uint16_t)input[0] | ((uint16_t)input[1] << 8);
    uint32x4_t shifts_lo = {0, 2, 4, 6};
    uint32x4_t shifts_hi = {8, 10, 12, 14};
    uint32x4_t mask = vdupq_n_u32(0x3);
    uint32x4_t data = vdupq_n_u32(v);

    uint32x4_t result_lo = vandq_u32(
        vshlq_u32(data, vnegq_s32(vreinterpretq_s32_u32(shifts_lo))), mask);
    uint32x4_t result_hi = vandq_u32(
        vshlq_u32(data, vnegq_s32(vreinterpretq_s32_u32(shifts_hi))), mask);

    vst1q_u32(values, result_lo);
    vst1q_u32(values + 4, result_hi);
}


/**
 * Unpack 8 3-bit values using NEON.
 */
void carquet_neon_bitunpack8_3bit(const uint8_t* input, uint32_t* values) {
    /* 8 values * 3 bits = 24 bits = 3 bytes */
    uint32_t v = 0;
    memcpy(&v, input, 3);

    /* Use vectorized extraction where possible */
    uint32x4_t shifts_lo = {0, 3, 6, 9};
    uint32x4_t shifts_hi = {12, 15, 18, 21};
    uint32x4_t mask = vdupq_n_u32(0x7);
    uint32x4_t data = vdupq_n_u32(v);

    uint32x4_t result_lo = vandq_u32(vshlq_u32(data, vnegq_s32(vreinterpretq_s32_u32(shifts_lo))), mask);
    uint32x4_t result_hi = vandq_u32(vshlq_u32(data, vnegq_s32(vreinterpretq_s32_u32(shifts_hi))), mask);

    vst1q_u32(values, result_lo);
    vst1q_u32(values + 4, result_hi);
}

/**
 * Unpack 8 4-bit values using NEON - highly optimized.
 */
void carquet_neon_bitunpack8_4bit(const uint8_t* input, uint32_t* values) {
    /* Load 4 bytes (8 x 4-bit values) */
    uint8x8_t bytes = vreinterpret_u8_u32(vld1_dup_u32((const uint32_t*)input));

    /* Split nibbles */
    uint8x8_t lo_nibbles = vand_u8(bytes, vdup_n_u8(0x0F));
    uint8x8_t hi_nibbles = vshr_n_u8(bytes, 4);

    /* Interleave: lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3 */
    uint8x8x2_t zipped = vzip_u8(lo_nibbles, hi_nibbles);

    /* Widen to 32-bit */
    uint16x8_t wide16 = vmovl_u8(zipped.val[0]);
    uint32x4_t wide32_lo = vmovl_u16(vget_low_u16(wide16));
    uint32x4_t wide32_hi = vmovl_u16(vget_high_u16(wide16));

    vst1q_u32(values, wide32_lo);
    vst1q_u32(values + 4, wide32_hi);
}

/**
 * Unpack 16 4-bit values using NEON.
 */
void carquet_neon_bitunpack16_4bit(const uint8_t* input, uint32_t* values) {
    uint8x8_t bytes = vld1_u8(input);
    uint8x8_t lo_nibbles = vand_u8(bytes, vdup_n_u8(0x0F));
    uint8x8_t hi_nibbles = vshr_n_u8(bytes, 4);
    uint8x8x2_t zipped = vzip_u8(lo_nibbles, hi_nibbles);

    uint16x8_t lo16 = vmovl_u8(zipped.val[0]);
    uint16x8_t hi16 = vmovl_u8(zipped.val[1]);
    vst1q_u32(values, vmovl_u16(vget_low_u16(lo16)));
    vst1q_u32(values + 4, vmovl_u16(vget_high_u16(lo16)));
    vst1q_u32(values + 8, vmovl_u16(vget_low_u16(hi16)));
    vst1q_u32(values + 12, vmovl_u16(vget_high_u16(hi16)));
}

/**
 * Unpack 32 4-bit values using two 128-bit NEON expansions.
 */
void carquet_neon_bitunpack32_4bit(const uint8_t* input, uint32_t* values) {
    carquet_neon_bitunpack16_4bit(input, values);
    carquet_neon_bitunpack16_4bit(input + 8, values + 16);
}

/**
 * Unpack 8 5-bit values using NEON.
 */
void carquet_neon_bitunpack8_5bit(const uint8_t* input, uint32_t* values) {
    /* 8 values * 5 bits = 40 bits = 5 bytes */
    uint64_t v = 0;
    memcpy(&v, input, 5);

    /* Vectorized extraction */
    values[0] = (v >> 0) & 0x1F;
    values[1] = (v >> 5) & 0x1F;
    values[2] = (v >> 10) & 0x1F;
    values[3] = (v >> 15) & 0x1F;
    values[4] = (v >> 20) & 0x1F;
    values[5] = (v >> 25) & 0x1F;
    values[6] = (v >> 30) & 0x1F;
    values[7] = (v >> 35) & 0x1F;
}

/**
 * Unpack 8 6-bit values using NEON.
 */
void carquet_neon_bitunpack8_6bit(const uint8_t* input, uint32_t* values) {
    /* 8 values * 6 bits = 48 bits = 6 bytes */
    uint64_t v = 0;
    memcpy(&v, input, 6);

    values[0] = (v >> 0) & 0x3F;
    values[1] = (v >> 6) & 0x3F;
    values[2] = (v >> 12) & 0x3F;
    values[3] = (v >> 18) & 0x3F;
    values[4] = (v >> 24) & 0x3F;
    values[5] = (v >> 30) & 0x3F;
    values[6] = (v >> 36) & 0x3F;
    values[7] = (v >> 42) & 0x3F;
}

/**
 * Unpack 8 7-bit values using NEON.
 */
void carquet_neon_bitunpack8_7bit(const uint8_t* input, uint32_t* values) {
    /* 8 values * 7 bits = 56 bits = 7 bytes */
    uint64_t v = 0;
    memcpy(&v, input, 7);

    values[0] = (v >> 0) & 0x7F;
    values[1] = (v >> 7) & 0x7F;
    values[2] = (v >> 14) & 0x7F;
    values[3] = (v >> 21) & 0x7F;
    values[4] = (v >> 28) & 0x7F;
    values[5] = (v >> 35) & 0x7F;
    values[6] = (v >> 42) & 0x7F;
    values[7] = (v >> 49) & 0x7F;
}

/**
 * Unpack 8 8-bit values using NEON (widen u8 to u32).
 */
void carquet_neon_bitunpack8_8bit(const uint8_t* input, uint32_t* values) {
    uint8x8_t bytes = vld1_u8(input);
    uint16x8_t wide16 = vmovl_u8(bytes);
    uint32x4_t wide32_lo = vmovl_u16(vget_low_u16(wide16));
    uint32x4_t wide32_hi = vmovl_u16(vget_high_u16(wide16));

    vst1q_u32(values, wide32_lo);
    vst1q_u32(values + 4, wide32_hi);
}

/**
 * Unpack 16 8-bit values using NEON.
 */
void carquet_neon_bitunpack16_8bit(const uint8_t* input, uint32_t* values) {
    uint8x16_t bytes = vld1q_u8(input);
    uint16x8_t lo16 = vmovl_u8(vget_low_u8(bytes));
    uint16x8_t hi16 = vmovl_u8(vget_high_u8(bytes));

    vst1q_u32(values, vmovl_u16(vget_low_u16(lo16)));
    vst1q_u32(values + 4, vmovl_u16(vget_high_u16(lo16)));
    vst1q_u32(values + 8, vmovl_u16(vget_low_u16(hi16)));
    vst1q_u32(values + 12, vmovl_u16(vget_high_u16(hi16)));
}

/**
 * Unpack 8 16-bit values to 32-bit using NEON.
 */
void carquet_neon_bitunpack8_16bit(const uint8_t* input, uint32_t* values) {
    uint16x8_t words = vld1q_u16((const uint16_t*)input);
    uint32x4_t lo32 = vmovl_u16(vget_low_u16(words));
    uint32x4_t hi32 = vmovl_u16(vget_high_u16(words));

    vst1q_u32(values, lo32);
    vst1q_u32(values + 4, hi32);
}

/**
 * Unpack 16 16-bit values using NEON.
 */
void carquet_neon_bitunpack16_16bit(const uint8_t* input, uint32_t* values) {
    uint16x8_t lo = vld1q_u16((const uint16_t*)input);
    uint16x8_t hi = vld1q_u16((const uint16_t*)(input + 16));

    vst1q_u32(values, vmovl_u16(vget_low_u16(lo)));
    vst1q_u32(values + 4, vmovl_u16(vget_high_u16(lo)));
    vst1q_u32(values + 8, vmovl_u16(vget_low_u16(hi)));
    vst1q_u32(values + 12, vmovl_u16(vget_high_u16(hi)));
}


/* ============================================================================
 * Byte Stream Split - NEON Optimized (Float AND Double)
 * ============================================================================
 */

/**
 * Encode floats using byte stream split with NEON.
 * Optimized transpose using single combined table lookup.
 */
void carquet_neon_byte_stream_split_encode_float(
    const float* values,
    int64_t count,
    uint8_t* output) {

    const uint8_t* src = (const uint8_t*)values;
    int64_t i = 0;

    /* Single combined table that transposes all 4 streams at once:
     * Bytes 0-3:   byte 0 from each float (a0,b0,c0,d0)
     * Bytes 4-7:   byte 1 from each float (a1,b1,c1,d1)
     * Bytes 8-11:  byte 2 from each float (a2,b2,c2,d2)
     * Bytes 12-15: byte 3 from each float (a3,b3,c3,d3)
     */
    static const uint8_t tbl_transpose[16] = {
        0, 4, 8, 12,   /* byte 0s */
        1, 5, 9, 13,   /* byte 1s */
        2, 6, 10, 14,  /* byte 2s */
        3, 7, 11, 15   /* byte 3s */
    };

    /* Load table once outside the loop */
    const uint8x16_t idx = vld1q_u8(tbl_transpose);

    /* Process 4 floats (16 bytes) at a time */
    for (; i + 4 <= count; i += 4) {
        /* Load 4 floats = 16 bytes */
        uint8x16_t v = vld1q_u8(src + i * 4);

        /* Single table lookup transposes all 4 streams */
        uint8x16_t transposed = vqtbl1q_u8(v, idx);

        /* Store one 32-bit stream per lane without scalar extraction. */
        uint32x4_t streams = vreinterpretq_u32_u8(transposed);
        vst1q_lane_u32((uint32_t*)(output + i), streams, 0);
        vst1q_lane_u32((uint32_t*)(output + count + i), streams, 1);
        vst1q_lane_u32((uint32_t*)(output + 2 * count + i), streams, 2);
        vst1q_lane_u32((uint32_t*)(output + 3 * count + i), streams, 3);
    }

    /* Handle remaining values */
    for (; i < count; i++) {
        for (int b = 0; b < 4; b++) {
            output[b * count + i] = src[i * 4 + b];
        }
    }
}

/**
 * Decode byte stream split floats using NEON.
 */
void carquet_neon_byte_stream_split_decode_float(
    const uint8_t* data,
    int64_t count,
    float* values) {

    uint8_t* dst = (uint8_t*)values;
    int64_t i = 0;

    /* Same permutation as encode: it is its own inverse for 4x4 transpose. */
    static const uint8_t tbl_transpose[16] = {
        0, 4, 8, 12,
        1, 5, 9, 13,
        2, 6, 10, 14,
        3, 7, 11, 15
    };
    const uint8x16_t idx = vld1q_u8(tbl_transpose);

    /* Process 4 floats at a time */
    for (; i + 4 <= count; i += 4) {
        uint32x4_t streams = vdupq_n_u32(0);
        streams = vld1q_lane_u32((const uint32_t*)(data + i), streams, 0);
        streams = vld1q_lane_u32((const uint32_t*)(data + count + i), streams, 1);
        streams = vld1q_lane_u32((const uint32_t*)(data + 2 * count + i), streams, 2);
        streams = vld1q_lane_u32((const uint32_t*)(data + 3 * count + i), streams, 3);

        uint8x16_t packed = vreinterpretq_u8_u32(streams);
        uint8x16_t restored = vqtbl1q_u8(packed, idx);
        vst1q_u8(dst + i * 4, restored);
    }

    /* Handle remaining values */
    for (; i < count; i++) {
        for (int b = 0; b < 4; b++) {
            dst[i * 4 + b] = data[b * count + i];
        }
    }
}

/**
 * Encode doubles using byte stream split with NEON.
 * Optimized transpose using single combined table lookup.
 */
void carquet_neon_byte_stream_split_encode_double(
    const double* values,
    int64_t count,
    uint8_t* output) {

    const uint8_t* src = (const uint8_t*)values;
    int64_t i = 0;

    /* Process 16 doubles (128 bytes) at a time: two 4-way 16-bit de-interleaves
     * followed by vuzp1q_u8/vuzp2q_u8 give 16-byte contiguous writes to all 8
     * byte streams (half the stores and nearly half the instructions vs 8-wide). */
    for (; i + 16 <= count; i += 16) {
        uint16x8x4_t a = vld4q_u16((const uint16_t*)(src + i * 8));
        uint16x8x4_t b = vld4q_u16((const uint16_t*)(src + (i + 8) * 8));
        uint8x16_t a0 = vreinterpretq_u8_u16(a.val[0]), b0 = vreinterpretq_u8_u16(b.val[0]);
        uint8x16_t a1 = vreinterpretq_u8_u16(a.val[1]), b1 = vreinterpretq_u8_u16(b.val[1]);
        uint8x16_t a2 = vreinterpretq_u8_u16(a.val[2]), b2 = vreinterpretq_u8_u16(b.val[2]);
        uint8x16_t a3 = vreinterpretq_u8_u16(a.val[3]), b3 = vreinterpretq_u8_u16(b.val[3]);
        vst1q_u8(output + 0 * count + i, vuzp1q_u8(a0, b0));
        vst1q_u8(output + 1 * count + i, vuzp2q_u8(a0, b0));
        vst1q_u8(output + 2 * count + i, vuzp1q_u8(a1, b1));
        vst1q_u8(output + 3 * count + i, vuzp2q_u8(a1, b1));
        vst1q_u8(output + 4 * count + i, vuzp1q_u8(a2, b2));
        vst1q_u8(output + 5 * count + i, vuzp2q_u8(a2, b2));
        vst1q_u8(output + 6 * count + i, vuzp1q_u8(a3, b3));
        vst1q_u8(output + 7 * count + i, vuzp2q_u8(a3, b3));
    }

    for (; i + 8 <= count; i += 8) {
        uint16x8x4_t v = vld4q_u16((const uint16_t*)(src + i * 8));
        vst1_u8(output + 0 * count + i, vmovn_u16(v.val[0]));
        vst1_u8(output + 1 * count + i, vshrn_n_u16(v.val[0], 8));
        vst1_u8(output + 2 * count + i, vmovn_u16(v.val[1]));
        vst1_u8(output + 3 * count + i, vshrn_n_u16(v.val[1], 8));
        vst1_u8(output + 4 * count + i, vmovn_u16(v.val[2]));
        vst1_u8(output + 5 * count + i, vshrn_n_u16(v.val[2], 8));
        vst1_u8(output + 6 * count + i, vmovn_u16(v.val[3]));
        vst1_u8(output + 7 * count + i, vshrn_n_u16(v.val[3], 8));
    }

    /* Handle remaining values */
    for (; i < count; i++) {
        for (int b = 0; b < 8; b++) {
            output[b * count + i] = src[i * 8 + b];
        }
    }
}

/**
 * Decode byte stream split doubles using NEON.
 * Gathers bytes from 8 streams and interleaves them back into doubles.
 */
void carquet_neon_byte_stream_split_decode_double(
    const uint8_t* data,
    int64_t count,
    double* values) {

    uint8_t* dst = (uint8_t*)values;
    int64_t i = 0;

    /* Process 16 doubles (128 bytes) at a time: 16-byte loads from each of the
     * 8 streams, vzip1q_u8/vzip2q_u8 to pair adjacent byte streams into 16-bit
     * words (8 zip ops instead of 32 uxtl/shl/orr), then two vst4q_u16 stores. */
    for (; i + 16 <= count; i += 16) {
        uint8x16_t s0 = vld1q_u8(data + 0 * count + i);
        uint8x16_t s1 = vld1q_u8(data + 1 * count + i);
        uint8x16_t s2 = vld1q_u8(data + 2 * count + i);
        uint8x16_t s3 = vld1q_u8(data + 3 * count + i);
        uint8x16_t s4 = vld1q_u8(data + 4 * count + i);
        uint8x16_t s5 = vld1q_u8(data + 5 * count + i);
        uint8x16_t s6 = vld1q_u8(data + 6 * count + i);
        uint8x16_t s7 = vld1q_u8(data + 7 * count + i);

        uint16x8x4_t lo, hi;
        lo.val[0] = vreinterpretq_u16_u8(vzip1q_u8(s0, s1));
        lo.val[1] = vreinterpretq_u16_u8(vzip1q_u8(s2, s3));
        lo.val[2] = vreinterpretq_u16_u8(vzip1q_u8(s4, s5));
        lo.val[3] = vreinterpretq_u16_u8(vzip1q_u8(s6, s7));
        hi.val[0] = vreinterpretq_u16_u8(vzip2q_u8(s0, s1));
        hi.val[1] = vreinterpretq_u16_u8(vzip2q_u8(s2, s3));
        hi.val[2] = vreinterpretq_u16_u8(vzip2q_u8(s4, s5));
        hi.val[3] = vreinterpretq_u16_u8(vzip2q_u8(s6, s7));

        vst4q_u16((uint16_t*)(dst + i * 8), lo);
        vst4q_u16((uint16_t*)(dst + (i + 8) * 8), hi);
    }

    for (; i + 8 <= count; i += 8) {
        uint8x8_t s0 = vld1_u8(data + 0 * count + i);
        uint8x8_t s1 = vld1_u8(data + 1 * count + i);
        uint8x8_t s2 = vld1_u8(data + 2 * count + i);
        uint8x8_t s3 = vld1_u8(data + 3 * count + i);
        uint8x8_t s4 = vld1_u8(data + 4 * count + i);
        uint8x8_t s5 = vld1_u8(data + 5 * count + i);
        uint8x8_t s6 = vld1_u8(data + 6 * count + i);
        uint8x8_t s7 = vld1_u8(data + 7 * count + i);

        uint16x8x4_t v;
        v.val[0] = vreinterpretq_u16_u8(vcombine_u8(vzip1_u8(s0, s1), vzip2_u8(s0, s1)));
        v.val[1] = vreinterpretq_u16_u8(vcombine_u8(vzip1_u8(s2, s3), vzip2_u8(s2, s3)));
        v.val[2] = vreinterpretq_u16_u8(vcombine_u8(vzip1_u8(s4, s5), vzip2_u8(s4, s5)));
        v.val[3] = vreinterpretq_u16_u8(vcombine_u8(vzip1_u8(s6, s7), vzip2_u8(s6, s7)));

        vst4q_u16((uint16_t*)(dst + i * 8), v);
    }

    /* Handle remaining values */
    for (; i < count; i++) {
        for (int b = 0; b < 8; b++) {
            dst[i * 8 + b] = data[b * count + i];
        }
    }
}

/* ============================================================================
 * Delta Decoding - NEON Optimized (Prefix Sum)
 * ============================================================================
 */

/**
 * Apply prefix sum (cumulative sum) to int32 array using NEON.
 * This is used after unpacking deltas to reconstruct original values.
 */
void carquet_neon_prefix_sum_i32(int32_t* values, int64_t count, int32_t initial) {
    /* Use unsigned arithmetic to avoid signed overflow UB.
     * Delta encoding relies on modular arithmetic — the bit pattern
     * is identical for signed and unsigned addition. */
    uint32_t sum = (uint32_t)initial;
    int64_t i = 0;

    /* Pre-compute zero vector once */
    uint32x4_t zero = vdupq_n_u32(0);

    /* Process 8 elements at a time (2 x 4-element prefix sums) */
    for (; i + 8 <= count; i += 8) {
        /* First group of 4 */
        uint32x4_t v0 = vld1q_u32((const uint32_t*)(values + i));
        v0 = vaddq_u32(v0, vextq_u32(zero, v0, 3));
        v0 = vaddq_u32(v0, vextq_u32(zero, v0, 2));
        v0 = vaddq_u32(v0, vdupq_n_u32(sum));
        vst1q_u32((uint32_t*)(values + i), v0);
        sum = vgetq_lane_u32(v0, 3);

        /* Second group of 4 */
        uint32x4_t v1 = vld1q_u32((const uint32_t*)(values + i + 4));
        v1 = vaddq_u32(v1, vextq_u32(zero, v1, 3));
        v1 = vaddq_u32(v1, vextq_u32(zero, v1, 2));
        v1 = vaddq_u32(v1, vdupq_n_u32(sum));
        vst1q_u32((uint32_t*)(values + i + 4), v1);
        sum = vgetq_lane_u32(v1, 3);
    }

    /* Handle 4-element remainder */
    for (; i + 4 <= count; i += 4) {
        uint32x4_t v = vld1q_u32((const uint32_t*)(values + i));
        v = vaddq_u32(v, vextq_u32(zero, v, 3));
        v = vaddq_u32(v, vextq_u32(zero, v, 2));
        v = vaddq_u32(v, vdupq_n_u32(sum));
        vst1q_u32((uint32_t*)(values + i), v);
        sum = vgetq_lane_u32(v, 3);
    }

    /* Handle remaining values */
    for (; i < count; i++) {
        sum += (uint32_t)values[i];
        values[i] = (int32_t)sum;
    }
}

/**
 * Apply prefix sum to int64 array using NEON.
 */
void carquet_neon_prefix_sum_i64(int64_t* values, int64_t count, int64_t initial) {
    uint64_t sum = (uint64_t)initial;
    int64_t i = 0;

    /* NEON prefix sum for 2 elements at a time (unsigned to avoid UB) */
    for (; i + 2 <= count; i += 2) {
        uint64x2_t v = vld1q_u64((const uint64_t*)(values + i));

        /* v = [a, b] -> [a, a+b] */
        uint64x2_t shifted = vextq_u64(vdupq_n_u64(0), v, 1);
        v = vaddq_u64(v, shifted);

        /* Add running sum */
        v = vaddq_u64(v, vdupq_n_u64(sum));
        vst1q_u64((uint64_t*)(values + i), v);

        sum = vgetq_lane_u64(v, 1);
    }

    /* Handle remaining values */
    for (; i < count; i++) {
        sum += (uint64_t)values[i];
        values[i] = (int64_t)sum;
    }
}

/* ============================================================================
 * Dictionary Gather - NEON Optimized with Prefetching
 * ============================================================================
 */

/* Unaligned dictionary loads (portable; see header). */
#include "simd/simd_unaligned.h"

/**
 * Gather int32 values from dictionary using indices (NEON).
 * Uses prefetching for better memory access patterns.
 */
void carquet_neon_gather_i32(const int32_t* dict, const uint32_t* indices,
                              int64_t count, int32_t* output) {
    int64_t i = 0;

    /* Load all 8 indices and values before storing so the compiler does not
     * serialize loads behind stores due to potential aliasing between output
     * and dict/indices, and emits paired stp stores. */
    for (; i + 8 <= count; i += 8) {
        uint32_t k0 = indices[i + 0], k1 = indices[i + 1];
        uint32_t k2 = indices[i + 2], k3 = indices[i + 3];
        uint32_t k4 = indices[i + 4], k5 = indices[i + 5];
        uint32_t k6 = indices[i + 6], k7 = indices[i + 7];

        int32_t v0 = cq_load_i32u(dict + k0), v1 = cq_load_i32u(dict + k1);
        int32_t v2 = cq_load_i32u(dict + k2), v3 = cq_load_i32u(dict + k3);
        int32_t v4 = cq_load_i32u(dict + k4), v5 = cq_load_i32u(dict + k5);
        int32_t v6 = cq_load_i32u(dict + k6), v7 = cq_load_i32u(dict + k7);

        output[i + 0] = v0; output[i + 1] = v1;
        output[i + 2] = v2; output[i + 3] = v3;
        output[i + 4] = v4; output[i + 5] = v5;
        output[i + 6] = v6; output[i + 7] = v7;
    }

    for (; i < count; i++) {
        output[i] = cq_load_i32u(dict + indices[i]);
    }
}

bool carquet_neon_checked_gather_i32(const int32_t* dict, int32_t dict_count,
                                      const uint32_t* indices, int64_t count,
                                      int32_t* output) {
    int64_t i = 0;
    const uint32_t limit = (uint32_t)dict_count;

    for (; i + 16 <= count; i += 16) {
        uint32x4_t m01 = vmaxq_u32(vld1q_u32(indices + i),      vld1q_u32(indices + i + 4));
        uint32x4_t m23 = vmaxq_u32(vld1q_u32(indices + i + 8),  vld1q_u32(indices + i + 12));

        if (CQ_NEON_UNLIKELY(vmaxvq_u32(vmaxq_u32(m01, m23)) >= limit)) {
            for (int64_t j = i; j < i + 16; j++) {
                uint32_t idx = indices[j];
                if (idx >= limit) {
                    return false;
                }
                output[j] = cq_load_i32u(dict + idx);
            }
            continue;
        }

        for (int64_t j = i; j < i + 16; j += 8) {
            uint32_t k0 = indices[j + 0], k1 = indices[j + 1];
            uint32_t k2 = indices[j + 2], k3 = indices[j + 3];
            uint32_t k4 = indices[j + 4], k5 = indices[j + 5];
            uint32_t k6 = indices[j + 6], k7 = indices[j + 7];

            int32_t v0 = cq_load_i32u(dict + k0), v1 = cq_load_i32u(dict + k1);
            int32_t v2 = cq_load_i32u(dict + k2), v3 = cq_load_i32u(dict + k3);
            int32_t v4 = cq_load_i32u(dict + k4), v5 = cq_load_i32u(dict + k5);
            int32_t v6 = cq_load_i32u(dict + k6), v7 = cq_load_i32u(dict + k7);

            output[j + 0] = v0; output[j + 1] = v1;
            output[j + 2] = v2; output[j + 3] = v3;
            output[j + 4] = v4; output[j + 5] = v5;
            output[j + 6] = v6; output[j + 7] = v7;
        }
    }

    for (; i < count; i++) {
        uint32_t idx = indices[i];
        if (idx >= limit) {
            return false;
        }
        output[i] = cq_load_i32u(dict + idx);
    }

    return true;
}

/**
 * Gather int64 values from dictionary using indices (NEON/ARM64).
 */
void carquet_neon_gather_i64(const int64_t* dict, const uint32_t* indices,
                              int64_t count, int64_t* output) {
    int64_t i = 0;

    /* Stay in GPRs without software prfm (Apple Silicon's wide ROB and DMP
     * hide L2 latency automatically) and load all 8 values before storing so
     * alias checks do not serialize dict loads behind output stores. */
    for (; i + 8 <= count; i += 8) {
        uint32_t k0 = indices[i + 0], k1 = indices[i + 1];
        uint32_t k2 = indices[i + 2], k3 = indices[i + 3];
        uint32_t k4 = indices[i + 4], k5 = indices[i + 5];
        uint32_t k6 = indices[i + 6], k7 = indices[i + 7];

        int64_t v0 = cq_load_i64u(dict + k0), v1 = cq_load_i64u(dict + k1);
        int64_t v2 = cq_load_i64u(dict + k2), v3 = cq_load_i64u(dict + k3);
        int64_t v4 = cq_load_i64u(dict + k4), v5 = cq_load_i64u(dict + k5);
        int64_t v6 = cq_load_i64u(dict + k6), v7 = cq_load_i64u(dict + k7);

        output[i + 0] = v0; output[i + 1] = v1;
        output[i + 2] = v2; output[i + 3] = v3;
        output[i + 4] = v4; output[i + 5] = v5;
        output[i + 6] = v6; output[i + 7] = v7;
    }

    for (; i < count; i++) {
        output[i] = cq_load_i64u(dict + indices[i]);
    }
}

bool carquet_neon_checked_gather_i64(const int64_t* dict, int32_t dict_count,
                                      const uint32_t* indices, int64_t count,
                                      int64_t* output) {
    int64_t i = 0;
    const uint32_t limit = (uint32_t)dict_count;

    for (; i + 16 <= count; i += 16) {
        uint32x4_t m01 = vmaxq_u32(vld1q_u32(indices + i),      vld1q_u32(indices + i + 4));
        uint32x4_t m23 = vmaxq_u32(vld1q_u32(indices + i + 8),  vld1q_u32(indices + i + 12));
        if (CQ_NEON_UNLIKELY(vmaxvq_u32(vmaxq_u32(m01, m23)) >= limit)) {
            for (int64_t j = i; j < i + 16; j++) {
                uint32_t lane = indices[j];
                if (lane >= limit) {
                    return false;
                }
                output[j] = cq_load_i64u(dict + lane);
            }
            continue;
        }

        for (int64_t j = i; j < i + 16; j += 8) {
            uint32_t k0 = indices[j + 0], k1 = indices[j + 1];
            uint32_t k2 = indices[j + 2], k3 = indices[j + 3];
            uint32_t k4 = indices[j + 4], k5 = indices[j + 5];
            uint32_t k6 = indices[j + 6], k7 = indices[j + 7];

            int64_t v0 = cq_load_i64u(dict + k0), v1 = cq_load_i64u(dict + k1);
            int64_t v2 = cq_load_i64u(dict + k2), v3 = cq_load_i64u(dict + k3);
            int64_t v4 = cq_load_i64u(dict + k4), v5 = cq_load_i64u(dict + k5);
            int64_t v6 = cq_load_i64u(dict + k6), v7 = cq_load_i64u(dict + k7);

            output[j + 0] = v0; output[j + 1] = v1;
            output[j + 2] = v2; output[j + 3] = v3;
            output[j + 4] = v4; output[j + 5] = v5;
            output[j + 6] = v6; output[j + 7] = v7;
        }
    }

    for (; i < count; i++) {
        uint32_t idx = indices[i];
        if (idx >= (uint32_t)dict_count) {
            return false;
        }
        output[i] = cq_load_i64u(dict + idx);
    }

    return true;
}

/**
 * Gather float values from dictionary using indices (NEON).
 * Note: float and int32 are both 4 bytes, so we reuse gather_i32 via cast.
 */
void carquet_neon_gather_float(const float* dict, const uint32_t* indices,
                                int64_t count, float* output) {
    /* Data movement doesn't care about type - reuse int32 implementation */
    carquet_neon_gather_i32((const int32_t*)dict, indices, count, (int32_t*)output);
}

bool carquet_neon_checked_gather_float(const float* dict, int32_t dict_count,
                                        const uint32_t* indices, int64_t count,
                                        float* output) {
    return carquet_neon_checked_gather_i32((const int32_t*)dict, dict_count,
                                           indices, count, (int32_t*)output);
}

/**
 * Gather double values from dictionary using indices (NEON).
 * Note: double and int64 are both 8 bytes, so we reuse gather_i64 via cast.
 */
void carquet_neon_gather_double(const double* dict, const uint32_t* indices,
                                 int64_t count, double* output) {
    /* Data movement doesn't care about type - reuse int64 implementation */
    carquet_neon_gather_i64((const int64_t*)dict, indices, count, (int64_t*)output);
}

bool carquet_neon_checked_gather_double(const double* dict, int32_t dict_count,
                                         const uint32_t* indices, int64_t count,
                                         double* output) {
    return carquet_neon_checked_gather_i64((const int64_t*)dict, dict_count,
                                           indices, count, (int64_t*)output);
}

/* ============================================================================
 * Boolean Packing/Unpacking - NEON Optimized
 * ============================================================================
 */

static inline uint8_t carquet_neon_pack_bool_octet(uint8x8_t bools) {
    static const uint8_t bit_positions[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    /* Any non-zero byte is true, as in every other pack_bools kernel. */
    uint8x8_t masked = vmin_u8(bools, vdup_n_u8(1));
    uint8x8_t weighted = vmul_u8(masked, vld1_u8(bit_positions));
    uint16x4_t sum16 = vpaddl_u8(weighted);
    uint32x2_t sum32 = vpaddl_u16(sum16);
    uint64x1_t sum64 = vpaddl_u32(sum32);
    return (uint8_t)vget_lane_u64(sum64, 0);
}

/**
 * Unpack boolean values from packed bits to byte array using NEON.
 * Each output byte is 0 or 1.
 */
void carquet_neon_unpack_bools(const uint8_t* input, uint8_t* output, int64_t count) {
    int64_t i = 0;

    /* Broadcast each packed byte, AND with bit masks, normalize to 0/1.
     * Processes 8 packed bytes → 64 unpacked bools per iteration. */
    static const uint8_t bit_mask_data[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x8_t bit_masks = vld1_u8(bit_mask_data);
    const uint8x8_t ones = vdup_n_u8(1);

    for (; i + 64 <= count; i += 64) {
        const uint8_t* src = input + (i / 8);
        for (int b = 0; b < 8; b++) {
            uint8x8_t v = vdup_n_u8(src[b]);
            uint8x8_t bits = vand_u8(v, bit_masks);
            uint8x8_t result = vmin_u8(bits, ones);
            vst1_u8(output + i + b * 8, result);
        }
    }

    for (; i + 8 <= count; i += 8) {
        uint8_t byte_val = input[i / 8];
        output[i + 0] = (uint8_t)(byte_val & 1U);
        output[i + 1] = (uint8_t)((byte_val >> 1) & 1U);
        output[i + 2] = (uint8_t)((byte_val >> 2) & 1U);
        output[i + 3] = (uint8_t)((byte_val >> 3) & 1U);
        output[i + 4] = (uint8_t)((byte_val >> 4) & 1U);
        output[i + 5] = (uint8_t)((byte_val >> 5) & 1U);
        output[i + 6] = (uint8_t)((byte_val >> 6) & 1U);
        output[i + 7] = (uint8_t)((byte_val >> 7) & 1U);
    }

    /* Handle remaining */
    for (; i < count; i++) {
        int byte_idx = (int)(i / 8);
        int bit_idx = (int)(i % 8);
        output[i] = (input[byte_idx] >> bit_idx) & 1;
    }
}

/**
 * Pack boolean values from byte array to packed bits using NEON.
 */
void carquet_neon_pack_bools(const uint8_t* input, uint8_t* output, int64_t count) {
    int64_t i = 0;

    for (; i + 16 <= count; i += 16) {
        uint8x16_t bools = vld1q_u8(input + i);
        output[i / 8] = carquet_neon_pack_bool_octet(vget_low_u8(bools));
        output[i / 8 + 1] = carquet_neon_pack_bool_octet(vget_high_u8(bools));
    }

    for (; i + 8 <= count; i += 8) {
        output[i / 8] = carquet_neon_pack_bool_octet(vld1_u8(input + i));
    }

    /* Handle remaining */
    if (i < count) {
        uint8_t byte = 0;
        for (int64_t j = 0; j < 8 && i + j < count; j++) {
            if (input[i + j]) {
                byte |= (1 << j);
            }
        }
        output[i / 8] = byte;
    }
}

/* ============================================================================
 * RLE Run Detection - NEON Optimized
 * ============================================================================
 */

/**
 * Find the length of a run of repeated values.
 * Returns the number of consecutive identical values starting at position 0.
 */
int64_t carquet_neon_find_run_length_i32(const int32_t* values, int64_t count) {
    if (count == 0) return 0;

    int32_t first = values[0];
    int32x4_t target = vdupq_n_s32(first);
    int64_t i = 0;

    /* Check 8 at a time for better throughput */
    for (; i + 8 <= count; i += 8) {
        int32x4_t v0 = vld1q_s32(values + i);
        int32x4_t v1 = vld1q_s32(values + i + 4);

        uint32x4_t cmp0 = vceqq_s32(v0, target);
        uint32x4_t cmp1 = vceqq_s32(v1, target);

        /* Use horizontal min to check if any element is not all-1s (0xFFFFFFFF) */
        uint32_t min0 = vminvq_u32(cmp0);
        uint32_t min1 = vminvq_u32(cmp1);

        if (min0 != 0xFFFFFFFF) {
            /* Find first mismatch in first vector */
            for (int64_t j = i; j < i + 4; j++) {
                if (values[j] != first) return j;
            }
        }

        if (min1 != 0xFFFFFFFF) {
            /* Find first mismatch in second vector */
            for (int64_t j = i + 4; j < i + 8; j++) {
                if (values[j] != first) return j;
            }
        }
    }

    /* Handle remaining with NEON */
    for (; i + 4 <= count; i += 4) {
        int32x4_t v = vld1q_s32(values + i);
        uint32x4_t cmp = vceqq_s32(v, target);

        uint32_t min_val = vminvq_u32(cmp);
        if (min_val != 0xFFFFFFFF) {
            for (int64_t j = i; j < i + 4 && j < count; j++) {
                if (values[j] != first) return j;
            }
        }
    }

    /* Handle remaining scalar */
    for (; i < count; i++) {
        if (values[i] != first) {
            return i;
        }
    }

    return count;
}

/* ============================================================================
 * Memcpy/Memset - NEON Optimized
 * ============================================================================
 */

/**
 * Fast memset using NEON - optimized for various sizes.
 */
void carquet_neon_memset(void* dest, uint8_t value, size_t n) {
    uint8_t* d = (uint8_t*)dest;
    uint8x16_t v = vdupq_n_u8(value);

    /* Process 64 bytes at a time (unrolled) */
    while (n >= 64) {
        vst1q_u8(d, v);
        vst1q_u8(d + 16, v);
        vst1q_u8(d + 32, v);
        vst1q_u8(d + 48, v);
        d += 64;
        n -= 64;
    }

    while (n >= 16) {
        vst1q_u8(d, v);
        d += 16;
        n -= 16;
    }

    if (n >= 8) {
        vst1_u8(d, vget_low_u8(v));
        d += 8;
        n -= 8;
    }

    while (n > 0) {
        *d++ = value;
        n--;
    }
}

/**
 * Fast memcpy using NEON - optimized for various sizes.
 */
void carquet_neon_memcpy(void* dest, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dest;
    const uint8_t* s = (const uint8_t*)src;

    /* Process 64 bytes at a time (unrolled) */
    while (n >= 64) {
        uint8x16_t v0 = vld1q_u8(s);
        uint8x16_t v1 = vld1q_u8(s + 16);
        uint8x16_t v2 = vld1q_u8(s + 32);
        uint8x16_t v3 = vld1q_u8(s + 48);
        vst1q_u8(d, v0);
        vst1q_u8(d + 16, v1);
        vst1q_u8(d + 32, v2);
        vst1q_u8(d + 48, v3);
        d += 64;
        s += 64;
        n -= 64;
    }

    while (n >= 16) {
        vst1q_u8(d, vld1q_u8(s));
        d += 16;
        s += 16;
        n -= 16;
    }

    if (n >= 8) {
        vst1_u8(d, vld1_u8(s));
        d += 8;
        s += 8;
        n -= 8;
    }

    while (n > 0) {
        *d++ = *s++;
        n--;
    }
}

/* ============================================================================
 * Match Copy for Compression - NEON Optimized
 * ============================================================================
 */

/**
 * Fast match copy for LZ4/Snappy decompression.
 * Handles overlapping copies correctly.
 */
void carquet_neon_match_copy(uint8_t* dst, const uint8_t* src, size_t len, size_t offset) {
    if (offset >= 16) {
        /* Non-overlapping: use full NEON copies */
        while (len >= 16) {
            vst1q_u8(dst, vld1q_u8(src));
            dst += 16;
            src += 16;
            len -= 16;
        }

        if (len >= 8) {
            vst1_u8(dst, vld1_u8(src));
            dst += 8;
            src += 8;
            len -= 8;
        }

        while (len > 0) {
            *dst++ = *src++;
            len--;
        }
    } else if (offset == 1) {
        /* Common pattern: fill with single byte */
        uint8_t val = *src;
        uint8x16_t v = vdupq_n_u8(val);

        while (len >= 16) {
            vst1q_u8(dst, v);
            dst += 16;
            len -= 16;
        }

        while (len > 0) {
            *dst++ = val;
            len--;
        }
    } else if (offset == 2) {
        /* Fill with 2-byte pattern */
        uint16_t pattern16;
        memcpy(&pattern16, src, sizeof(pattern16));
        uint16x8_t v = vdupq_n_u16(pattern16);

        while (len >= 16) {
            vst1q_u16((uint16_t*)dst, v);
            dst += 16;
            len -= 16;
        }

        while (len >= 2) {
            memcpy(dst, &pattern16, sizeof(pattern16));
            dst += 2;
            len -= 2;
        }
        if (len) {
            *dst = *(const uint8_t*)&pattern16;
        }
    } else if (offset == 4) {
        /* Fill with 4-byte pattern */
        uint32_t pattern;
        memcpy(&pattern, src, 4);
        uint32x4_t v = vdupq_n_u32(pattern);

        while (len >= 16) {
            vst1q_u32((uint32_t*)dst, v);
            dst += 16;
            len -= 16;
        }

        while (len >= 4) {
            memcpy(dst, &pattern, 4);
            dst += 4;
            len -= 4;
        }

        for (size_t i = 0; i < len; i++) {
            dst[i] = src[i];
        }
    } else if (offset >= 8) {
        /* Offset 8-15: copy 8 bytes at a time; each chunk is safe to materialize first. */
        while (len >= 8) {
            uint64_t v;
            memcpy(&v, src, sizeof(v));
            memcpy(dst, &v, sizeof(v));
            dst += 8;
            src += 8;
            len -= 8;
        }

        while (len > 0) {
            *dst++ = *src++;
            len--;
        }
    } else {
        /* Offset 3, 5, 6, 7: the period does not divide 16, so a tiled
         * 16-byte vector restarts the pattern at the wrong phase on every
         * store after the first. Copy byte by byte (src trails dst by
         * `offset`, so the overlap reproduces the pattern exactly). */
        while (len > 0) {
            *dst++ = *src++;
            len--;
        }
    }
}

/**
 * Count matching bytes between two buffers using NEON.
 * Returns the number of matching bytes from the start.
 */
size_t carquet_neon_match_length(const uint8_t* p, const uint8_t* match, const uint8_t* limit) {
    const uint8_t* start = p;

    /* Compare 16 bytes at a time */
    while (p + 16 <= limit) {
        uint8x16_t a = vld1q_u8(p);
        uint8x16_t b = vld1q_u8(match);
        uint8x16_t cmp = vceqq_u8(a, b);

        /* Check if all bytes match (all 0xFF) using horizontal min */
        if (vminvq_u8(cmp) != 0xFF) {
            /* Find first mismatch */
            for (size_t i = 0; i < 16 && p + i < limit; i++) {
                if (p[i] != match[i]) {
                    return (size_t)(p - start) + i;
                }
            }
        }

        p += 16;
        match += 16;
    }

    /* Compare remaining bytes */
    while (p < limit && *p == *match) {
        p++;
        match++;
    }

    return (size_t)(p - start);
}

/* ============================================================================
 * Definition Level Processing - NEON Optimized
 * ============================================================================
 */

/**
 * Count non-null values using NEON.
 * Counts how many def_levels[i] == max_def_level.
 */
int64_t carquet_neon_count_non_nulls(const int16_t* def_levels, int64_t count, int16_t max_def_level) {
    int64_t non_null_count = 0;
    int64_t i = 0;

    int16x8_t max_vec = vdupq_n_s16(max_def_level);

    /* Accumulate matches into four uint16x8_t vectors (vceqq_s16 yields 0xFFFF
     * = -1 mod 65536 on match, so vsubq_u16 adds +1 per matching lane). Flush
     * every <= 32768 iterations (1M elements) so 16-bit lanes never overflow. */
    while (i + 32 <= count) {
        int64_t chunk_end = count - ((count - i) & 31);
        if (chunk_end - i > (int64_t)32768 * 32) {
            chunk_end = i + (int64_t)32768 * 32;
        }
        uint16x8_t acc0 = vdupq_n_u16(0);
        uint16x8_t acc1 = vdupq_n_u16(0);
        uint16x8_t acc2 = vdupq_n_u16(0);
        uint16x8_t acc3 = vdupq_n_u16(0);

        for (; i < chunk_end; i += 32) {
            uint16x8_t c0 = vceqq_s16(vld1q_s16(def_levels + i), max_vec);
            uint16x8_t c1 = vceqq_s16(vld1q_s16(def_levels + i + 8), max_vec);
            uint16x8_t c2 = vceqq_s16(vld1q_s16(def_levels + i + 16), max_vec);
            uint16x8_t c3 = vceqq_s16(vld1q_s16(def_levels + i + 24), max_vec);
            acc0 = vsubq_u16(acc0, c0);
            acc1 = vsubq_u16(acc1, c1);
            acc2 = vsubq_u16(acc2, c2);
            acc3 = vsubq_u16(acc3, c3);
        }

        uint32x4_t sum32 = vaddq_u32(
            vaddq_u32(vpaddlq_u16(acc0), vpaddlq_u16(acc1)),
            vaddq_u32(vpaddlq_u16(acc2), vpaddlq_u16(acc3)));
#if defined(__aarch64__)
        non_null_count += (int64_t)vaddvq_u32(sum32);
#else
        uint64x2_t sum64 = vpaddlq_u32(sum32);
        non_null_count += (int64_t)(vgetq_lane_u64(sum64, 0) + vgetq_lane_u64(sum64, 1));
#endif
    }

    if (i + 8 <= count) {
        uint16x8_t acc = vdupq_n_u16(0);
        for (; i + 8 <= count; i += 8) {
            acc = vsubq_u16(acc, vceqq_s16(vld1q_s16(def_levels + i), max_vec));
        }
#if defined(__aarch64__)
        non_null_count += (int64_t)vaddvq_u16(acc);
#else
        uint64x2_t sum64 = vpaddlq_u32(vpaddlq_u16(acc));
        non_null_count += (int64_t)(vgetq_lane_u64(sum64, 0) + vgetq_lane_u64(sum64, 1));
#endif
    }

    for (; i < count; i++) {
        if (def_levels[i] == max_def_level) {
            non_null_count++;
        }
    }

    return non_null_count;
}

/**
 * Build null bitmap from definition levels using NEON.
 * Sets bit to 1 if def_levels[i] == max_def_level (present).
 */
void carquet_neon_build_null_bitmap(const int16_t* def_levels, int64_t count,
                                     int16_t max_def_level, uint8_t* null_bitmap) {
    int64_t full_bytes = count / 8;
    int64_t b = 0;

    int16x8_t max_vec = vdupq_n_s16(max_def_level);

#if defined(__aarch64__)
    static const uint8_t bit_weights16[16] = {
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128
    };
    const uint8x16_t weights16 = vld1q_u8(bit_weights16);

    /* Process 64 int16_t values -> 8 bitmap bytes per iteration via vpaddq_u8. */
    for (; b + 8 <= full_bytes; b += 8) {
        const int16_t* p = def_levels + b * 8;
        uint16x8_t c0 = vceqq_s16(vld1q_s16(p), max_vec);
        uint16x8_t c1 = vceqq_s16(vld1q_s16(p + 8), max_vec);
        uint16x8_t c2 = vceqq_s16(vld1q_s16(p + 16), max_vec);
        uint16x8_t c3 = vceqq_s16(vld1q_s16(p + 24), max_vec);
        uint16x8_t c4 = vceqq_s16(vld1q_s16(p + 32), max_vec);
        uint16x8_t c5 = vceqq_s16(vld1q_s16(p + 40), max_vec);
        uint16x8_t c6 = vceqq_s16(vld1q_s16(p + 48), max_vec);
        uint16x8_t c7 = vceqq_s16(vld1q_s16(p + 56), max_vec);

        uint8x16_t w0 = vandq_u8(vmovn_high_u16(vmovn_u16(c0), c1), weights16);
        uint8x16_t w1 = vandq_u8(vmovn_high_u16(vmovn_u16(c2), c3), weights16);
        uint8x16_t w2 = vandq_u8(vmovn_high_u16(vmovn_u16(c4), c5), weights16);
        uint8x16_t w3 = vandq_u8(vmovn_high_u16(vmovn_u16(c6), c7), weights16);

        uint8x16_t s = vpaddq_u8(vpaddq_u8(w0, w1), vpaddq_u8(w2, w3));
        s = vpaddq_u8(s, s);
        vst1_u8(null_bitmap + b, vget_low_u8(s));
    }
#endif

    static const uint8_t bit_weights[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x8_t weights = vld1_u8(bit_weights);

    for (; b < full_bytes; b++) {
        uint16x8_t cmp = vceqq_s16(vld1q_s16(def_levels + b * 8), max_vec);
        uint8x8_t weighted = vand_u8(vmovn_u16(cmp), weights);
        uint16x4_t sum16 = vpaddl_u8(weighted);
        uint32x2_t sum32 = vpaddl_u16(sum16);
        uint64x1_t sum64 = vpaddl_u32(sum32);
        null_bitmap[b] = (uint8_t)vget_lane_u64(sum64, 0);
    }

    int64_t i = full_bytes * 8;
    if (i < count) {
        uint8_t present_bits = 0;
        for (int64_t j = 0; i + j < count && j < 8; j++) {
            if (def_levels[i + j] == max_def_level) {
                present_bits |= (uint8_t)(1u << j);
            }
        }
        null_bitmap[full_bytes] = present_bits;
    }
}

/* ============================================================================
 * Nullable Bitmap Expand & Gather - AArch64 NEON Optimized
 * ============================================================================
 */

static inline unsigned neon_bitmap_byte(const uint8_t* bm, int64_t pos) {
    const uint8_t* p = bm + (pos >> 3);
    unsigned sh = (unsigned)(pos & 7);
    return sh ? (((unsigned)p[0] | ((unsigned)p[1] << 8)) >> sh) & 0xFFu : p[0];
}

static const uint8_t NEON_POPCNT4[16] = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
};

#if defined(__aarch64__)
/* 16-entry TBL shuffle table for expanding 4 x 32-bit lanes by a 4-bit mask.
 * Out-of-range byte index 0xFF outputs zero in AArch64 TBL. */
#define N32_Z 0xFF, 0xFF, 0xFF, 0xFF
#define N32_L(k) (uint8_t)((k)*4+0), (uint8_t)((k)*4+1), (uint8_t)((k)*4+2), (uint8_t)((k)*4+3)
static const uint8_t NEON_EXPAND32_TBL[16][16] = {
    { N32_Z,    N32_Z,    N32_Z,    N32_Z    }, /* 0000 */
    { N32_L(0), N32_Z,    N32_Z,    N32_Z    }, /* 0001 */
    { N32_Z,    N32_L(0), N32_Z,    N32_Z    }, /* 0010 */
    { N32_L(0), N32_L(1), N32_Z,    N32_Z    }, /* 0011 */
    { N32_Z,    N32_Z,    N32_L(0), N32_Z    }, /* 0100 */
    { N32_L(0), N32_Z,    N32_L(1), N32_Z    }, /* 0101 */
    { N32_Z,    N32_L(0), N32_L(1), N32_Z    }, /* 0110 */
    { N32_L(0), N32_L(1), N32_L(2), N32_Z    }, /* 0111 */
    { N32_Z,    N32_Z,    N32_Z,    N32_L(0) }, /* 1000 */
    { N32_L(0), N32_Z,    N32_Z,    N32_L(1) }, /* 1001 */
    { N32_Z,    N32_L(0), N32_Z,    N32_L(1) }, /* 1010 */
    { N32_L(0), N32_L(1), N32_Z,    N32_L(2) }, /* 1011 */
    { N32_Z,    N32_Z,    N32_L(0), N32_L(1) }, /* 1100 */
    { N32_L(0), N32_Z,    N32_L(1), N32_L(2) }, /* 1101 */
    { N32_Z,    N32_L(0), N32_L(1), N32_L(2) }, /* 1110 */
    { N32_L(0), N32_L(1), N32_L(2), N32_L(3) }, /* 1111 */
};
#undef N32_L
#undef N32_Z

#define N64_Z 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF
#define N64_L(k) (uint8_t)((k)*8+0), (uint8_t)((k)*8+1), (uint8_t)((k)*8+2), (uint8_t)((k)*8+3), \
                 (uint8_t)((k)*8+4), (uint8_t)((k)*8+5), (uint8_t)((k)*8+6), (uint8_t)((k)*8+7)
static const uint8_t NEON_EXPAND64_LO[4][16] = {
    { N64_Z,    N64_Z    }, /* 00 */
    { N64_L(0), N64_Z    }, /* 01 */
    { N64_Z,    N64_L(0) }, /* 10 */
    { N64_L(0), N64_L(1) }, /* 11 */
};
static const uint8_t NEON_EXPAND64_HI[16][16] = {
    { N64_Z,    N64_Z    }, /* 0000 */
    { N64_Z,    N64_Z    }, /* 0001 */
    { N64_Z,    N64_Z    }, /* 0010 */
    { N64_Z,    N64_Z    }, /* 0011 */
    { N64_L(0), N64_Z    }, /* 0100 */
    { N64_L(1), N64_Z    }, /* 0101 */
    { N64_L(1), N64_Z    }, /* 0110 */
    { N64_L(2), N64_Z    }, /* 0111 */
    { N64_Z,    N64_L(0) }, /* 1000 */
    { N64_Z,    N64_L(1) }, /* 1001 */
    { N64_Z,    N64_L(1) }, /* 1010 */
    { N64_Z,    N64_L(2) }, /* 1011 */
    { N64_L(0), N64_L(1) }, /* 1100 */
    { N64_L(1), N64_L(2) }, /* 1101 */
    { N64_L(1), N64_L(2) }, /* 1110 */
    { N64_L(2), N64_L(3) }, /* 1111 */
};
#undef N64_L
#undef N64_Z
#endif

int64_t carquet_neon_expand_bits_32(uint32_t* dst, const uint8_t* src, int64_t ndense,
                                    const uint8_t* bm, int64_t at, int64_t n,
                                    int64_t* consumed) {
#if defined(__aarch64__)
    int64_t i = 0, k = 0;
    for (; i + 8 <= n && k + 8 <= ndense; i += 8) {
        unsigned bb = neon_bitmap_byte(bm, at + i);
        unsigned lo = bb & 15u, hi = bb >> 4;
        uint8x16_t s0 = vld1q_u8(src + (size_t)k * 4);
        uint8x16_t o0 = vqtbl1q_u8(s0, vld1q_u8(NEON_EXPAND32_TBL[lo]));
        k += NEON_POPCNT4[lo];
        uint8x16_t s1 = vld1q_u8(src + (size_t)k * 4);
        uint8x16_t o1 = vqtbl1q_u8(s1, vld1q_u8(NEON_EXPAND32_TBL[hi]));
        k += NEON_POPCNT4[hi];
        vst1q_u8((uint8_t*)(dst + i), o0);
        vst1q_u8((uint8_t*)(dst + i + 4), o1);
    }
    *consumed = k;
    return i;
#else
    (void)dst; (void)src; (void)ndense; (void)bm; (void)at; (void)n;
    *consumed = 0;
    return 0;
#endif
}

int64_t carquet_neon_expand_bits_64(uint64_t* dst, const uint8_t* src, int64_t ndense,
                                    const uint8_t* bm, int64_t at, int64_t n,
                                    int64_t* consumed) {
#if defined(__aarch64__)
    int64_t i = 0, k = 0;
    for (; i + 8 <= n && k + 8 <= ndense; i += 8) {
        unsigned bb = neon_bitmap_byte(bm, at + i);
        unsigned lo = bb & 15u, hi = bb >> 4;

        uint8x16x2_t s0;
        s0.val[0] = vld1q_u8(src + (size_t)k * 8);
        s0.val[1] = vld1q_u8(src + (size_t)k * 8 + 16);
        uint8x16_t o0 = vqtbl1q_u8(s0.val[0], vld1q_u8(NEON_EXPAND64_LO[lo & 3u]));
        uint8x16_t o1 = vqtbl2q_u8(s0, vld1q_u8(NEON_EXPAND64_HI[lo]));
        k += NEON_POPCNT4[lo];

        uint8x16x2_t s1;
        s1.val[0] = vld1q_u8(src + (size_t)k * 8);
        s1.val[1] = vld1q_u8(src + (size_t)k * 8 + 16);
        uint8x16_t o2 = vqtbl1q_u8(s1.val[0], vld1q_u8(NEON_EXPAND64_LO[hi & 3u]));
        uint8x16_t o3 = vqtbl2q_u8(s1, vld1q_u8(NEON_EXPAND64_HI[hi]));
        k += NEON_POPCNT4[hi];

        vst1q_u8((uint8_t*)(dst + i), o0);
        vst1q_u8((uint8_t*)(dst + i + 2), o1);
        vst1q_u8((uint8_t*)(dst + i + 4), o2);
        vst1q_u8((uint8_t*)(dst + i + 6), o3);
    }
    *consumed = k;
    return i;
#else
    (void)dst; (void)src; (void)ndense; (void)bm; (void)at; (void)n;
    *consumed = 0;
    return 0;
#endif
}

/* Prefix-rank offsets for a 4-bit mask: lane j gets popcount of lower bits. */
static const uint8_t NEON_RANK4[16][4] = {
    {0, 0, 0, 0}, {0, 1, 1, 1}, {0, 0, 1, 1}, {0, 1, 2, 2},
    {0, 0, 0, 1}, {0, 1, 1, 2}, {0, 0, 1, 2}, {0, 1, 2, 3},
    {0, 0, 0, 0}, {0, 1, 1, 1}, {0, 0, 1, 1}, {0, 1, 2, 2},
    {0, 0, 0, 1}, {0, 1, 1, 2}, {0, 0, 1, 2}, {0, 1, 2, 3},
};

int64_t carquet_neon_gather_bits_32(uint32_t* dst, const void* dict,
                                    const uint32_t* idx, int64_t nidx,
                                    const uint8_t* bm, int64_t at, int64_t n,
                                    int64_t* consumed) {
    const uint8_t* dv = (const uint8_t*)dict;
    int64_t i = 0, k = 0;
    for (; i + 8 <= n && k + 8 <= nidx; i += 8) {
        unsigned bb = neon_bitmap_byte(bm, at + i);
        unsigned lo = bb & 15u, hi = bb >> 4;
        const uint8_t* r0 = NEON_RANK4[lo];
        const uint8_t* r1 = NEON_RANK4[hi];
        int64_t k1 = k + NEON_POPCNT4[lo];

        uint32_t idx0 = idx[k + r0[0]], idx1 = idx[k + r0[1]];
        uint32_t idx2 = idx[k + r0[2]], idx3 = idx[k + r0[3]];
        uint32_t idx4 = idx[k1 + r1[0]], idx5 = idx[k1 + r1[1]];
        uint32_t idx6 = idx[k1 + r1[2]], idx7 = idx[k1 + r1[3]];

        uint32_t v0, v1, v2, v3, v4, v5, v6, v7;
        memcpy(&v0, dv + (size_t)idx0 * 4, 4);
        memcpy(&v1, dv + (size_t)idx1 * 4, 4);
        memcpy(&v2, dv + (size_t)idx2 * 4, 4);
        memcpy(&v3, dv + (size_t)idx3 * 4, 4);
        memcpy(&v4, dv + (size_t)idx4 * 4, 4);
        memcpy(&v5, dv + (size_t)idx5 * 4, 4);
        memcpy(&v6, dv + (size_t)idx6 * 4, 4);
        memcpy(&v7, dv + (size_t)idx7 * 4, 4);

        dst[i + 0] = (bb & 0x01u) ? v0 : 0u;
        dst[i + 1] = (bb & 0x02u) ? v1 : 0u;
        dst[i + 2] = (bb & 0x04u) ? v2 : 0u;
        dst[i + 3] = (bb & 0x08u) ? v3 : 0u;
        dst[i + 4] = (bb & 0x10u) ? v4 : 0u;
        dst[i + 5] = (bb & 0x20u) ? v5 : 0u;
        dst[i + 6] = (bb & 0x40u) ? v6 : 0u;
        dst[i + 7] = (bb & 0x80u) ? v7 : 0u;
        k = k1 + NEON_POPCNT4[hi];
    }
    *consumed = k;
    return i;
}

int64_t carquet_neon_gather_bits_64(uint64_t* dst, const void* dict,
                                    const uint32_t* idx, int64_t nidx,
                                    const uint8_t* bm, int64_t at, int64_t n,
                                    int64_t* consumed) {
    const uint8_t* dv = (const uint8_t*)dict;
    int64_t i = 0, k = 0;
    for (; i + 8 <= n && k + 8 <= nidx; i += 8) {
        unsigned bb = neon_bitmap_byte(bm, at + i);
        unsigned lo = bb & 15u, hi = bb >> 4;
        const uint8_t* r0 = NEON_RANK4[lo];
        const uint8_t* r1 = NEON_RANK4[hi];
        int64_t k1 = k + NEON_POPCNT4[lo];

        uint32_t idx0 = idx[k + r0[0]], idx1 = idx[k + r0[1]];
        uint32_t idx2 = idx[k + r0[2]], idx3 = idx[k + r0[3]];
        uint32_t idx4 = idx[k1 + r1[0]], idx5 = idx[k1 + r1[1]];
        uint32_t idx6 = idx[k1 + r1[2]], idx7 = idx[k1 + r1[3]];

        uint64_t v0, v1, v2, v3, v4, v5, v6, v7;
        memcpy(&v0, dv + (size_t)idx0 * 8, 8);
        memcpy(&v1, dv + (size_t)idx1 * 8, 8);
        memcpy(&v2, dv + (size_t)idx2 * 8, 8);
        memcpy(&v3, dv + (size_t)idx3 * 8, 8);
        memcpy(&v4, dv + (size_t)idx4 * 8, 8);
        memcpy(&v5, dv + (size_t)idx5 * 8, 8);
        memcpy(&v6, dv + (size_t)idx6 * 8, 8);
        memcpy(&v7, dv + (size_t)idx7 * 8, 8);

        dst[i + 0] = (bb & 0x01u) ? v0 : 0ULL;
        dst[i + 1] = (bb & 0x02u) ? v1 : 0ULL;
        dst[i + 2] = (bb & 0x04u) ? v2 : 0ULL;
        dst[i + 3] = (bb & 0x08u) ? v3 : 0ULL;
        dst[i + 4] = (bb & 0x10u) ? v4 : 0ULL;
        dst[i + 5] = (bb & 0x20u) ? v5 : 0ULL;
        dst[i + 6] = (bb & 0x40u) ? v6 : 0ULL;
        dst[i + 7] = (bb & 0x80u) ? v7 : 0ULL;
        k = k1 + NEON_POPCNT4[hi];
    }
    *consumed = k;
    return i;
}

/**
 * Pack 0/1 levels into a bit array (level i at bit i % 64 of word i / 64),
 * 64 levels per step: the levels are narrowed to bytes, each byte is shifted
 * to its bit position within its group of 8 and three pairwise adds sum each
 * group of 8 into one byte. Returns false when a level is not 0 or 1 (the
 * OR of every lane then exceeds 1); the words are then unspecified.
 */
bool carquet_neon_levels_to_bits(const int16_t* levels, int64_t count, uint64_t* bits) {
#if defined(__aarch64__)
    static const int8_t shift_tbl[16] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    const int8x16_t shift = vld1q_s8(shift_tbl);
    const uint16_t* p = (const uint16_t*)levels;
    uint16x8_t bad = vdupq_n_u16(0);
    int64_t i = 0;
    int64_t w = 0;
    for (; i + 64 <= count; i += 64, w++) {
        uint16x8_t v0 = vld1q_u16(p + i);
        uint16x8_t v1 = vld1q_u16(p + i + 8);
        uint16x8_t v2 = vld1q_u16(p + i + 16);
        uint16x8_t v3 = vld1q_u16(p + i + 24);
        uint16x8_t v4 = vld1q_u16(p + i + 32);
        uint16x8_t v5 = vld1q_u16(p + i + 40);
        uint16x8_t v6 = vld1q_u16(p + i + 48);
        uint16x8_t v7 = vld1q_u16(p + i + 56);
        bad = vorrq_u16(bad, vorrq_u16(vorrq_u16(vorrq_u16(v0, v1), vorrq_u16(v2, v3)),
                                       vorrq_u16(vorrq_u16(v4, v5), vorrq_u16(v6, v7))));
        uint8x16_t b0 = vshlq_u8(vmovn_high_u16(vmovn_u16(v0), v1), shift);
        uint8x16_t b1 = vshlq_u8(vmovn_high_u16(vmovn_u16(v2), v3), shift);
        uint8x16_t b2 = vshlq_u8(vmovn_high_u16(vmovn_u16(v4), v5), shift);
        uint8x16_t b3 = vshlq_u8(vmovn_high_u16(vmovn_u16(v6), v7), shift);
        uint8x16_t s = vpaddq_u8(vpaddq_u8(b0, b1), vpaddq_u8(b2, b3));
        s = vpaddq_u8(s, s);
        bits[w] = vgetq_lane_u64(vreinterpretq_u64_u8(s), 0);
    }
    uint64_t bad_tail = 0;
    if (i < count) {
        uint64_t word = 0;
        for (int64_t j = 0; i + j < count; j++) {
            uint16_t v = p[i + j];
            bad_tail |= v & ~1u;
            word |= (uint64_t)(v & 1u) << j;
        }
        bits[w] = word;
    }
    return vmaxvq_u16(bad) <= 1 && bad_tail == 0;
#else
    uint64_t bad = 0;
    for (int64_t i = 0; i < count; i += 64) {
        uint64_t word = 0;
        for (int64_t j = 0; j < 64 && i + j < count; j++) {
            uint16_t v = (uint16_t)levels[i + j];
            bad |= v & ~1u;
            word |= (uint64_t)(v & 1u) << j;
        }
        bits[i / 64] = word;
    }
    return bad == 0;
#endif
}

/**
 * Fill definition levels with a constant value using NEON.
 */
void carquet_neon_fill_def_levels(int16_t* def_levels, int64_t count, int16_t value) {
    int64_t i = 0;
    int16x8_t val_vec = vdupq_n_s16(value);

    /* Process 32 int16_t values at a time (unrolled) */
    for (; i + 32 <= count; i += 32) {
        vst1q_s16(def_levels + i, val_vec);
        vst1q_s16(def_levels + i + 8, val_vec);
        vst1q_s16(def_levels + i + 16, val_vec);
        vst1q_s16(def_levels + i + 24, val_vec);
    }

    /* Process 8 int16_t values at a time */
    for (; i + 8 <= count; i += 8) {
        vst1q_s16(def_levels + i, val_vec);
    }

    /* Handle remaining */
    for (; i < count; i++) {
        def_levels[i] = value;
    }
}

void carquet_neon_minmax_i32(const int32_t* values, int64_t count,
                              int32_t* min_value, int32_t* max_value) {
    int32_t min_v = values[0];
    int32_t max_v = values[0];
    int32x4_t mn0 = vdupq_n_s32(min_v), mn1 = mn0, mn2 = mn0, mn3 = mn0;
    int32x4_t mx0 = vdupq_n_s32(max_v), mx1 = mx0, mx2 = mx0, mx3 = mx0;
    int64_t i = 1;

    for (; i + 16 <= count; i += 16) {
        int32x4_t v0 = vld1q_s32(values + i);
        int32x4_t v1 = vld1q_s32(values + i + 4);
        int32x4_t v2 = vld1q_s32(values + i + 8);
        int32x4_t v3 = vld1q_s32(values + i + 12);
        mn0 = vminq_s32(mn0, v0); mx0 = vmaxq_s32(mx0, v0);
        mn1 = vminq_s32(mn1, v1); mx1 = vmaxq_s32(mx1, v1);
        mn2 = vminq_s32(mn2, v2); mx2 = vmaxq_s32(mx2, v2);
        mn3 = vminq_s32(mn3, v3); mx3 = vmaxq_s32(mx3, v3);
    }

    int32x4_t min_vec = vminq_s32(vminq_s32(mn0, mn1), vminq_s32(mn2, mn3));
    int32x4_t max_vec = vmaxq_s32(vmaxq_s32(mx0, mx1), vmaxq_s32(mx2, mx3));

    for (; i + 4 <= count; i += 4) {
        int32x4_t v = vld1q_s32(values + i);
        min_vec = vminq_s32(min_vec, v);
        max_vec = vmaxq_s32(max_vec, v);
    }

    /* Horizontal reduction using pairwise operations (no memory round-trip) */
    min_v = vminvq_s32(min_vec);
    max_v = vmaxvq_s32(max_vec);

    for (; i < count; i++) {
        if (values[i] < min_v) min_v = values[i];
        if (values[i] > max_v) max_v = values[i];
    }

    *min_value = min_v;
    *max_value = max_v;
}

void carquet_neon_minmax_i64(const int64_t* values, int64_t count,
                              int64_t* min_value, int64_t* max_value) {
    int64_t min_v = values[0];
    int64_t max_v = values[0];
    int64x2_t mn0 = vdupq_n_s64(min_v), mn1 = mn0, mn2 = mn0, mn3 = mn0;
    int64x2_t mx0 = vdupq_n_s64(max_v), mx1 = mx0, mx2 = mx0, mx3 = mx0;
    int64_t i = 1;

    for (; i + 8 <= count; i += 8) {
        int64x2_t v0 = vld1q_s64(values + i);
        int64x2_t v1 = vld1q_s64(values + i + 2);
        int64x2_t v2 = vld1q_s64(values + i + 4);
        int64x2_t v3 = vld1q_s64(values + i + 6);
        mn0 = carquet_neon_min_s64(mn0, v0); mx0 = carquet_neon_max_s64(mx0, v0);
        mn1 = carquet_neon_min_s64(mn1, v1); mx1 = carquet_neon_max_s64(mx1, v1);
        mn2 = carquet_neon_min_s64(mn2, v2); mx2 = carquet_neon_max_s64(mx2, v2);
        mn3 = carquet_neon_min_s64(mn3, v3); mx3 = carquet_neon_max_s64(mx3, v3);
    }

    int64x2_t min_vec = carquet_neon_min_s64(carquet_neon_min_s64(mn0, mn1),
                                             carquet_neon_min_s64(mn2, mn3));
    int64x2_t max_vec = carquet_neon_max_s64(carquet_neon_max_s64(mx0, mx1),
                                             carquet_neon_max_s64(mx2, mx3));

    for (; i + 2 <= count; i += 2) {
        int64x2_t v = vld1q_s64(values + i);
        min_vec = carquet_neon_min_s64(min_vec, v);
        max_vec = carquet_neon_max_s64(max_vec, v);
    }

    /* Horizontal reduction via lane extract (no memory round-trip) */
    int64_t mn_a = vgetq_lane_s64(min_vec, 0);
    int64_t mn_b = vgetq_lane_s64(min_vec, 1);
    int64_t mx_a = vgetq_lane_s64(max_vec, 0);
    int64_t mx_b = vgetq_lane_s64(max_vec, 1);
    min_v = mn_a < mn_b ? mn_a : mn_b;
    max_v = mx_a > mx_b ? mx_a : mx_b;

    for (; i < count; i++) {
        if (values[i] < min_v) min_v = values[i];
        if (values[i] > max_v) max_v = values[i];
    }

    *min_value = min_v;
    *max_value = max_v;
}

void carquet_neon_minmax_float(const float* values, int64_t count,
                                float* min_value, float* max_value) {
    float min_v = values[0];
    float max_v = values[0];
    float32x4_t mn0 = vdupq_n_f32(min_v), mn1 = mn0, mn2 = mn0, mn3 = mn0;
    float32x4_t mx0 = vdupq_n_f32(max_v), mx1 = mx0, mx2 = mx0, mx3 = mx0;
    int64_t i = 1;

    for (; i + 16 <= count; i += 16) {
        float32x4_t v0 = vld1q_f32(values + i);
        float32x4_t v1 = vld1q_f32(values + i + 4);
        float32x4_t v2 = vld1q_f32(values + i + 8);
        float32x4_t v3 = vld1q_f32(values + i + 12);
        mn0 = vminq_f32(mn0, v0); mx0 = vmaxq_f32(mx0, v0);
        mn1 = vminq_f32(mn1, v1); mx1 = vmaxq_f32(mx1, v1);
        mn2 = vminq_f32(mn2, v2); mx2 = vmaxq_f32(mx2, v2);
        mn3 = vminq_f32(mn3, v3); mx3 = vmaxq_f32(mx3, v3);
    }

    float32x4_t min_vec = vminq_f32(vminq_f32(mn0, mn1), vminq_f32(mn2, mn3));
    float32x4_t max_vec = vmaxq_f32(vmaxq_f32(mx0, mx1), vmaxq_f32(mx2, mx3));

    for (; i + 4 <= count; i += 4) {
        float32x4_t v = vld1q_f32(values + i);
        min_vec = vminq_f32(min_vec, v);
        max_vec = vmaxq_f32(max_vec, v);
    }

    /* Horizontal reduction using across-vector operations */
    min_v = vminvq_f32(min_vec);
    max_v = vmaxvq_f32(max_vec);

    for (; i < count; i++) {
        if (values[i] < min_v) min_v = values[i];
        if (values[i] > max_v) max_v = values[i];
    }

    *min_value = min_v;
    *max_value = max_v;
}

void carquet_neon_minmax_double(const double* values, int64_t count,
                                 double* min_value, double* max_value) {
    double min_v = values[0];
    double max_v = values[0];
    float64x2_t mn0 = vdupq_n_f64(min_v), mn1 = mn0, mn2 = mn0, mn3 = mn0;
    float64x2_t mx0 = vdupq_n_f64(max_v), mx1 = mx0, mx2 = mx0, mx3 = mx0;
    int64_t i = 1;

    for (; i + 8 <= count; i += 8) {
        float64x2_t v0 = vld1q_f64(values + i);
        float64x2_t v1 = vld1q_f64(values + i + 2);
        float64x2_t v2 = vld1q_f64(values + i + 4);
        float64x2_t v3 = vld1q_f64(values + i + 6);
        mn0 = vminq_f64(mn0, v0); mx0 = vmaxq_f64(mx0, v0);
        mn1 = vminq_f64(mn1, v1); mx1 = vmaxq_f64(mx1, v1);
        mn2 = vminq_f64(mn2, v2); mx2 = vmaxq_f64(mx2, v2);
        mn3 = vminq_f64(mn3, v3); mx3 = vmaxq_f64(mx3, v3);
    }

    float64x2_t min_vec = vminq_f64(vminq_f64(mn0, mn1), vminq_f64(mn2, mn3));
    float64x2_t max_vec = vmaxq_f64(vmaxq_f64(mx0, mx1), vmaxq_f64(mx2, mx3));

    for (; i + 2 <= count; i += 2) {
        float64x2_t v = vld1q_f64(values + i);
        min_vec = vminq_f64(min_vec, v);
        max_vec = vmaxq_f64(max_vec, v);
    }

    /* Horizontal reduction. FMINP/FMAXP propagate a NaN lane so the caller
     * sees it and rescans NaN-skipping (a ternary would drop it, #35). */
    min_v = vpminqd_f64(min_vec);
    max_v = vpmaxqd_f64(max_vec);

    for (; i < count; i++) {
        if (values[i] < min_v) min_v = values[i];
        if (values[i] > max_v) max_v = values[i];
    }

    *min_value = min_v;
    *max_value = max_v;
}

void carquet_neon_copy_minmax_i32(const int32_t* values, int64_t count, int32_t* output,
                                   int32_t* min_value, int32_t* max_value) {
    int32_t min_v = values[0];
    int32_t max_v = values[0];
    int32x4_t mn0 = vdupq_n_s32(min_v), mn1 = mn0, mn2 = mn0, mn3 = mn0;
    int32x4_t mx0 = vdupq_n_s32(max_v), mx1 = mx0, mx2 = mx0, mx3 = mx0;
    int64_t i = 0;

    for (; i + 16 <= count; i += 16) {
        int32x4_t v0 = vld1q_s32(values + i);
        int32x4_t v1 = vld1q_s32(values + i + 4);
        int32x4_t v2 = vld1q_s32(values + i + 8);
        int32x4_t v3 = vld1q_s32(values + i + 12);
        vst1q_s32(output + i, v0);
        vst1q_s32(output + i + 4, v1);
        vst1q_s32(output + i + 8, v2);
        vst1q_s32(output + i + 12, v3);
        mn0 = vminq_s32(mn0, v0); mx0 = vmaxq_s32(mx0, v0);
        mn1 = vminq_s32(mn1, v1); mx1 = vmaxq_s32(mx1, v1);
        mn2 = vminq_s32(mn2, v2); mx2 = vmaxq_s32(mx2, v2);
        mn3 = vminq_s32(mn3, v3); mx3 = vmaxq_s32(mx3, v3);
    }

    int32x4_t min_vec = vminq_s32(vminq_s32(mn0, mn1), vminq_s32(mn2, mn3));
    int32x4_t max_vec = vmaxq_s32(vmaxq_s32(mx0, mx1), vmaxq_s32(mx2, mx3));

    for (; i + 4 <= count; i += 4) {
        int32x4_t v = vld1q_s32(values + i);
        vst1q_s32(output + i, v);
        min_vec = vminq_s32(min_vec, v);
        max_vec = vmaxq_s32(max_vec, v);
    }

    min_v = vminvq_s32(min_vec);
    max_v = vmaxvq_s32(max_vec);

    for (; i < count; i++) {
        int32_t v = values[i];
        output[i] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    *min_value = min_v;
    *max_value = max_v;
}

void carquet_neon_copy_minmax_i64(const int64_t* values, int64_t count, int64_t* output,
                                   int64_t* min_value, int64_t* max_value) {
    int64_t min_v = values[0];
    int64_t max_v = values[0];
    int64x2_t mn0 = vdupq_n_s64(min_v), mn1 = mn0, mn2 = mn0, mn3 = mn0;
    int64x2_t mx0 = vdupq_n_s64(max_v), mx1 = mx0, mx2 = mx0, mx3 = mx0;
    int64_t i = 0;

    for (; i + 8 <= count; i += 8) {
        int64x2_t v0 = vld1q_s64(values + i);
        int64x2_t v1 = vld1q_s64(values + i + 2);
        int64x2_t v2 = vld1q_s64(values + i + 4);
        int64x2_t v3 = vld1q_s64(values + i + 6);
        vst1q_s64(output + i, v0);
        vst1q_s64(output + i + 2, v1);
        vst1q_s64(output + i + 4, v2);
        vst1q_s64(output + i + 6, v3);
        mn0 = carquet_neon_min_s64(mn0, v0); mx0 = carquet_neon_max_s64(mx0, v0);
        mn1 = carquet_neon_min_s64(mn1, v1); mx1 = carquet_neon_max_s64(mx1, v1);
        mn2 = carquet_neon_min_s64(mn2, v2); mx2 = carquet_neon_max_s64(mx2, v2);
        mn3 = carquet_neon_min_s64(mn3, v3); mx3 = carquet_neon_max_s64(mx3, v3);
    }

    int64x2_t min_vec = carquet_neon_min_s64(carquet_neon_min_s64(mn0, mn1),
                                             carquet_neon_min_s64(mn2, mn3));
    int64x2_t max_vec = carquet_neon_max_s64(carquet_neon_max_s64(mx0, mx1),
                                             carquet_neon_max_s64(mx2, mx3));

    for (; i + 2 <= count; i += 2) {
        int64x2_t v = vld1q_s64(values + i);
        vst1q_s64(output + i, v);
        min_vec = carquet_neon_min_s64(min_vec, v);
        max_vec = carquet_neon_max_s64(max_vec, v);
    }

    {
        int64_t mn_a = vgetq_lane_s64(min_vec, 0);
        int64_t mn_b = vgetq_lane_s64(min_vec, 1);
        int64_t mx_a = vgetq_lane_s64(max_vec, 0);
        int64_t mx_b = vgetq_lane_s64(max_vec, 1);
        min_v = mn_a < mn_b ? mn_a : mn_b;
        max_v = mx_a > mx_b ? mx_a : mx_b;
    }
    for (; i < count; i++) {
        int64_t v = values[i];
        output[i] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    *min_value = min_v;
    *max_value = max_v;
}

void carquet_neon_copy_minmax_float(const float* values, int64_t count, float* output,
                                     float* min_value, float* max_value) {
    float min_v = values[0];
    float max_v = values[0];
    float32x4_t mn0 = vdupq_n_f32(min_v), mn1 = mn0, mn2 = mn0, mn3 = mn0;
    float32x4_t mx0 = vdupq_n_f32(max_v), mx1 = mx0, mx2 = mx0, mx3 = mx0;
    int64_t i = 0;

    for (; i + 16 <= count; i += 16) {
        float32x4_t v0 = vld1q_f32(values + i);
        float32x4_t v1 = vld1q_f32(values + i + 4);
        float32x4_t v2 = vld1q_f32(values + i + 8);
        float32x4_t v3 = vld1q_f32(values + i + 12);
        vst1q_f32(output + i, v0);
        vst1q_f32(output + i + 4, v1);
        vst1q_f32(output + i + 8, v2);
        vst1q_f32(output + i + 12, v3);
        mn0 = vminq_f32(mn0, v0); mx0 = vmaxq_f32(mx0, v0);
        mn1 = vminq_f32(mn1, v1); mx1 = vmaxq_f32(mx1, v1);
        mn2 = vminq_f32(mn2, v2); mx2 = vmaxq_f32(mx2, v2);
        mn3 = vminq_f32(mn3, v3); mx3 = vmaxq_f32(mx3, v3);
    }

    float32x4_t min_vec = vminq_f32(vminq_f32(mn0, mn1), vminq_f32(mn2, mn3));
    float32x4_t max_vec = vmaxq_f32(vmaxq_f32(mx0, mx1), vmaxq_f32(mx2, mx3));

    for (; i + 4 <= count; i += 4) {
        float32x4_t v = vld1q_f32(values + i);
        vst1q_f32(output + i, v);
        min_vec = vminq_f32(min_vec, v);
        max_vec = vmaxq_f32(max_vec, v);
    }

    min_v = vminvq_f32(min_vec);
    max_v = vmaxvq_f32(max_vec);

    for (; i < count; i++) {
        float v = values[i];
        output[i] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    *min_value = min_v;
    *max_value = max_v;
}

void carquet_neon_copy_minmax_double(const double* values, int64_t count, double* output,
                                      double* min_value, double* max_value) {
    double min_v = values[0];
    double max_v = values[0];
    float64x2_t mn0 = vdupq_n_f64(min_v), mn1 = mn0, mn2 = mn0, mn3 = mn0;
    float64x2_t mx0 = vdupq_n_f64(max_v), mx1 = mx0, mx2 = mx0, mx3 = mx0;
    int64_t i = 0;

    for (; i + 8 <= count; i += 8) {
        float64x2_t v0 = vld1q_f64(values + i);
        float64x2_t v1 = vld1q_f64(values + i + 2);
        float64x2_t v2 = vld1q_f64(values + i + 4);
        float64x2_t v3 = vld1q_f64(values + i + 6);
        vst1q_f64(output + i, v0);
        vst1q_f64(output + i + 2, v1);
        vst1q_f64(output + i + 4, v2);
        vst1q_f64(output + i + 6, v3);
        mn0 = vminq_f64(mn0, v0); mx0 = vmaxq_f64(mx0, v0);
        mn1 = vminq_f64(mn1, v1); mx1 = vmaxq_f64(mx1, v1);
        mn2 = vminq_f64(mn2, v2); mx2 = vmaxq_f64(mx2, v2);
        mn3 = vminq_f64(mn3, v3); mx3 = vmaxq_f64(mx3, v3);
    }

    float64x2_t min_vec = vminq_f64(vminq_f64(mn0, mn1), vminq_f64(mn2, mn3));
    float64x2_t max_vec = vmaxq_f64(vmaxq_f64(mx0, mx1), vmaxq_f64(mx2, mx3));

    for (; i + 2 <= count; i += 2) {
        float64x2_t v = vld1q_f64(values + i);
        vst1q_f64(output + i, v);
        min_vec = vminq_f64(min_vec, v);
        max_vec = vmaxq_f64(max_vec, v);
    }

    /* Propagate a NaN lane, as in carquet_neon_minmax_double(). */
    min_v = vpminqd_f64(min_vec);
    max_v = vpmaxqd_f64(max_vec);
    for (; i < count; i++) {
        double v = values[i];
        output[i] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    *min_value = min_v;
    *max_value = max_v;
}

#endif /* __ARM_NEON */
#endif /* ARM */

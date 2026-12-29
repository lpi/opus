/* Copyright (c) 2018 David Rowe
   Copyright (c) 2018-2019 Mozilla
   Copyright (c) 2026 Li Pi */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   - Neither the name of Internet Society, IETF or IETF Trust, nor the
   names of specific contributors, may be used to endorse or promote
   products derived from this software without specific prior written
   permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
   OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/* an int8 layer run on four inputs in one pass over its weights, in plain NEON and on the int8 dot product.
 *
 * out[q*rows + i] = scale[i] * (sum over j of w * x[q]) + bias[i], as compute_linear: the sums are integers, so their order does not
 * matter, and the product is rounded before the bias is added, because the C adds it in a loop of its own. With tanh, that
 * is applied too (tanh4_approx, as compute_activation() on whole vectors), while the next weights arrive from the L2 cache.
 */
#ifndef OSCE_INT8_H
#define OSCE_INT8_H

#include <arm_neon.h>
#include "opus_defines.h"
#include "opus_types.h"
#if defined(OSCE_INT8_DOTPROD) && !defined(OPUS_ARM_DOTPROD_KERNELS)
#error "define OPUS_ARM_DOTPROD_KERNELS first: vec_neon.h chooses its kernels by it"
#endif
#include "vec_neon.h"

/* x: per 4 columns, those 4 of each input. rows is a multiple of 8, cols of 8. */
void opus_osce_int8x4_dotprod(float *out, const opus_int8 *w, const float *scale, const float *bias, int rows, int cols, const opus_int8 *x, int tanh);

static OPUS_INLINE void osce_int8_out(float *out, int32x4_t sum, const float *scale, const float *bias, int tanh)
{
   float32x4_t p = vmulq_f32(vld1q_f32(scale), vcvtq_f32_s32(sum));
   __asm__("" : "+w" (p));
   p = vaddq_f32(p, vld1q_f32(bias));
   vst1q_f32(out, tanh ? tanh4_approx(p) : p);
}

#if defined(OSCE_INT8_DOTPROD)
/* 8*R rows from row i on, whose weights start at w. */
#define INT8X4_ROWS(R) \
   do { \
      int32x4_t s[4][2*(R)]; \
      _Pragma("GCC unroll 4") \
      for (q = 0; q < 4; q++) \
         _Pragma("GCC unroll 6") \
         for (r = 0; r < 2*(R); r++) s[q][r] = vdupq_n_s32(0); \
      for (j = 0; j < cols; j += 4) \
      { \
         const int8x16_t v = vld1q_s8(x + 4*j); \
         _Pragma("GCC unroll 6") \
         for (r = 0; r < 2*(R); r++) \
         { \
            const int8x16_t a = vld1q_s8(w + (r >> 1)*8*cols + 8*j + 16*(r & 1)); \
            s[0][r] = vdotq_laneq_s32(s[0][r], a, v, 0); \
            s[1][r] = vdotq_laneq_s32(s[1][r], a, v, 1); \
            s[2][r] = vdotq_laneq_s32(s[2][r], a, v, 2); \
            s[3][r] = vdotq_laneq_s32(s[3][r], a, v, 3); \
         } \
      } \
      _Pragma("GCC unroll 4") \
      for (q = 0; q < 4; q++) \
         _Pragma("GCC unroll 6") \
         for (r = 0; r < 2*(R); r++) osce_int8_out(out + q*rows + i + 4*r, s[q][r], scale + i + 4*r, bias + i + 4*r, tanh); \
      w += (R)*8*cols; \
   } while (0)

#if defined(__clang__) || __GNUC__ >= 10
#define OSCE_INT8_I8MM
#include "arm/cpu_i8mm.h"
/* 8*R rows from row i on, whose weights start at w. An smmla does the work of two sdot: two rows by two inputs, 8 columns each. The weights lie by
 * 4 columns, so two vectors are interleaved for two such pairs of rows. */
#define MMLAX4_ROWS(R) \
   do { \
      int32x4_t s[2][4*(R)]; \
      _Pragma("GCC unroll 2") \
      for (q = 0; q < 2; q++) \
         _Pragma("GCC unroll 12") \
         for (r = 0; r < 4*(R); r++) s[q][r] = vdupq_n_s32(0); \
      for (j = 0; j < cols; j += 8) \
      { \
         const int8x16_t x0 = vld1q_s8(y + 4*j), x1 = vld1q_s8(y + 4*j + 16); \
         _Pragma("GCC unroll 6") \
         for (r = 0; r < 2*(R); r++) \
         { \
            const opus_int8 *const v = w + (r >> 1)*8*cols + 8*j + 16*(r & 1); \
            const int32x4_t a = vreinterpretq_s32_s8(vld1q_s8(v)), b = vreinterpretq_s32_s8(vld1q_s8(v + 32)); \
            const int8x16_t c = vreinterpretq_s8_s32(vzip1q_s32(a, b)), d = vreinterpretq_s8_s32(vzip2q_s32(a, b)); \
            s[0][2*r] = vmmlaq_s32(s[0][2*r], c, x0); \
            s[1][2*r] = vmmlaq_s32(s[1][2*r], c, x1); \
            s[0][2*r + 1] = vmmlaq_s32(s[0][2*r + 1], d, x0); \
            s[1][2*r + 1] = vmmlaq_s32(s[1][2*r + 1], d, x1); \
         } \
      } \
      _Pragma("GCC unroll 2") \
      for (q = 0; q < 2; q++) \
         _Pragma("GCC unroll 6") \
         for (r = 0; r < 2*(R); r++) \
         { \
            osce_int8_out(out + 2*q*rows + i + 4*r, vuzp1q_s32(s[q][2*r], s[q][2*r + 1]), scale + i + 4*r, bias + i + 4*r, tanh); \
            osce_int8_out(out + (2*q + 1)*rows + i + 4*r, vuzp2q_s32(s[q][2*r], s[q][2*r + 1]), scale + i + 4*r, bias + i + 4*r, tanh); \
         } \
      w += (R)*8*cols; \
   } while (0)

/* The sums of 24 rows: s[2*k + q] for the rows 2k and 2k + 1 and the inputs 2q and 2q + 1. In assembly because gcc leaves some of the 24 on the
 * stack, where each step waits for the store of the one before. */
__attribute__((target(OSCE_I8MM_TARGET)))
static OPUS_INLINE void osce_i8mm_sums24(int32x4_t *s, const opus_int8 *w, const opus_int8 *y, int cols)
{
   const opus_int8 *w1 = w + 8*cols, *w2 = w + 16*cols;
   long left = cols;
#define ZERO(a, b, c, d) "movi v" #a ".4s, #0\n movi v" #b ".4s, #0\n movi v" #c ".4s, #0\n movi v" #d ".4s, #0\n"
#define FOUR(p, q, a, b, c, d) \
   "smmla v" #a ".4s, v" #p ".16b, v0.16b\n smmla v" #b ".4s, v" #p ".16b, v1.16b\n" \
   "smmla v" #c ".4s, v" #q ".16b, v0.16b\n smmla v" #d ".4s, v" #q ".16b, v1.16b\n"
#define ROWS8(p, a, b, c, d, e, f, g, h) \
   "ldp q2, q3, [%[" p "]]\n ldp q4, q5, [%[" p "], #32]\n add %[" p "], %[" p "], #64\n" \
   "zip1 v6.4s, v2.4s, v4.4s\n zip2 v7.4s, v2.4s, v4.4s\n" FOUR(6, 7, a, b, c, d) \
   "zip1 v2.4s, v3.4s, v5.4s\n zip2 v4.4s, v3.4s, v5.4s\n" FOUR(2, 4, e, f, g, h)
#define OUT(o, a, b, c, d) "stp q" #a ", q" #b ", [%[s], #" #o "]\n stp q" #c ", q" #d ", [%[s], #" #o "+32]\n"
   __asm__ volatile(
      ZERO(8, 9, 10, 11) ZERO(12, 13, 14, 15) ZERO(16, 17, 18, 19) ZERO(20, 21, 22, 23) ZERO(24, 25, 26, 27) ZERO(28, 29, 30, 31)
      "1:\n"
      "ldp q0, q1, [%[y]], #32\n"
      "subs %[left], %[left], #8\n"
      ROWS8("w", 8, 9, 10, 11, 12, 13, 14, 15) ROWS8("w1", 16, 17, 18, 19, 20, 21, 22, 23) ROWS8("w2", 24, 25, 26, 27, 28, 29, 30, 31)
      "b.ne 1b\n"
      OUT(0, 8, 9, 10, 11) OUT(64, 12, 13, 14, 15) OUT(128, 16, 17, 18, 19) OUT(192, 20, 21, 22, 23) OUT(256, 24, 25, 26, 27) OUT(320, 28, 29, 30, 31)
      : [w] "+r" (w), [w1] "+r" (w1), [w2] "+r" (w2), [y] "+r" (y), [left] "+r" (left)
      : [s] "r" (s)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
        "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory", "cc");
#undef ZERO
#undef FOUR
#undef ROWS8
#undef OUT
}

__attribute__((target(OSCE_I8MM_TARGET)))
static void osce_int8x4_i8mm(float *out, const opus_int8 *w, const float *scale, const float *bias, int rows, int cols, const opus_int8 *x, int tanh)
{
   opus_int8 y[4*OSCE_I8MM_MAX_COLS];   /* per 8 columns, those 8 of each input */
   int i, j, q, r;
   for (j = 0; j < cols; j += 8)
   {
      const int32x4_t a = vreinterpretq_s32_s8(vld1q_s8(x + 4*j)), b = vreinterpretq_s32_s8(vld1q_s8(x + 4*j + 16));
      vst1q_s8(y + 4*j, vreinterpretq_s8_s32(vzip1q_s32(a, b)));
      vst1q_s8(y + 4*j + 16, vreinterpretq_s8_s32(vzip2q_s32(a, b)));
   }
   for (i = 0; i < rows - 23; i += 24)
   {
      int32x4_t s[24];
      osce_i8mm_sums24(s, w, y, cols);
      _Pragma("GCC unroll 2")
      for (q = 0; q < 2; q++)
         _Pragma("GCC unroll 6")
         for (r = 0; r < 6; r++)
         {
            osce_int8_out(out + 2*q*rows + i + 4*r, vuzp1q_s32(s[4*r + q], s[4*r + 2 + q]), scale + i + 4*r, bias + i + 4*r, tanh);
            osce_int8_out(out + (2*q + 1)*rows + i + 4*r, vuzp2q_s32(s[4*r + q], s[4*r + 2 + q]), scale + i + 4*r, bias + i + 4*r, tanh);
         }
      w += 24*cols;
   }
   for (; i < rows - 15; i += 16) MMLAX4_ROWS(2);
   for (; i < rows; i += 8) MMLAX4_ROWS(1);
}
#undef MMLAX4_ROWS
#endif

void opus_osce_int8x4_dotprod(float *out, const opus_int8 *w, const float *scale, const float *bias, int rows, int cols, const opus_int8 *x, int tanh)
{
   int i, j, q, r;
#if defined(OSCE_INT8_I8MM)
   if (cols <= OSCE_I8MM_MAX_COLS && osce_has_i8mm())
   {
      osce_int8x4_i8mm(out, w, scale, bias, rows, cols, x, tanh);
      return;
   }
#endif
   /* the more rows, the fewer loads of x per product; 24 rows fill the registers */
   for (i = 0; i < rows - 23; i += 24) INT8X4_ROWS(3);
   for (; i < rows - 15; i += 16) INT8X4_ROWS(2);
   for (; i < rows; i += 8) INT8X4_ROWS(1);
}
#undef INT8X4_ROWS
#else
/* Two products fit in 16 bits: 2*127*128, no weight is -128 (see vec_neon_dotprod.c). */
static void osce_int8x4_neon(float *out, const opus_int8 *w, const float *scale, const float *bias, int rows, int cols, const opus_int8 *x, int tanh)
{
   int i, j, q;
   for (i = 0; i < rows; i += 8)
   {
      for (q = 0; q < 4; q += 2)
      {
         const opus_int8 *v = w;
         int32x4_t a0, a1, a2, a3, b0, b1, b2, b3;
         a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = vdupq_n_s32(0);
         for (j = 0; j < cols; j += 8)
         {
            const int8x16_t w0 = vld1q_s8(v), w1 = vld1q_s8(v + 16), w2 = vld1q_s8(v + 32), w3 = vld1q_s8(v + 48);
            const int8x16_t p = vreinterpretq_s8_s32(vld1q_dup_s32((const int32_t *)(const void *)(x + 4*j + 4*q)));
            const int8x16_t r = vreinterpretq_s8_s32(vld1q_dup_s32((const int32_t *)(const void *)(x + 4*j + 16 + 4*q)));
            const int8x16_t s = vreinterpretq_s8_s32(vld1q_dup_s32((const int32_t *)(const void *)(x + 4*j + 4*q + 4)));
            const int8x16_t t = vreinterpretq_s8_s32(vld1q_dup_s32((const int32_t *)(const void *)(x + 4*j + 16 + 4*q + 4)));
#define PAIR(lo, hi, c0, c1, x0, x1) \
            lo = vpadalq_s16(lo, vmlal_s8(vmull_s8(vget_low_s8(c0), vget_low_s8(x0)), vget_low_s8(c1), vget_low_s8(x1))); \
            hi = vpadalq_s16(hi, vmlal_high_s8(vmull_high_s8(c0, x0), c1, x1));
            PAIR(a0, a1, w0, w2, p, r)
            PAIR(a2, a3, w1, w3, p, r)
            PAIR(b0, b1, w0, w2, s, t)
            PAIR(b2, b3, w1, w3, s, t)
#undef PAIR
            v += 64;
         }
         osce_int8_out(out + q*rows + i, vpaddq_s32(a0, a1), scale + i, bias + i, tanh);
         osce_int8_out(out + q*rows + i + 4, vpaddq_s32(a2, a3), scale + i + 4, bias + i + 4, tanh);
         osce_int8_out(out + (q + 1)*rows + i, vpaddq_s32(b0, b1), scale + i, bias + i, tanh);
         osce_int8_out(out + (q + 1)*rows + i + 4, vpaddq_s32(b2, b3), scale + i + 4, bias + i + 4, tanh);
      }
      w += 8*cols;
   }
}
#endif

#endif

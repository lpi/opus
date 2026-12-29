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

/* an int8 layer and what follows it in one pass over the weights.
 *
 * The weights of the larger models stream from the L2 cache, slower than the
 * core can multiply them. compute_linear(), the bias, the diagonal, the
 * activation and the GRU or GLU arithmetic used to be separate passes over the
 * outputs; here each group of 8 outputs is finished while the weights of the
 * next groups arrive.
 *
 * Same bits as those passes: the sums are integers, and every float operation
 * is the one the C (or the old kernel) did, fused where the compiler fused it
 * and not fused where a store used to separate the two halves.
 *
 * A template: nnet_default.c includes it for the plain NEON version,
 * arm/vec_neon_dotprod.c for the one with the int8 dot product. */
#ifndef LINEAR_INT8_H
#define LINEAR_INT8_H

#include <arm_neon.h>
#include "nnet.h"
#include "arch.h"
#include "arm/vec_neon_dotprod.h"

/* one copy of the loops per mode, or the mode is tested for every output */
#if defined(__GNUC__) && defined(__OPTIMIZE__)
#define INT8_INLINE static inline __attribute__((always_inline))
#else
#define INT8_INLINE static inline
#endif

/* what a step of a GRU does with its outputs: z and r, or h and the state */
#define INT8_GRU_ZR 5
#define INT8_GRU_H 6
#define INT8_NOTHING 7

/* four outputs on their way */
typedef struct {
   int32x4_t acc;
   float32x4_t v, q, n, d;
} int8_half;

/* constants of sigmoid4_approx() and tanh4_approx(): N1 N2 D1 D2 N0 D0, the lower limit (sigmoid: the 0.5 it adds), 1 */
static const float int8_const[2][8] = {
   {6.02452230f, 0.00950985f, 103.34200287f, 0.74287558f, 238.13200378f, 952.72399902f, 0.5f, 1.f},
   {96.39235687f, 0.60863042f, 413.36801147f, 11.88600922f, 952.52801514f, 952.72399902f, -1.f, 1.f}
};

/* Stage s of 8 for outputs i to i+3 of the layer. All stages in a row are:
   scale, bias, diagonal, then sigmoid4_approx() or tanh4_approx() and the rest
   of compute_glu() or compute_generic_gru(). pack: the constants are in c[0] and c[1],
   for layers that need the registers; otherwise the compiler keeps one register for each. */
INT8_INLINE void int8_stage(const int s, const int pack, const float32x4_t *c, const int mode, const LinearLayer *l, int i, float *out, float *aux, const float *in, int8_half *h)
{
   const int N = l->nb_inputs;
   const int k = mode == INT8_GRU_H ? i-2*N : i < N ? i : i-N;
   const int tanh = mode == INT8_TANH || mode == INT8_GRU_H;
   const float *const t = int8_const[tanh];
   if (mode == INT8_NOTHING) return;
   if (s == 0) h->v = vcvtq_f32_s32(h->acc);
   if (s == 1) {
      h->v = vmulq_f32(vld1q_f32(&l->scale[i]), h->v);
      /* rounded on its own: without this gcc fuses it into the next addition */
      __asm__("" : "+w" (h->v));
   }
   if (s == 2) {
      if (l->bias != NULL) h->v = vaddq_f32(h->v, vld1q_f32(&l->bias[i]));
      if (mode == INT8_GRU_ZR || mode == INT8_GRU_H) {
         if (l->diag != NULL) h->v = vfmaq_f32(h->v, vld1q_f32(&l->diag[i]), vld1q_f32(&in[k]));
         if (mode == INT8_GRU_ZR) h->v = vaddq_f32(vld1q_f32(&aux[i]), h->v);
         else h->v = vfmaq_f32(vld1q_f32(&aux[i]), h->v, vld1q_f32(&aux[N+k]));
      }
   }
   if (mode == INT8_LINEAR) {
      if (s == 3) vst1q_f32(&out[i], h->v);
      return;
   }
/* a constant and the operation that uses it in one statement, or gcc moves the dup out of the loop */
#define INT8_KOP(r, k, op, ...) __asm__("dup %[o].4s, %[c].s[%[l]]\n\t" op : [o] "=&w" (r) : [c] "w" (c[(k)>>2]), [l] "i" ((k)&3), __VA_ARGS__)
/* r = constant k + x*y */
#define INT8_KFMA(r, k, xx, yy) do { if (pack) INT8_KOP(r, k, "fmla %[o].4s, %[x].4s, %[y].4s", [x] "w" (xx), [y] "w" (yy)); else r = vfmaq_f32(vdupq_n_f32(t[k]), xx, yy); } while (0)
   if (s == 3) {
      h->q = vmulq_f32(h->v, h->v);
      if (pack) {
         INT8_KOP(h->n, 0, "fmla %[o].4s, %[x].4s, %[c].s[1]", [x] "w" (h->q));
         INT8_KOP(h->d, 2, "fmla %[o].4s, %[x].4s, %[c].s[3]", [x] "w" (h->q));
      } else {
         h->n = vfmaq_f32(vdupq_n_f32(t[0]), vdupq_n_f32(t[1]), h->q);
         h->d = vfmaq_f32(vdupq_n_f32(t[2]), vdupq_n_f32(t[3]), h->q);
      }
   }
   if (s == 4) {
      float32x4_t n;
      INT8_KFMA(n, 4, h->q, h->n);
      h->n = n;
      INT8_KFMA(n, 5, h->q, h->d);
      h->d = n;
   }
   if (s == 5) {
      h->n = vmulq_f32(h->n, h->v);
      h->d = vrecpeq_f32(h->d);
   }
   if (s == 6) {
      float32x4_t n;
      if (tanh) n = vmulq_f32(h->n, h->d);
      else INT8_KFMA(n, 6, h->n, h->d);
      if (pack) {
         INT8_KOP(h->n, 7, "fmin %[o].4s, %[o].4s, %[x].4s", [x] "w" (n));
         if (tanh) { INT8_KOP(n, 6, "fmax %[o].4s, %[o].4s, %[x].4s", [x] "w" (h->n)); h->n = n; }
         else { __asm__("movi %[o].4s, #0\n\tfmax %[o].4s, %[o].4s, %[x].4s" : [o] "=&w" (n) : [x] "w" (h->n)); h->n = n; }
      } else h->n = vmaxq_f32(vdupq_n_f32(tanh ? -1.f : 0.f), vminq_f32(vdupq_n_f32(1.f), n));
   }
   if (s == 7) {
      if (mode == INT8_GLU) h->n = vmulq_f32(vld1q_f32(&aux[i]), h->n);
      if (mode == INT8_GRU_ZR) vst1q_f32(&aux[i], h->n);
      else if (mode == INT8_GRU_H) {
         const float32x4_t z = vld1q_f32(&aux[k]);
         float32x4_t z1;
         if (pack) INT8_KOP(z1, 7, "fsub %[o].4s, %[o].4s, %[x].4s", [x] "w" (z));
         else z1 = vsubq_f32(vdupq_n_f32(1.f), z);
         vst1q_f32(&out[k], vfmaq_f32(vmulq_f32(z1, h->n), z, vld1q_f32(&out[k])));
      } else vst1q_f32(&out[i], h->n);
   }
}

/* The input as int8, 127 for 1. */
INT8_INLINE void int8_input(opus_int8 *x, const float *in, int cols, const opus_int8 *w)
{
   int i;
   const float32x4_t const127 = vdupq_n_f32(127.);
   for (i=0;i<cols-15;i+=16) {
      const int32x4_t a = vcvtnq_s32_f32(vmulq_f32(const127, vld1q_f32(&in[i])));
      const int32x4_t b = vcvtnq_s32_f32(vmulq_f32(const127, vld1q_f32(&in[i+4])));
      const int32x4_t c = vcvtnq_s32_f32(vmulq_f32(const127, vld1q_f32(&in[i+8])));
      const int32x4_t d = vcvtnq_s32_f32(vmulq_f32(const127, vld1q_f32(&in[i+12])));
      const int16x8_t ab = vuzp1q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b));
      const int16x8_t cd = vuzp1q_s16(vreinterpretq_s16_s32(c), vreinterpretq_s16_s32(d));
      vst1q_s8(&x[i], vuzp1q_s8(vreinterpretq_s8_s16(ab), vreinterpretq_s8_s16(cd)));
      /* get the first weights on their way */
      __builtin_prefetch(&w[8*i]);
      __builtin_prefetch(&w[8*i+64]);
   }
   for (;i<cols;i+=4) {
      const int32x4_t a = vcvtnq_s32_f32(vmulq_f32(const127, vld1q_f32(&in[i])));
      const int16x8_t ab = vuzp1q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(a));
      vst1q_lane_s32((opus_int32*)(void*)&x[i], vreinterpretq_s32_s8(vuzp1q_s8(vreinterpretq_s8_s16(ab), vreinterpretq_s8_s16(ab))), 0);
   }
}

/* 16 columns of 8 rows, into acc[0..3]: rows 0-3 and 4-7, twice. One block of
   assembly, so that the compiler leaves the stages of int8_strip() between
   these blocks. */
#if VEC_NEON_DOTPROD
#define INT8_COLS16 do { \
   int8x16_t w0_, w1_, w2_, w3_, w4_, w5_, w6_, w7_, x_; \
   __asm__ volatile( \
      "ldr %q[x_], [%[x]], #16\n\t" \
      "ldp %q[w0], %q[w1], [%[w]]\n\t" \
      "ldp %q[w2], %q[w3], [%[w], #32]\n\t" \
      "ldp %q[w4], %q[w5], [%[w], #64]\n\t" \
      "ldp %q[w6], %q[w7], [%[w], #96]\n\t" \
      "add %[w], %[w], #128\n\t" \
      "sdot %[a].4s, %[w0].16b, %[x_].4b[0]\n\t" \
      "sdot %[b].4s, %[w1].16b, %[x_].4b[0]\n\t" \
      "sdot %[c].4s, %[w2].16b, %[x_].4b[1]\n\t" \
      "sdot %[d].4s, %[w3].16b, %[x_].4b[1]\n\t" \
      "sdot %[a].4s, %[w4].16b, %[x_].4b[2]\n\t" \
      "sdot %[b].4s, %[w5].16b, %[x_].4b[2]\n\t" \
      "sdot %[c].4s, %[w6].16b, %[x_].4b[3]\n\t" \
      "sdot %[d].4s, %[w7].16b, %[x_].4b[3]\n\t" \
      : [w] "+r" (w), [x] "+r" (x), [a] "+w" (acc0), [b] "+w" (acc1), [c] "+w" (acc2), [d] "+w" (acc3), \
        [x_] "=&w" (x_), [w0] "=&w" (w0_), [w1] "=&w" (w1_), [w2] "=&w" (w2_), [w3] "=&w" (w3_), \
        [w4] "=&w" (w4_), [w5] "=&w" (w5_), [w6] "=&w" (w6_), [w7] "=&w" (w7_) \
      : : "memory"); \
   } while (0)
/* The same with the input in a register, and the weights in two: every read of the
   L1 cache costs the stream of weights from L2 a third of a cycle. Block o after w;
   the caller moves w once for all its blocks. */
#define INT8_COLS16X(xk, o) do { \
   int8x16_t w0_, w1_; \
   __asm__ volatile( \
      "ldp %q[w0], %q[w1], [%[w], %[o_]]\n\t" \
      "sdot %[a].4s, %[w0].16b, %[x].4b[0]\n\t" \
      "sdot %[b].4s, %[w1].16b, %[x].4b[0]\n\t" \
      "ldp %q[w0], %q[w1], [%[w], %[o_]+32]\n\t" \
      "sdot %[c].4s, %[w0].16b, %[x].4b[1]\n\t" \
      "sdot %[d].4s, %[w1].16b, %[x].4b[1]\n\t" \
      "ldp %q[w0], %q[w1], [%[w], %[o_]+64]\n\t" \
      "sdot %[a].4s, %[w0].16b, %[x].4b[2]\n\t" \
      "sdot %[b].4s, %[w1].16b, %[x].4b[2]\n\t" \
      "ldp %q[w0], %q[w1], [%[w], %[o_]+96]\n\t" \
      "sdot %[c].4s, %[w0].16b, %[x].4b[3]\n\t" \
      "sdot %[d].4s, %[w1].16b, %[x].4b[3]\n\t" \
      : [a] "+w" (acc0), [b] "+w" (acc1), [c] "+w" (acc2), [d] "+w" (acc3), [w0] "=&w" (w0_), [w1] "=&w" (w1_) \
      : [x] "w" (xk), [w] "r" (w), [o_] "i" (128*(o)) : "memory"); \
   } while (0)
/* 64 or 128 columns with all their inputs loaded first: four or eight reads of the
   L1 cache in a row hold up the weights less than one before every 16 columns. */
#define INT8_LDP(r0, r1) "ldp %q[" #r0 "], %q[" #r1 "], [%[x]], #32\n\t"
#define INT8_COLS64 do { \
   int8x16_t x0_, x1_, x2_, x3_; \
   __asm__ volatile(INT8_LDP(x0, x1) INT8_LDP(x2, x3) \
      : [x] "+r" (x), [x0] "=&w" (x0_), [x1] "=&w" (x1_), [x2] "=&w" (x2_), [x3] "=&w" (x3_) : : "memory"); \
   INT8_COLS16X(x0_, 0); INT8_COLS16X(x1_, 1); INT8_COLS16X(x2_, 2); INT8_COLS16X(x3_, 3); \
   w += 512; \
   } while (0)
#define INT8_COLS128 do { \
   int8x16_t x0_, x1_, x2_, x3_, x4_, x5_, x6_, x7_; \
   __asm__ volatile(INT8_LDP(x0, x1) INT8_LDP(x2, x3) INT8_LDP(x4, x5) INT8_LDP(x6, x7) \
      : [x] "+r" (x), [x0] "=&w" (x0_), [x1] "=&w" (x1_), [x2] "=&w" (x2_), [x3] "=&w" (x3_), \
        [x4] "=&w" (x4_), [x5] "=&w" (x5_), [x6] "=&w" (x6_), [x7] "=&w" (x7_) : : "memory"); \
   INT8_COLS16X(x0_, 0); INT8_COLS16X(x1_, 1); INT8_COLS16X(x2_, 2); INT8_COLS16X(x3_, 3); \
   INT8_COLS16X(x4_, 4); INT8_COLS16X(x5_, 5); INT8_COLS16X(x6_, 6); INT8_COLS16X(x7_, 7); \
   w += 1024; \
   } while (0)
/* `wide`: how many registers of 16 inputs a layer keeps, 8, 4, 2 or 0; each kind has a copy of the loops of its own.
   `exact`: the number of inputs, if the loops are for just one, or 0: then its rows need no tests for further columns.
   Without an activation there is room for up to 16; with one, for 12 if its
   constants are packed (`pack`). */
#define INT8_SPLIT 1
#define INT8_COLS16D INT8_COLS16
#else
#define INT8_COLS16X(xk, o) INT8_COLS16
#define INT8_SPLIT 0
#endif

#define INT8_DUP4(p) vreinterpretq_s8_s32(vld1q_dup_s32((const opus_int32*)(const void*)(p)))

#if VEC_NEON_DOTPROD
#define INT8_COLS8(xa, xb) do { \
   const int8x16_t x0_ = xa, x1_ = xb; \
   acc0 = vdotq_s32(acc0, vld1q_s8(w), x0_); \
   acc1 = vdotq_s32(acc1, vld1q_s8(&w[16]), x0_); \
   acc2 = vdotq_s32(acc2, vld1q_s8(&w[32]), x1_); \
   acc3 = vdotq_s32(acc3, vld1q_s8(&w[48]), x1_); \
   w += 64; \
   } while (0)
#define INT8_COLS4(xa) do { \
   const int8x16_t x0_ = xa; \
   acc0 = vdotq_s32(acc0, vld1q_s8(w), x0_); \
   acc1 = vdotq_s32(acc1, vld1q_s8(&w[16]), x0_); \
   w += 32; \
   } while (0)
#define INT8_SUM do { a->acc = vaddq_s32(acc0, acc2); b->acc = vaddq_s32(acc1, acc3); } while (0)
#else
/* Two products per 16 bit lane, at most 2*127*128: no weight is -128. acc0 and
   acc1 have rows 0-1 and 2-3, two sums each, acc2 and acc3 rows 4-5 and 6-7.
   Assembly because the order counts: with the products of the same rows next to
   each other 9 cycles for 16 columns, as compiled 11.5. */
/* 8 columns at w+o. xa, xb: names of the registers with four times the inputs 0-3 and
   4-7; la, lb: instructions that fill them, if any. */
#define INT8_ASM8(o, xa, xb, la, lb) \
   "ldp %q[w0], %q[w1], [%[w], #" o "]\n\t" \
   "ldp %q[w2], %q[w3], [%[w], #" o "+32]\n\t" \
   la \
   "smull %[p].8h, %[w0].8b, %[" xa "].8b\n\t" \
   "smull2 %[q].8h, %[w0].16b, %[" xa "].16b\n\t" \
   lb \
   "smlal %[p].8h, %[w2].8b, %[" xb "].8b\n\t" \
   "smlal2 %[q].8h, %[w2].16b, %[" xb "].16b\n\t" \
   "sadalp %[a].4s, %[p].8h\n\t" \
   "sadalp %[b].4s, %[q].8h\n\t" \
   "smull %[p].8h, %[w1].8b, %[" xa "].8b\n\t" \
   "smull2 %[q].8h, %[w1].16b, %[" xa "].16b\n\t" \
   "smlal %[p].8h, %[w3].8b, %[" xb "].8b\n\t" \
   "smlal2 %[q].8h, %[w3].16b, %[" xb "].16b\n\t" \
   "sadalp %[c].4s, %[p].8h\n\t" \
   "sadalp %[d].4s, %[q].8h\n\t"
#define INT8_OUTS [w] "+r" (w), [a] "+w" (acc0), [b] "+w" (acc1), [c] "+w" (acc2), [d] "+w" (acc3), [p] "=&w" (p_), [q] "=&w" (q_), \
   [w0] "=&w" (w0_), [w1] "=&w" (w1_), [w2] "=&w" (w2_), [w3] "=&w" (w3_)
#define INT8_COLS8(xa, xb) do { \
   const int8x16_t x0_ = xa, x1_ = xb; \
   int8x16_t w0_, w1_, w2_, w3_; \
   int16x8_t p_, q_; \
   __asm__ volatile(INT8_ASM8("0", "x0", "x1", "", "") "add %[w], %[w], #64\n\t" \
      : INT8_OUTS : [x0] "w" (x0_), [x1] "w" (x1_) : "memory"); \
   } while (0)
#define INT8_ASM16(text) do { \
   int8x16_t w0_, w1_, w2_, w3_, x0_, x1_, x2_, x3_; \
   int16x8_t p_, q_; \
   __asm__ volatile(text "add %[w], %[w], #128\n\t" \
      : INT8_OUTS, [x] "+r" (x), [x0] "=&w" (x0_), [x1] "=&w" (x1_), [x2] "=&w" (x2_), [x3] "=&w" (x3_) : : "memory"); \
   } while (0)
/* 16 columns, each group of 4 inputs loaded just before its products: this keeps the
   core fed over long rows. For 64 to 127 columns one load and four dup are better. */
#define INT8_LD1R(r) "ld1r {%[" r "].4s}, [%[x]], #4\n\t"
#define INT8_COLS16 INT8_ASM16(INT8_ASM8("0", "x0", "x1", INT8_LD1R("x0"), INT8_LD1R("x1")) INT8_ASM8("64", "x2", "x3", INT8_LD1R("x2"), INT8_LD1R("x3")))
#define INT8_COLS16D INT8_ASM16( \
   "ldr %q[x3], [%[x]], #16\n\t" \
   "dup %[x0].4s, %[x3].s[0]\n\t" \
   "dup %[x1].4s, %[x3].s[1]\n\t" \
   "dup %[x2].4s, %[x3].s[2]\n\t" \
   "dup %[x3].4s, %[x3].s[3]\n\t" \
   INT8_ASM8("0", "x0", "x1", "", "") INT8_ASM8("64", "x2", "x3", "", ""))
#define INT8_COLS4(xa) do { \
   const int8x16_t x0_ = xa, w0_ = vld1q_s8(w), w1_ = vld1q_s8(&w[16]); \
   acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(w0_), vget_low_s8(x0_))); \
   acc1 = vpadalq_s16(acc1, vmull_high_s8(w0_, x0_)); \
   acc2 = vpadalq_s16(acc2, vmull_s8(vget_low_s8(w1_), vget_low_s8(x0_))); \
   acc3 = vpadalq_s16(acc3, vmull_high_s8(w1_, x0_)); \
   w += 32; \
   } while (0)
#define INT8_SUM do { a->acc = vpaddq_s32(acc0, acc1); b->acc = vpaddq_s32(acc2, acc3); } while (0)
#endif

/* The sums of the next 8 rows, and meanwhile the outputs i to i+7 of the 8 rows
   before. Finishing those after their own sums, a chain of some 45 cycles,
   would fill the core's instruction window and hold up the weights. */
INT8_INLINE const opus_int8 *int8_strip(const opus_int8 *w, const opus_int8 *x, const int8x16_t *xr, const int wide, int cols, const int pack, const float32x4_t *c, const int mode, const LinearLayer *l, int i, float *out, float *aux, const float *in, int8_half *a, int8_half *b)
{
   int32x4_t acc0 = vdupq_n_s32(0), acc1 = acc0, acc2 = acc0, acc3 = acc0;
#define STAGE_A(s) int8_stage(s, pack, c, mode, l, i, out, aux, in, a)
#define STAGE_B(s) int8_stage(s, pack, c, mode, l, i+4, out, aux, in, b)
#define STAGE(s) STAGE_A(s); STAGE_B(s)
   if (!INT8_SPLIT && cols >= 128) {
      /* the second four outputs one block behind the first */
      INT8_COLS16; STAGE_A(0);
      INT8_COLS16; STAGE_A(1); STAGE_B(0);
      INT8_COLS16; STAGE_A(2); STAGE_B(1);
      INT8_COLS16; STAGE_A(3); STAGE_B(2);
      INT8_COLS16; STAGE_A(4); STAGE_B(3);
      INT8_COLS16; STAGE_A(5); STAGE_B(4);
      INT8_COLS16; STAGE_A(6); STAGE_B(5);
      INT8_COLS16; STAGE_A(7); STAGE_B(6);
      STAGE_B(7);
      cols -= 128;
   } else if (INT8_SPLIT && wide >= 8) {
      INT8_COLS16X(xr[0], 0); STAGE(0);
      INT8_COLS16X(xr[1], 1); STAGE(1);
      INT8_COLS16X(xr[2], 2); STAGE(2);
      INT8_COLS16X(xr[3], 3); STAGE(3);
      INT8_COLS16X(xr[4], 4); STAGE(4);
      INT8_COLS16X(xr[5], 5); STAGE(5);
      INT8_COLS16X(xr[6], 6); STAGE(6);
      INT8_COLS16X(xr[7], 7); STAGE(7);
      w += 1024;
      if (wide > 8) {
         INT8_COLS16X(xr[8], 0);
         INT8_COLS16X(xr[9], 1);
         if (wide > 10) INT8_COLS16X(xr[10], 2);
         if (wide > 11) INT8_COLS16X(xr[11], 3);
         if (wide > 12) INT8_COLS16X(xr[12], 4);
         if (wide > 13) INT8_COLS16X(xr[13], 5);
         if (wide > 14) INT8_COLS16X(xr[14], 6);
         if (wide > 15) INT8_COLS16X(xr[15], 7);
         w += 128*(wide-8);
      }
#if VEC_NEON_DOTPROD
      x += 16*wide;
#endif
      cols -= 16*wide;
   } else if (INT8_SPLIT && wide == 4) {
      INT8_COLS16X(xr[0], 0); STAGE(0); STAGE(1);
      INT8_COLS16X(xr[1], 1); STAGE(2); STAGE(3);
      INT8_COLS16X(xr[2], 2); STAGE(4); STAGE(5);
      INT8_COLS16X(xr[3], 3); STAGE(6); STAGE(7);
      x += 64;
      w += 512;
      cols -= 64;
   } else if (INT8_SPLIT && wide == 2) {
      INT8_COLS16X(xr[0], 0); STAGE(0); STAGE(1); STAGE(2); STAGE(3);
      INT8_COLS16X(xr[1], 1); STAGE(4); STAGE(5); STAGE(6); STAGE(7);
      x += 32;
      w += 256;
      cols -= 32;
   } else if (cols >= 64) {
      INT8_COLS16D; STAGE(0); STAGE(1);
      INT8_COLS16D; STAGE(2); STAGE(3);
      INT8_COLS16D; STAGE(4); STAGE(5);
      INT8_COLS16D; STAGE(6); STAGE(7);
      cols -= 64;
   } else {
      STAGE(0); STAGE(1); STAGE(2); STAGE(3); STAGE(4); STAGE(5); STAGE(6); STAGE(7);
   }
#if VEC_NEON_DOTPROD
   if (wide == 12 && mode == INT8_TANH) {
      /* the layers of 328, 688 and 768 inputs */
      for (;cols>=128;cols-=128) INT8_COLS128;
      for (;cols>=64;cols-=64) INT8_COLS64;
   }
#endif
   for (;cols>=16;cols-=16) INT8_COLS16;
   if (cols >= 8) {
      INT8_COLS8(INT8_DUP4(x), INT8_DUP4(&x[4]));
      x += 8;
      cols -= 8;
   }
   if (cols > 0) INT8_COLS4(INT8_DUP4(x));
   INT8_SUM;
   return w;
}

/* Two blocks of a sparse layer. No index is negative; "ldpsw", which the compiler
   takes for them, costs three times an "ldp". */
#if VEC_NEON_DOTPROD
#define INT8_PAIR do { \
   int8x16_t w0_, w1_, w2_, w3_, x0_, x1_; \
   size_t j0_, j1_; \
   __asm__ volatile( \
      "ldp %w[j0], %w[j1], [%[idx], #0]\n\t" \
      "ldr %s[x0], [%[x], %[j0]]\n\t" \
      "ldr %s[x1], [%[x], %[j1]]\n\t" \
      "ldp %q[w0], %q[w1], [%[w], #0]\n\t" \
      "ldp %q[w2], %q[w3], [%[w], #32]\n\t" \
      "sdot %[a].4s, %[w0].16b, %[x0].4b[0]\n\t" \
      "sdot %[b].4s, %[w1].16b, %[x0].4b[0]\n\t" \
      "sdot %[c].4s, %[w2].16b, %[x1].4b[0]\n\t" \
      "sdot %[d].4s, %[w3].16b, %[x1].4b[0]\n\t" \
      "add %[idx], %[idx], #8\n\t" \
      "add %[w], %[w], #64\n\t" \
      : [w] "+r" (w), [idx] "+r" (idx), [a] "+w" (acc0), [b] "+w" (acc1), [c] "+w" (acc2), [d] "+w" (acc3), \
        [w0] "=&w" (w0_), [w1] "=&w" (w1_), [w2] "=&w" (w2_), [w3] "=&w" (w3_), [x0] "=&w" (x0_), [x1] "=&w" (x1_), \
        [j0] "=&r" (j0_), [j1] "=&r" (j1_) \
      : [x] "r" (x) : "memory"); \
   } while (0)
#define INT8_PAIR2 do { \
   int8x16_t w0_, w1_, w2_, w3_, x0_, x1_; \
   size_t j0_, j1_; \
   __asm__ volatile( \
      "ldp %w[j0], %w[j1], [%[idx], #0]\n\t" \
      "ldr %s[x0], [%[x], %[j0]]\n\t" \
      "ldr %s[x1], [%[x], %[j1]]\n\t" \
      "ldp %q[w0], %q[w1], [%[w], #0]\n\t" \
      "ldp %q[w2], %q[w3], [%[w], #32]\n\t" \
      "sdot %[a].4s, %[w0].16b, %[x0].4b[0]\n\t" \
      "sdot %[b].4s, %[w1].16b, %[x0].4b[0]\n\t" \
      "sdot %[c].4s, %[w2].16b, %[x1].4b[0]\n\t" \
      "sdot %[d].4s, %[w3].16b, %[x1].4b[0]\n\t" \
      "ldp %w[j0], %w[j1], [%[idx], #8]\n\t" \
      "ldr %s[x0], [%[x], %[j0]]\n\t" \
      "ldr %s[x1], [%[x], %[j1]]\n\t" \
      "ldp %q[w0], %q[w1], [%[w], #64]\n\t" \
      "ldp %q[w2], %q[w3], [%[w], #96]\n\t" \
      "sdot %[e].4s, %[w0].16b, %[x0].4b[0]\n\t" \
      "sdot %[f].4s, %[w1].16b, %[x0].4b[0]\n\t" \
      "sdot %[g].4s, %[w2].16b, %[x1].4b[0]\n\t" \
      "sdot %[h].4s, %[w3].16b, %[x1].4b[0]\n\t" \
      "add %[idx], %[idx], #16\n\t" \
      "add %[w], %[w], #128\n\t" \
      : [w] "+r" (w), [idx] "+r" (idx), [a] "+w" (acc0), [b] "+w" (acc1), [c] "+w" (acc2), [d] "+w" (acc3), \
        [e] "+w" (acc4), [f] "+w" (acc5), [g] "+w" (acc6), [h] "+w" (acc7), \
        [w0] "=&w" (w0_), [w1] "=&w" (w1_), [w2] "=&w" (w2_), [w3] "=&w" (w3_), [x0] "=&w" (x0_), [x1] "=&w" (x1_), \
        [j0] "=&r" (j0_), [j1] "=&r" (j1_) \
      : [x] "r" (x) : "memory"); \
   } while (0)
#else
#define INT8_PAIR do { \
   const unsigned j0_ = idx[0], j1_ = idx[1]; \
   INT8_COLS8(INT8_DUP4(&x[j0_]), INT8_DUP4(&x[j1_])); \
   idx += 2; \
   } while (0)
#endif

/* The same for a sparse layer: idx has the number of blocks of 4 columns, then
   where in x each one is. */
INT8_INLINE const opus_int8 *int8_strip_sparse(const opus_int8 *w, const opus_int8 *x, const int **idx_, const int pack, const float32x4_t *c, const int mode, const LinearLayer *l, int i, float *out, float *aux, const float *in, int8_half *a, int8_half *b)
{
   const int *idx = *idx_;
   int n = *idx++;
   int32x4_t acc0 = vdupq_n_s32(0), acc1 = acc0, acc2 = acc0, acc3 = acc0;
   STAGE(0); STAGE(1); STAGE(2); STAGE(3); STAGE(4); STAGE(5); STAGE(6); STAGE(7);
#if VEC_NEON_DOTPROD
   {
      int32x4_t acc4 = vdupq_n_s32(0), acc5 = acc4, acc6 = acc4, acc7 = acc4;
      for (;n>=4;n-=4) INT8_PAIR2;
      acc0 = vaddq_s32(acc0, acc4); acc1 = vaddq_s32(acc1, acc5); acc2 = vaddq_s32(acc2, acc6); acc3 = vaddq_s32(acc3, acc7);
   }
#endif
   for (;n>=2;n-=2) INT8_PAIR;
   if (n > 0) {
      INT8_COLS4(INT8_DUP4(&x[idx[0]]));
      idx++;
   }
   INT8_SUM;
   *idx_ = idx;
   return w;
}
#undef STAGE
#undef STAGE_A
#undef STAGE_B

INT8_INLINE void int8_layer(const LinearLayer *layer, float *out, const float *in, const int mode, float *aux, const int sparse, const int wide, const int exact)
{
   /* a copy that stays in registers: the assembly blocks clobber memory. It does
      not pay for the plain version, whose weights take longer. */
   LinearLayer copy = *layer;
   const LinearLayer *const l = INT8_SPLIT ? &copy : layer;
   opus_int32 x_int[MAX_INPUTS/4+4] __attribute__((aligned(64)));
   opus_int8 *x = (opus_int8*) x_int;
   const opus_int8 *w = l->weights;
   const int *idx = l->weights_idx;
   const int rows = l->nb_outputs, cols = exact ? exact : l->nb_inputs;
   /* the mode of the first rows, and of those from `split` on */
   const int mode1 = mode == INT8_GRU ? INT8_GRU_ZR : mode;
   const int mode2 = mode == INT8_GRU ? INT8_GRU_H : mode;
   const int split = mode == INT8_GRU ? 2*cols : rows;
   int8_half a, b;
   int8x16_t xr[16];
   const int pack = wide > 8;
   float32x4_t c[2];
   int i;
   if (exact) copy.nb_inputs = cols;
   if (rows <= 0) return;
/* the compiler would make eight registers of them again if it knew the numbers */
#define INT8_CONSTS(m) if (pack) { const float *t = int8_const[(m) == INT8_TANH || (m) == INT8_GRU_H]; c[0] = vld1q_f32(t); c[1] = vld1q_f32(&t[4]); __asm__("" : "+w" (c[0]), "+w" (c[1])); }
   int8_input(x, in, cols, w);
   if (wide) _Pragma("GCC unroll 16") for (i=0;i<wide;i++) xr[i] = vld1q_s8(&x[16*i]);
#define STRIP(m) w = sparse ? int8_strip_sparse(w, x, &idx, pack, c, m, l, i-8, out, aux, in, &a, &b) : int8_strip(w, x, xr, wide, cols, pack, c, m, l, i-8, out, aux, in, &a, &b)
#define STAGES(m) do { int s_; _Pragma("GCC unroll 8") for (s_=0;s_<8;s_++) { \
      int8_stage(s_, pack, c, m, l, i-8, out, aux, in, &a); int8_stage(s_, pack, c, m, l, i-4, out, aux, in, &b); } } while (0)
   i = 0;
   STRIP(INT8_NOTHING);
   INT8_CONSTS(mode1)
   for (i=8;i<rows && i<=split;i+=8) STRIP(mode1);
   if (mode == INT8_GRU) {
      INT8_CONSTS(mode2)
      for (;i<rows;i+=8) STRIP(mode2);
   }
   STAGES(mode2);
#undef STRIP
#undef STAGES
#undef INT8_CONSTS
}

/* One function for every mode and kind of layer (sparse, or dense with at least so many
   inputs): in one large function with all of them gcc makes slower loops. */
#if defined(__GNUC__)
#define INT8_ONE __attribute__((noinline)) static void
#else
#define INT8_ONE static void
#endif
#define INT8_MODES(kind, sparse, wide, exact) \
INT8_ONE int8_linear_##kind(const LinearLayer *l, float *out, const float *in, float *aux) { int8_layer(l, out, in, INT8_LINEAR, aux, sparse, wide, exact); } \
INT8_ONE int8_sigmoid_##kind(const LinearLayer *l, float *out, const float *in, float *aux) { int8_layer(l, out, in, INT8_SIGMOID, aux, sparse, wide, exact); } \
INT8_ONE int8_tanh_##kind(const LinearLayer *l, float *out, const float *in, float *aux) { int8_layer(l, out, in, INT8_TANH, aux, sparse, wide, exact); } \
INT8_ONE int8_glu_##kind(const LinearLayer *l, float *out, const float *in, float *aux) { int8_layer(l, out, in, INT8_GLU, aux, sparse, wide, exact); } \
INT8_ONE int8_gru_##kind(const LinearLayer *l, float *out, const float *in, float *aux) { int8_layer(l, out, in, INT8_GRU, aux, sparse, wide, exact); }
#define INT8_CALL(kind) switch (mode) { \
      case INT8_SIGMOID: int8_sigmoid_##kind(l, out, in, aux); break; \
      case INT8_TANH: int8_tanh_##kind(l, out, in, aux); break; \
      case INT8_GLU: int8_glu_##kind(l, out, in, aux); break; \
      case INT8_GRU: int8_gru_##kind(l, out, in, aux); break; \
      default: int8_linear_##kind(l, out, in, aux); \
   }
INT8_MODES(sparse, 1, 0, 0)
INT8_MODES(dense, 0, 0, 0)
#if INT8_SPLIT
/* x: just one width, one of the models'; r: any from that number of registers on */
#define INT8_X(name, mode, wide, cols) INT8_ONE int8_##name##_x##cols(const LinearLayer *l, float *out, const float *in, float *aux) { int8_layer(l, out, in, mode, aux, 0, wide, cols); }
#define INT8_R(name, mode, wide) INT8_ONE int8_##name##_r##wide(const LinearLayer *l, float *out, const float *in, float *aux) { int8_layer(l, out, in, mode, aux, 0, wide, 0); }
INT8_X(linear, INT8_LINEAR, 12, 192)
INT8_X(linear, INT8_LINEAR, 13, 208)
INT8_X(linear, INT8_LINEAR, 15, 240)
INT8_X(linear, INT8_LINEAR, 16, 272)
INT8_R(linear, INT8_LINEAR, 16)
INT8_X(gru, INT8_GRU, 10, 160)
INT8_X(gru, INT8_GRU, 12, 192)
INT8_X(glu, INT8_GLU, 10, 160)
INT8_X(glu, INT8_GLU, 12, 192)
INT8_X(tanh, INT8_TANH, 12, 328)
INT8_X(tanh, INT8_TANH, 12, 688)
INT8_X(tanh, INT8_TANH, 12, 768)
INT8_R(tanh, INT8_TANH, 12)
INT8_X(linear, INT8_LINEAR, 4, 64)
INT8_X(gru, INT8_GRU, 4, 64)
INT8_MODES(w128, 0, 8, 128)
INT8_MODES(w64, 0, 4, 0)
INT8_MODES(w32, 0, 2, 0)
#define INT8_WIDE \
   if (mode == INT8_LINEAR && l->nb_inputs == 272) int8_linear_x272(l, out, in, aux); else \
   if (mode == INT8_LINEAR && l->nb_inputs == 240) int8_linear_x240(l, out, in, aux); else \
   if (mode == INT8_LINEAR && l->nb_inputs == 208) int8_linear_x208(l, out, in, aux); else \
   if (mode == INT8_LINEAR && l->nb_inputs == 192) int8_linear_x192(l, out, in, aux); else \
   if (mode == INT8_LINEAR && l->nb_inputs == 64) int8_linear_x64(l, out, in, aux); else \
   if (mode == INT8_GRU && l->nb_inputs == 192) int8_gru_x192(l, out, in, aux); else \
   if (mode == INT8_GRU && l->nb_inputs == 160) int8_gru_x160(l, out, in, aux); else \
   if (mode == INT8_GRU && l->nb_inputs == 64) int8_gru_x64(l, out, in, aux); else \
   if (mode == INT8_GLU && l->nb_inputs == 192) int8_glu_x192(l, out, in, aux); else \
   if (mode == INT8_GLU && l->nb_inputs == 160) int8_glu_x160(l, out, in, aux); else \
   if (mode == INT8_TANH && l->nb_inputs == 328) int8_tanh_x328(l, out, in, aux); else \
   if (mode == INT8_TANH && l->nb_inputs == 688) int8_tanh_x688(l, out, in, aux); else \
   if (mode == INT8_TANH && l->nb_inputs == 768) int8_tanh_x768(l, out, in, aux); else \
   if (mode == INT8_LINEAR && l->nb_inputs >= 256) int8_linear_r16(l, out, in, aux); else \
   if (mode == INT8_TANH && l->nb_inputs >= 192) int8_tanh_r12(l, out, in, aux); else \
   if (l->nb_inputs == 128) INT8_CALL(w128) \
   else if (l->nb_inputs >= 64) INT8_CALL(w64) \
   else if (l->nb_inputs >= 32) INT8_CALL(w32) \
   else
#else
#define INT8_WIDE
#endif
#define INT8_LAYER(name) \
void name(const LinearLayer *l, float *out, const float *in, int mode, float *aux) \
{ \
   if (l->weights_idx != NULL) INT8_CALL(sparse) \
   else INT8_WIDE INT8_CALL(dense) \
}

#endif

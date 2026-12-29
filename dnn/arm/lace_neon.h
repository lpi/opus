/* Copyright (c) 2023 Amazon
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

/* AArch64 NEON for the filters of lace_process_20ms_frame, with exactly the output of adacomb_process_frame and
 * adaconv_process_frame run subframe by subframe.
 *
 * Each filter runs over one buffer that holds its history and the whole frame, so the history is copied once per frame instead of
 * twice per subframe, and nothing is cleared first. The gains come from layers with one output, a sum of 128 products that has to
 * run in order; five layers and four subframes run side by side. gcc only: clang vectorises some of the C's sums (one-output
 * layers, the kernel's norm) and rounds them differently there, so its builds keep the C.
 */
#ifndef LACE_NEON_H
#define LACE_NEON_H

#include <math.h>
#include <arm_neon.h>
#include "arm/pitch_neon_exact.h"
#include "vec_neon.h"
#include "osce_math_neon.h"

/* a + b * c. An unoptimised gcc build rounds twice, as the C there does (see pitch_neon_exact.h). */
#if defined(__OPTIMIZE__)
#define LACE_MLA(a, b, c) vfmaq_f32(a, b, c)
#else
#define LACE_MLA(a, b, c) vaddq_f32(a, vmulq_f32(b, c))
#endif

#define LACE_HISTORY (ADACOMB_MAX_KERNEL_SIZE + ADACOMB_MAX_LAG)

/* compute_linear for n layers with 128 float inputs and one output, on the four subframes of x: out[layer][subframe]. */
static void lace_gains_neon(float out[][4], const LinearLayer *const *layer, int n, const float *x)
{
   float32x4_t s[5];
   int j, k;
   celt_assert(n == 5);
   for (k = 0; k < 5; k++)
   {
      celt_assert(layer[k]->nb_inputs == LACE_COND_DIM && layer[k]->nb_outputs == 1 && layer[k]->float_weights != NULL && layer[k]->bias != NULL && layer[k]->diag == NULL);
      s[k] = vdupq_n_f32(0);
   }
   for (j = 0; j < LACE_COND_DIM; j += 4)
   {
      const float32x4_t a = vld1q_f32(x + j), b = vld1q_f32(x + LACE_COND_DIM + j), c = vld1q_f32(x + 2*LACE_COND_DIM + j), d = vld1q_f32(x + 3*LACE_COND_DIM + j);
      const float32x4_t p = vzip1q_f32(a, c), q = vzip2q_f32(a, c), r = vzip1q_f32(b, d), t = vzip2q_f32(b, d);
      const float32x4_t x0 = vzip1q_f32(p, r), x1 = vzip2q_f32(p, r), x2 = vzip1q_f32(q, t), x3 = vzip2q_f32(q, t);
      _Pragma("GCC unroll 5")
      for (k = 0; k < 5; k++)
      {
         const float32x4_t w = vld1q_f32(layer[k]->float_weights + j);
         s[k] = XCORR_MADD(s[k], x0, w, 0);
         s[k] = XCORR_MADD(s[k], x1, w, 1);
         s[k] = XCORR_MADD(s[k], x2, w, 2);
         s[k] = XCORR_MADD(s[k], x3, w, 3);
      }
   }
   for (k = 0; k < 5; k++) vst1q_f32(out[k], vaddq_f32(s[k], vdupq_n_f32(layer[k]->bias[0])));
}

/* compute_activation(ACTIVATION_TANH) of single values: vec_tanh's tail, which is not its four-lane approximation. */
static OPUS_INLINE float32x4_t lace_tanh_neon(float32x4_t x)
{
   float32x4_t e = exp4_approx(vaddq_f32(x, x));
   __asm__("" : "+w" (e));   /* its last product is rounded before the 1 */
   return vdivq_f32(vsubq_f32(e, vdupq_n_f32(1.f)), vaddq_f32(e, vdupq_n_f32(1.f)));
}
/* exp(a * tanh(g) + b) */
static OPUS_INLINE void lace_tanh_gain(float *g, float a, float b)
{
   vst1q_f32(g, osce_exp_ps(LACE_MLA(vdupq_n_f32(b), vdupq_n_f32(a), lace_tanh_neon(vld1q_f32(g))), 1));
}
/* exp(limit - relu(g)) */
static OPUS_INLINE void lace_relu_gain(float *g, float limit)
{
   const float32x4_t x = vld1q_f32(g), zero = vdupq_n_f32(0);
   vst1q_f32(g, osce_exp_ps(vsubq_f32(vdupq_n_f32(limit), vbslq_f32(vcltq_f32(x, zero), zero, x)), 1));
}

/* scale_kernel for one channel of 16 taps, on the kernels of the four subframes. */
static void lace_scale_kernels(float *kernel, const float *gain)
{
   float32x4_t k[4][4], n = vdupq_n_f32(0), g;
   float64x2_t lo, hi;
   int i, q;
   _Pragma("GCC unroll 4")
   for (i = 0; i < 4; i++)
   {
      float32x4_t a[4];
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++) a[q] = k[q][i] = vld1q_f32(kernel + 16*q + 4*i);
      osce_transpose4(a);
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++) n = LACE_MLA(n, a[q], a[q]);
   }
   /* 1.f / (1e-6f + sqrt(n)): sqrt, sum and division are in double */
   lo = vdivq_f64(vdupq_n_f64(1), vaddq_f64(vdupq_n_f64(1e-6f), vsqrtq_f64(vcvt_f64_f32(vget_low_f32(n)))));
   hi = vdivq_f64(vdupq_n_f64(1), vaddq_f64(vdupq_n_f64(1e-6f), vsqrtq_f64(vcvt_high_f64_f32(n))));
   g = vmulq_f32(vcvt_high_f32_f64(vcvt_f32_f64(lo), hi), vld1q_f32(gain));
#define SCALE(q) for (i = 0; i < 4; i++) vst1q_f32(kernel + 16*q + 4*i, vmulq_laneq_f32(k[q][i], g, q));
   SCALE(0) SCALE(1) SCALE(2) SCALE(3)
#undef SCALE
}

/* celt_pitch_xcorr for 16 taps and 40 lags. Lag vector i at tap 4*j + l reads y + 4*(i + j) + l: going along i + j, one load serves up to
 * four lag vectors, and each still adds its taps in order. Two halves of 20 lags side by side keep the multipliers busy. */
static OPUS_INLINE void lace_xcorr40_neon(float32x4_t *s, const float *k, const float *y)
{
   const float32x4_t k0 = vld1q_f32(k), k1 = vld1q_f32(k + 4), k2 = vld1q_f32(k + 8), k3 = vld1q_f32(k + 12);
   float32x4_t u, v, a0, a1, a2, a3, a4, b0, b1, b2, b3, b4;
   a0 = a1 = a2 = a3 = a4 = b0 = b1 = b2 = b3 = b4 = vdupq_n_f32(0);
#define ADD(i, j, l) a##i = XCORR_MADD(a##i, u, k##j, l); b##i = XCORR_MADD(b##i, v, k##j, l);
#define TAP(n, l, ops) u = vld1q_f32(y + 4*n + l); v = vld1q_f32(y + 20 + 4*n + l); ops
#define ROW0(l) TAP(0, l, ADD(0, 0, l))
#define ROW1(l) TAP(1, l, ADD(0, 1, l) ADD(1, 0, l))
#define ROW2(l) TAP(2, l, ADD(0, 2, l) ADD(1, 1, l) ADD(2, 0, l))
#define ROW3(l) TAP(3, l, ADD(0, 3, l) ADD(1, 2, l) ADD(2, 1, l) ADD(3, 0, l))
#define ROW4(l) TAP(4, l, ADD(1, 3, l) ADD(2, 2, l) ADD(3, 1, l) ADD(4, 0, l))
#define ROW5(l) TAP(5, l, ADD(2, 3, l) ADD(3, 2, l) ADD(4, 1, l))
#define ROW6(l) TAP(6, l, ADD(3, 3, l) ADD(4, 2, l))
#define ROW7(l) TAP(7, l, ADD(4, 3, l))
   ROW0(0) ROW0(1) ROW0(2) ROW0(3)
   ROW1(0) ROW1(1) ROW1(2) ROW1(3)
   ROW2(0) ROW2(1) ROW2(2) ROW2(3)
   ROW3(0) ROW3(1) ROW3(2) ROW3(3)
   ROW4(0) ROW4(1) ROW4(2) ROW4(3)
   ROW5(0) ROW5(1) ROW5(2) ROW5(3)
   ROW6(0) ROW6(1) ROW6(2) ROW6(3)
   ROW7(0) ROW7(1) ROW7(2) ROW7(3)
#undef ROW0
#undef ROW1
#undef ROW2
#undef ROW3
#undef ROW4
#undef ROW5
#undef ROW6
#undef ROW7
#undef TAP
#undef ADD
   s[0] = a0; s[1] = a1; s[2] = a2; s[3] = a3; s[4] = a4;
   s[5] = b0; s[6] = b1; s[7] = b2; s[8] = b3; s[9] = b4;
}

/* adacomb_process_frame for the four subframes: x is the input with LACE_HISTORY samples before it (filled in here), y the output.
 * kernel: the four subframes' scaled kernels, gg: global gain. */
static void lace_comb_neon(AdaCombState *st, float *y, float *x, const float *kernel, const float *gg, const int *periods, const float *window)
{
   int q, i;
   OPUS_COPY(x - LACE_HISTORY, st->history, LACE_HISTORY);
   for (q = 0; q < 4; q++)
   {
      float32x4_t a[10], b[10], g0, g1;
      const float last_gain = st->last_global_gain, global_gain = gg[q];
      g0 = vdupq_n_f32(last_gain);
      g1 = vdupq_n_f32(global_gain);
      lace_xcorr40_neon(a, st->last_kernel, x - LACE_CF1_LEFT_PADDING - st->last_pitch_lag);
      lace_xcorr40_neon(b, kernel, x - LACE_CF1_LEFT_PADDING - periods[q]);
      for (i = 0; i < 10; i++)
      {
         const float32x4_t w = vld1q_f32(window + 4*i), v = vmulq_f32(vsubq_f32(vdupq_n_f32(1.f), w), g1);
         const float32x4_t s = LACE_MLA(vmulq_f32(v, b[i]), vmulq_f32(g0, w), a[i]);
         vst1q_f32(y + 4*i, LACE_MLA(s, LACE_MLA(v, w, g0), vld1q_f32(x + 4*i)));
      }
      lace_xcorr40_neon(b, kernel, x + 40 - LACE_CF1_LEFT_PADDING - periods[q]);
      for (i = 0; i < 10; i++) vst1q_f32(y + 40 + 4*i, vmulq_f32(g1, vaddq_f32(b[i], vld1q_f32(x + 40 + 4*i))));
      OPUS_COPY(st->last_kernel, kernel, ADACOMB_MAX_KERNEL_SIZE);
      st->last_pitch_lag = periods[q];
      st->last_global_gain = global_gain;
      kernel += ADACOMB_MAX_KERNEL_SIZE;
      x += LACE_FRAME_SIZE;
      y += LACE_FRAME_SIZE;
   }
   OPUS_COPY(st->history, x - LACE_HISTORY, LACE_HISTORY);
}

/* adaconv_process_frame, one channel, for the four subframes: x is the input with 16 samples before it (filled in here). */
static void lace_conv_neon(AdaConvState *st, float *y, float *x, const float *kernel, const float *window)
{
   const float32x4_t zero = vdupq_n_f32(0);
   int q, i;
   OPUS_COPY(x - LACE_AF1_KERNEL_SIZE, st->history, LACE_AF1_KERNEL_SIZE);
   for (q = 0; q < 4; q++)
   {
      float32x4_t a[10], b[10];
      lace_xcorr40_neon(a, st->last_kernel, x - LACE_AF1_LEFT_PADDING);
      lace_xcorr40_neon(b, kernel, x - LACE_AF1_LEFT_PADDING);
      for (i = 0; i < 10; i++)
      {
         const float32x4_t w = vld1q_f32(window + 4*i);
         vst1q_f32(y + 4*i, LACE_MLA(LACE_MLA(zero, w, a[i]), vsubq_f32(vdupq_n_f32(1.f), w), b[i]));
      }
      lace_xcorr40_neon(b, kernel, x + 40 - LACE_AF1_LEFT_PADDING);
      for (i = 0; i < 10; i++) vst1q_f32(y + 40 + 4*i, vaddq_f32(zero, b[i]));
      OPUS_COPY(st->last_kernel, kernel, LACE_AF1_KERNEL_SIZE);
      kernel += LACE_AF1_KERNEL_SIZE;
      x += LACE_FRAME_SIZE;
      y += LACE_FRAME_SIZE;
   }
   OPUS_COPY(st->history, x - LACE_AF1_KERNEL_SIZE, LACE_AF1_KERNEL_SIZE);
}

/* The pre-emphasis and the three filter stages of a frame. */
static void lace_filters_neon(LACE *hLACE, LACEState *state, float *y, const opus_int16 *x, const float *features, const int *periods, int arch)
{
   const LACELayers *l = &hLACE->layers;
   const LinearLayer *const gl[5] = {&l->lace_cf1_gain, &l->lace_cf1_global_gain, &l->lace_cf2_gain, &l->lace_cf2_global_gain, &l->lace_af1_gain};
   float x1[LACE_HISTORY + 4*LACE_FRAME_SIZE], x2[LACE_HISTORY + 4*LACE_FRAME_SIZE], x3[LACE_AF1_KERNEL_SIZE + 4*LACE_FRAME_SIZE], g[5][4];
   const LinearLayer *const kl[3] = {&l->lace_cf1_kernel, &l->lace_cf2_kernel, &l->lace_af1_kernel};
   float kernels[3][4*16];
   float *const kp[3] = {kernels[0], kernels[1], kernels[2]};
   celt_assert(ADACOMB_MAX_KERNEL_SIZE == 16 && LACE_FRAME_SIZE == 80 && LACE_OVERLAP_SIZE == 40 && LACE_CF1_KERNEL_SIZE == 16 && LACE_CF2_KERNEL_SIZE == 16 && LACE_AF1_KERNEL_SIZE == 16
      && LACE_CF2_LEFT_PADDING == LACE_CF1_LEFT_PADDING && LACE_AF1_LEFT_PADDING == 15 && LACE_AF1_SHAPE_GAIN == 1);
   lace_gains_neon(g, gl, 5, features);
   lace_relu_gain(g[0], LACE_CF1_LOG_GAIN_LIMIT);
   lace_tanh_gain(g[1], LACE_CF1_FILTER_GAIN_A, LACE_CF1_FILTER_GAIN_B);
   lace_relu_gain(g[2], LACE_CF2_LOG_GAIN_LIMIT);
   lace_tanh_gain(g[3], LACE_CF2_FILTER_GAIN_A, LACE_CF2_FILTER_GAIN_B);
   lace_tanh_gain(g[4], LACE_AF1_FILTER_GAIN_A, LACE_AF1_FILTER_GAIN_B);
   osce_linear4_int8(kl, kp, 3, features, arch);
   lace_scale_kernels(kernels[0], g[0]);
   lace_scale_kernels(kernels[1], g[2]);
   lace_scale_kernels(kernels[2], g[4]);
   osce_preemph_s16_neon(x1 + LACE_HISTORY, x, &state->preemph_mem);
   lace_comb_neon(&state->cf1_state, x2 + LACE_HISTORY, x1 + LACE_HISTORY, kernels[0], g[1], periods, hLACE->window);
   lace_comb_neon(&state->cf2_state, x3 + LACE_AF1_KERNEL_SIZE, x2 + LACE_HISTORY, kernels[1], g[3], periods, hLACE->window);
   lace_conv_neon(&state->af1_state, y, x3 + LACE_AF1_KERNEL_SIZE, kernels[2], hLACE->window);
}

#endif

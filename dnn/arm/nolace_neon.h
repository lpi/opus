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

/* AArch64 NEON for the filters of nolace_process_20ms_frame, with exactly the output of adacomb_process_frame,
 * adaconv_process_frame and adashape_process_frame run subframe by subframe.
 *
 * As in lace_neon.h: a channel is one buffer that holds its history and the whole frame, and the layers of a stage run on the four
 * subframes at once. That works for the shaping too: its input is the output of the stage before. gcc only, for the reason given there.
 */
#ifndef NOLACE_NEON_H
#define NOLACE_NEON_H

#include "arm/lace_neon.h"
#include "arm/log2_approx_neon.h"
#include "arm/osce_fnet_neon.h"

#define NOLACE_TAPS 16
#define NOLACE_TENV (NOLACE_FRAME_SIZE / NOLACE_TDSHAPE1_AVG_POOL_K)

/* compute_linear for float layers with one or two outputs in all, on the four subframes of x: g[output][subframe]. One layer with
 * one or two outputs, or two layers with one. */
static void nolace_gains_neon(float g[2][4], const LinearLayer *l, const LinearLayer *l2, const float *x)
{
   const int two = l->nb_outputs == 2;
   float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
   int j;
   celt_assert(l->nb_inputs == NOLACE_COND_DIM && (two || l->nb_outputs == 1) && l->float_weights != NULL && l->bias != NULL && l->diag == NULL);
   celt_assert(l2 == NULL || (!two && l2->nb_inputs == NOLACE_COND_DIM && l2->nb_outputs == 1 && l2->float_weights != NULL && l2->bias != NULL && l2->diag == NULL));
   for (j = 0; j < NOLACE_COND_DIM; j += 4)
   {
      float32x4_t v[4], w0, w1;
      v[0] = vld1q_f32(x + j);
      v[1] = vld1q_f32(x + NOLACE_COND_DIM + j);
      v[2] = vld1q_f32(x + 2*NOLACE_COND_DIM + j);
      v[3] = vld1q_f32(x + 3*NOLACE_COND_DIM + j);
      osce_transpose4(v);
      if (two)
      {
         const float32x4x2_t w = vld2q_f32(l->float_weights + 2*j);
         w0 = w.val[0];
         w1 = w.val[1];
      }
      else
      {
         w0 = vld1q_f32(l->float_weights + j);
         w1 = l2 == NULL ? w0 : vld1q_f32(l2->float_weights + j);
      }
      s0 = XCORR_MADD(s0, v[0], w0, 0);
      s1 = XCORR_MADD(s1, v[0], w1, 0);
      s0 = XCORR_MADD(s0, v[1], w0, 1);
      s1 = XCORR_MADD(s1, v[1], w1, 1);
      s0 = XCORR_MADD(s0, v[2], w0, 2);
      s1 = XCORR_MADD(s1, v[2], w1, 2);
      s0 = XCORR_MADD(s0, v[3], w0, 3);
      s1 = XCORR_MADD(s1, v[3], w1, 3);
   }
   vst1q_f32(g[0], vaddq_f32(s0, vdupq_n_f32(l->bias[0])));
   vst1q_f32(g[1], vaddq_f32(s1, vdupq_n_f32(two ? l->bias[1] : l2 == NULL ? 0 : l2->bias[0])));
}

/* scale_kernel for one output channel, on the kernels of the four subframes: kernel, kernel + stride, .. of n taps. */
static void nolace_scale_kernels(float *kernel, int stride, int n, const float *gain)
{
   float32x4_t s = vdupq_n_f32(0), g;
   float64x2_t lo, hi;
   int i, q;
   for (i = 0; i < n; i += 4)
   {
      float32x4_t a[4];
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++) a[q] = vld1q_f32(kernel + q*stride + i);
      osce_transpose4(a);
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++) s = LACE_MLA(s, a[q], a[q]);
   }
   /* as in lace_scale_kernels */
   lo = vdivq_f64(vdupq_n_f64(1), vaddq_f64(vdupq_n_f64(1e-6f), vsqrtq_f64(vcvt_f64_f32(vget_low_f32(s)))));
   hi = vdivq_f64(vdupq_n_f64(1), vaddq_f64(vdupq_n_f64(1e-6f), vsqrtq_f64(vcvt_high_f64_f32(s))));
   g = vmulq_f32(vcvt_high_f32_f64(vcvt_f32_f64(lo), hi), vld1q_f32(gain));
#define SCALE(q) for (i = 0; i < n; i += 4) vst1q_f32(kernel + q*stride + i, vmulq_laneq_f32(vld1q_f32(kernel + q*stride + i), g, q));
   SCALE(0) SCALE(1) SCALE(2) SCALE(3)
#undef SCALE
}

/* The features of the four subframes as the layers of a stage see them, all int8 but the gains */
typedef struct {
   float *in, *next;   /* the last subframe before the frame, then the frame's; room for the next stage's */
   opus_int8 v[8*NOLACE_COND_DIM];
} NolaceFeatures;

/* adacomb_process_frame for the four subframes; x has LACE_HISTORY samples before it (filled in by lace_comb_neon). */
static void nolace_comb_neon(AdaCombState *st, const LinearLayer *kernel_layer, const LinearLayer *gain_layer, const LinearLayer *global_gain_layer,
   float *y, float *x, const NolaceFeatures *f, const int *periods, const float *window, int arch)
{
   const float *const features = f->in + NOLACE_COND_DIM;
   float kernel[4*NOLACE_TAPS], g[2][4];
   nolace_gains_neon(g, gain_layer, global_gain_layer, features);
   lace_relu_gain(g[0], NOLACE_CF1_LOG_GAIN_LIMIT);
   lace_tanh_gain(g[1], NOLACE_CF1_FILTER_GAIN_A, NOLACE_CF1_FILTER_GAIN_B);
   osce_linear4_quantized(kernel_layer, kernel, f->v + 4*NOLACE_COND_DIM, features, NOLACE_COND_DIM, 0, arch);
   lace_scale_kernels(kernel, g[0]);
   lace_comb_neon(st, y, x, kernel, g[1], periods, window);
}

/* adaconv_process_frame for the four subframes: from the channels x[0 .. in-1], with 16 samples before them (filled in here), to y[0 .. out-1]. */
static void nolace_conv_neon(AdaConvState *st, const LinearLayer *kernel_layer, const LinearLayer *gain_layer, int in, int out,
   float *const *y, float *const *x, const NolaceFeatures *f, const float *window, int arch)
{
   const int N = in*out*NOLACE_TAPS;
   const float *const features = f->in + NOLACE_COND_DIM;
   float kernels[4*4*NOLACE_TAPS], g[2][4];
   const float *last = st->last_kernel, *kernel = kernels;
   int q, i, c, o;
   celt_assert(in <= 2 && out <= 2 && kernel_layer->nb_inputs == NOLACE_COND_DIM && kernel_layer->nb_outputs == N && gain_layer->nb_outputs == out);
   nolace_gains_neon(g, gain_layer, NULL, features);
   osce_linear4_quantized(kernel_layer, kernels, f->v + 4*NOLACE_COND_DIM, features, NOLACE_COND_DIM, 0, arch);
   for (o = 0; o < out; o++)
   {
      lace_tanh_gain(g[o], NOLACE_AF1_FILTER_GAIN_A, NOLACE_AF1_FILTER_GAIN_B);
      nolace_scale_kernels(kernels + o*in*NOLACE_TAPS, N, in*NOLACE_TAPS, g[o]);
   }
   for (c = 0; c < in; c++) OPUS_COPY(x[c] - NOLACE_TAPS, st->history + c*NOLACE_TAPS, NOLACE_TAPS);
   for (q = 0; q < 4; q++)
   {
      for (o = 0; o < out; o++)
      {
         float *const yo = y[o] + q*NOLACE_FRAME_SIZE;
         float32x4_t s[10], t[10];
         for (i = 0; i < 10; i++) s[i] = t[i] = vdupq_n_f32(0);
         for (c = 0; c < in; c++)
         {
            const float *const xc = x[c] + q*NOLACE_FRAME_SIZE - NOLACE_AF1_LEFT_PADDING;
            const int k = (o*in + c)*NOLACE_TAPS;
            float32x4_t a[10], b[10];
            lace_xcorr40_neon(a, last + k, xc);
            lace_xcorr40_neon(b, kernel + k, xc);
            for (i = 0; i < 10; i++)
            {
               const float32x4_t w = vld1q_f32(window + 4*i);
               s[i] = LACE_MLA(LACE_MLA(s[i], w, a[i]), vsubq_f32(vdupq_n_f32(1.f), w), b[i]);
            }
            lace_xcorr40_neon(b, kernel + k, xc + 40);
            for (i = 0; i < 10; i++) t[i] = vaddq_f32(t[i], b[i]);
         }
         for (i = 0; i < 10; i++) vst1q_f32(yo + 4*i, s[i]);
         for (i = 0; i < 10; i++) vst1q_f32(yo + 40 + 4*i, t[i]);
      }
      last = kernel;
      kernel += N;
   }
   OPUS_COPY(st->last_kernel, last, N);
   for (c = 0; c < in; c++) OPUS_COPY(st->history + c*NOLACE_TAPS, x[c] + 4*NOLACE_FRAME_SIZE - NOLACE_TAPS, NOLACE_TAPS);
}

/* compute_linear for a float layer with 80 outputs on four inputs: x[q*stride ..] to out[q*80 ..]. The sums as in sgemv16x1(). What follows
 * is done as soon as 16 outputs are ready: with last, exp and the product with out, and *last becomes the last value before the exp;
 * without, the sum with out and a leaky ReLU. */
static OPUS_INLINE void nolace_linear4_neon(const LinearLayer *layer, float *out, const float *in, int stride, float *last)
{
   const int M = layer->nb_inputs, N = layer->nb_outputs;
   float x[4*2*NOLACE_FRAME_SIZE];
   int i, j, q, r;
   celt_assert(M <= 2*NOLACE_FRAME_SIZE && (N & 15) == 0 && layer->float_weights != NULL && layer->weights_idx == NULL && layer->bias != NULL && layer->diag == NULL);
   osce_interleave4(x, in, stride, M);
   for (i = 0; i < N; i += 16)
   {
      const float *w = layer->float_weights + i;
      float32x4_t s[4][4];
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++)
         _Pragma("GCC unroll 4")
         for (r = 0; r < 4; r++) s[q][r] = vdupq_n_f32(0);
      for (j = 0; j < M; j++, w += N)
      {
         const float32x4_t v = vld1q_f32(x + 4*j);
         _Pragma("GCC unroll 4")
         for (r = 0; r < 4; r++)
         {
            const float32x4_t a = vld1q_f32(w + 4*r);
            s[0][r] = XCORR_MADD(s[0][r], a, v, 0);
            s[1][r] = XCORR_MADD(s[1][r], a, v, 1);
            s[2][r] = XCORR_MADD(s[2][r], a, v, 2);
            s[3][r] = XCORR_MADD(s[3][r], a, v, 3);
         }
      }
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++)
         _Pragma("GCC unroll 4")
         for (r = 0; r < 4; r++)
         {
            float *const o = out + q*N + i + 4*r;
            float32x4_t v = vaddq_f32(s[q][r], vld1q_f32(layer->bias + i + 4*r));
            if (last != NULL)
            {
               if (i == N - 16 && q == 3 && r == 3) *last = vgetq_lane_f32(v, 3);
               v = vmulq_f32(exp4_approx(v), vld1q_f32(o));
            }
            else
            {
               /* its product is in double */
               const float64x2_t c = vdupq_n_f64(0.2);
               v = vaddq_f32(vld1q_f32(o), v);
               v = vbslq_f32(vcgeq_f32(v, vdupq_n_f32(0)), v,
                  vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(c, vcvt_f64_f32(vget_low_f32(v)))), vmulq_f64(c, vcvt_high_f64_f32(v))));
            }
            vst1q_f32(o, v);
         }
   }
}

/* adashape_process_frame for the four subframes, x in place. Its memory of the features is the same as that of the layer after the
 * stage (both start at 0 and take the features of every frame), so f has it. */
static void nolace_shape_neon(AdaShapeState *st, const LinearLayer *alpha1f, const LinearLayer *alpha1t, const LinearLayer *alpha2,
   float *x, const NolaceFeatures *f, int arch)
{
   const int T = NOLACE_TENV + 1, F = NOLACE_FRAME_SIZE;
   float tenv[5*(NOLACE_TENV + 1)], hidden[5*NOLACE_FRAME_SIZE];
   float32x4_t mean = vdupq_n_f32(0);
   int i, q;
   celt_assert(alpha1f->nb_inputs == 2*NOLACE_COND_DIM && alpha1f->nb_outputs == F && alpha1t->nb_inputs == 2*T && alpha1t->nb_outputs == F
      && alpha2->nb_inputs == 2*F && alpha2->nb_outputs == F);
   /* temporal envelope */
   OPUS_COPY(tenv, st->conv_alpha1t_state, T);
   for (i = 0; i < NOLACE_TENV; i += 4)
   {
      float32x4_t e[4];
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++)
      {
         const float32x4x4_t v = vld4q_f32(x + q*F + 4*i);
         const float32x4_t s = vaddq_f32(vaddq_f32(vaddq_f32(vabsq_f32(v.val[0]), vabsq_f32(v.val[1])), vabsq_f32(v.val[2])), vabsq_f32(v.val[3]));
         e[q] = LACE_MLA(vdupq_n_f32(1.52587890625e-05f), s, vdupq_n_f32(.25f));
      }
      /* celt_log: a rounded log2 times ln 2 */
#ifdef FLOAT_APPROX
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++) e[q] = log2_approx_neon(e[q]);
#else
      osce_log8_ps(&e[0], &e[1], 1.442695040888963387);
      osce_log8_ps(&e[2], &e[3], 1.442695040888963387);
#endif
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++)
      {
         e[q] = vmulq_n_f32(e[q], 0.6931471805599453f);
         vst1q_f32(tenv + (q + 1)*T + i, e[q]);
      }
      osce_transpose4(e);
      _Pragma("GCC unroll 4")
      for (q = 0; q < 4; q++) mean = vaddq_f32(mean, e[q]);
   }
   mean = vdivq_f32(mean, vdupq_n_f32(NOLACE_TENV));
#define MEAN(q) \
   for (i = 0; i < NOLACE_TENV; i += 4) vst1q_f32(tenv + (q + 1)*T + i, vsubq_f32(vld1q_f32(tenv + (q + 1)*T + i), vdupq_laneq_f32(mean, q))); \
   vst1q_lane_f32(tenv + (q + 1)*T + NOLACE_TENV, mean, q);
   MEAN(0) MEAN(1) MEAN(2) MEAN(3)
#undef MEAN
   OPUS_COPY(st->conv_alpha1t_state, tenv + 4*T, T);
   /* temporal weights */
   OPUS_COPY(st->conv_alpha1f_state, f->in + 4*NOLACE_COND_DIM, NOLACE_COND_DIM);
   osce_linear4_quantized(alpha1f, hidden + F, f->v, f->in, NOLACE_COND_DIM, 0, arch);
   nolace_linear4_neon(alpha1t, hidden + F, tenv, T, NULL);
   OPUS_COPY(hidden, st->conv_alpha2_state, F);
   OPUS_COPY(st->conv_alpha2_state, hidden + 4*F, F);
   /* interpolate_k is 1: the interpolation takes the new value */
   nolace_linear4_neon(alpha2, x, hidden, F, st->interpolate_state);
}

/* The layer after a stage: the features for the next one */
static void nolace_next_features(NolaceFeatures *f, const LinearLayer *layer, float *mem, int arch)
{
   float *const in = f->next;
   osce_fnet_conv4(layer, in + NOLACE_COND_DIM, f->v, f->in, NOLACE_COND_DIM, arch);
   f->next = f->in;
   f->in = in;
   osce_fnet_steps(f->v, in, mem, NOLACE_COND_DIM);
}

/* The pre-emphasis and the filter stages of a frame. features: 10*NOLACE_COND_DIM, the frame's from NOLACE_COND_DIM on, the rest is work space. */
static void nolace_filters_neon(NoLACE *hNoLACE, NoLACEState *state, float *y, const opus_int16 *x, float *features, const int *periods, int arch)
{
   const NOLACELayers *const l = &hNoLACE->layers;
   const float *const window = hNoLACE->window;
   float x1[LACE_HISTORY + 4*NOLACE_FRAME_SIZE], x2[LACE_HISTORY + 4*NOLACE_FRAME_SIZE], b1[2][NOLACE_TAPS + 4*NOLACE_FRAME_SIZE], b2[2][NOLACE_TAPS + 4*NOLACE_FRAME_SIZE];
   NolaceFeatures f;
   float *const p1[2] = {b1[0] + NOLACE_TAPS, b1[1] + NOLACE_TAPS}, *const p2[2] = {b2[0] + NOLACE_TAPS, b2[1] + NOLACE_TAPS};
   celt_assert(NOLACE_FRAME_SIZE == LACE_FRAME_SIZE && NOLACE_OVERLAP_SIZE == 40 && NOLACE_CF1_KERNEL_SIZE == NOLACE_TAPS && NOLACE_CF2_KERNEL_SIZE == NOLACE_TAPS
      && NOLACE_CF1_LEFT_PADDING == LACE_CF1_LEFT_PADDING && NOLACE_CF2_LEFT_PADDING == LACE_CF1_LEFT_PADDING);
   celt_assert(NOLACE_CF1_FILTER_GAIN_A == NOLACE_CF2_FILTER_GAIN_A && NOLACE_CF1_FILTER_GAIN_B == NOLACE_CF2_FILTER_GAIN_B && NOLACE_CF1_LOG_GAIN_LIMIT == NOLACE_CF2_LOG_GAIN_LIMIT);
#define SAME(n) (NOLACE_AF##n##_KERNEL_SIZE == NOLACE_TAPS && NOLACE_AF##n##_LEFT_PADDING == NOLACE_TAPS - 1 && NOLACE_AF##n##_SHAPE_GAIN == 1 \
      && NOLACE_AF##n##_FILTER_GAIN_A == NOLACE_AF1_FILTER_GAIN_A && NOLACE_AF##n##_FILTER_GAIN_B == NOLACE_AF1_FILTER_GAIN_B)
   celt_assert(SAME(1) && SAME(2) && SAME(3) && SAME(4));
#undef SAME
   celt_assert(NOLACE_TDSHAPE1_AVG_POOL_K == 4 && NOLACE_TDSHAPE2_AVG_POOL_K == 4 && NOLACE_TDSHAPE3_AVG_POOL_K == 4);
   osce_preemph_s16_neon(x1 + LACE_HISTORY, x, &state->preemph_mem);
   f.in = features;
   f.next = features + 5*NOLACE_COND_DIM;
   osce_fnet_steps(f.v, f.in, state->post_cf1_state, NOLACE_COND_DIM);
   nolace_comb_neon(&state->cf1_state, &l->nolace_cf1_kernel, &l->nolace_cf1_gain, &l->nolace_cf1_global_gain, x2 + LACE_HISTORY, x1 + LACE_HISTORY, &f, periods, window, arch);
   nolace_next_features(&f, &l->nolace_post_cf1, state->post_cf2_state, arch);
   nolace_comb_neon(&state->cf2_state, &l->nolace_cf2_kernel, &l->nolace_cf2_gain, &l->nolace_cf2_global_gain, p1[0], x2 + LACE_HISTORY, &f, periods, window, arch);
   nolace_next_features(&f, &l->nolace_post_cf2, state->post_af1_state, arch);
   nolace_conv_neon(&state->af1_state, &l->nolace_af1_kernel, &l->nolace_af1_gain, 1, 2, p2, p1, &f, window, arch);
   nolace_next_features(&f, &l->nolace_post_af1, state->post_af2_state, arch);
   nolace_shape_neon(&state->tdshape1_state, &l->nolace_tdshape1_alpha1_f, &l->nolace_tdshape1_alpha1_t, &l->nolace_tdshape1_alpha2, p2[1], &f, arch);
   nolace_conv_neon(&state->af2_state, &l->nolace_af2_kernel, &l->nolace_af2_gain, 2, 2, p1, p2, &f, window, arch);
   nolace_next_features(&f, &l->nolace_post_af2, state->post_af3_state, arch);
   nolace_shape_neon(&state->tdshape2_state, &l->nolace_tdshape2_alpha1_f, &l->nolace_tdshape2_alpha1_t, &l->nolace_tdshape2_alpha2, p1[1], &f, arch);
   nolace_conv_neon(&state->af3_state, &l->nolace_af3_kernel, &l->nolace_af3_gain, 2, 2, p2, p1, &f, window, arch);
   nolace_next_features(&f, &l->nolace_post_af3, state->tdshape3_state.conv_alpha1f_state, arch);
   nolace_shape_neon(&state->tdshape3_state, &l->nolace_tdshape3_alpha1_f, &l->nolace_tdshape3_alpha1_t, &l->nolace_tdshape3_alpha2, p2[1], &f, arch);
   nolace_conv_neon(&state->af4_state, &l->nolace_af4_kernel, &l->nolace_af4_gain, 2, 1, &y, p2, &f, window, arch);
}

#endif

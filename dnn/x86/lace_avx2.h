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

/* AVX2 for the filters of lace_process_20ms_frame, with exactly the output of adacomb_process_frame and
 * adaconv_process_frame run subframe by subframe. After dnn/arm/lace_neon.h.
 *
 * Each filter runs over one buffer that holds its history and the whole frame, so the history is copied once per frame instead of
 * twice per subframe, and nothing is cleared first. The gains and kernels come from small layers whose sums have to run in order; the
 * four subframes, and the five gain layers, run side by side.
 */
#ifndef LACE_AVX2_H
#define LACE_AVX2_H

#include <math.h>
#include <string.h>
#include "vec_avx.h"
#include "osce_math_avx2.h"

#define LACE_SET(x) _mm256_set1_ps(x)
/* a + b * c, the product rounded first */
#define LACE_MLA(a, b, c) _mm256_add_ps(a, _mm256_mul_ps(b, c))
#define LACE_HISTORY (ADACOMB_MAX_KERNEL_SIZE + ADACOMB_MAX_LAG)

/* compute_linear for five layers with 128 float inputs and one output, on the four subframes of x: out[layer][subframe] */
static void lace_gains_avx2(float out[5][4], const LinearLayer *const *layer, const float *x)
{
   __m256 s0 = _mm256_setzero_ps(), s1 = s0;
   __m128 s2 = _mm_setzero_ps();
   const float *w[5];
   int j, k;
   for (k = 0; k < 5; k++)
   {
      celt_assert(layer[k]->nb_inputs == LACE_COND_DIM && layer[k]->nb_outputs == 1 && layer[k]->float_weights != NULL && layer[k]->weights_idx == NULL && layer[k]->bias != NULL && layer[k]->diag == NULL);
      w[k] = layer[k]->float_weights;
   }
   for (j = 0; j < LACE_COND_DIM; j += 4)
   {
      __m128 a = _mm_loadu_ps(x + j), b = _mm_loadu_ps(x + LACE_COND_DIM + j), c = _mm_loadu_ps(x + 2*LACE_COND_DIM + j), d = _mm_loadu_ps(x + 3*LACE_COND_DIM + j);
      const __m256 w0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(w[0] + j)), _mm_loadu_ps(w[1] + j), 1);
      const __m256 w1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(w[2] + j)), _mm_loadu_ps(w[3] + j), 1);
      const __m128 w2 = _mm_loadu_ps(w[4] + j);
      _MM_TRANSPOSE4_PS(a, b, c, d);
#define STEP(v, l) do { \
         const __m256 u_ = _mm256_insertf128_ps(_mm256_castps128_ps256(v), v, 1); \
         s0 = LACE_MLA(s0, _mm256_permute_ps(w0, 0x55*l), u_); \
         s1 = LACE_MLA(s1, _mm256_permute_ps(w1, 0x55*l), u_); \
         s2 = _mm_add_ps(s2, _mm_mul_ps(_mm_permute_ps(w2, 0x55*l), v)); } while (0)
      STEP(a, 0); STEP(b, 1); STEP(c, 2); STEP(d, 3);
#undef STEP
   }
   _mm_storeu_ps(out[0], _mm_add_ps(_mm256_castps256_ps128(s0), _mm_set1_ps(layer[0]->bias[0])));
   _mm_storeu_ps(out[1], _mm_add_ps(_mm256_extractf128_ps(s0, 1), _mm_set1_ps(layer[1]->bias[0])));
   _mm_storeu_ps(out[2], _mm_add_ps(_mm256_castps256_ps128(s1), _mm_set1_ps(layer[2]->bias[0])));
   _mm_storeu_ps(out[3], _mm_add_ps(_mm256_extractf128_ps(s1, 1), _mm_set1_ps(layer[3]->bias[0])));
   _mm_storeu_ps(out[4], _mm_add_ps(s2, _mm_set1_ps(layer[4]->bias[0])));
}

/* compute_linear for a layer with 128 float inputs and 16 outputs, on the four subframes of x */
static void lace_kernels_avx2(float *out, const LinearLayer *layer, const float *x, int arch)
{
   int j, q;
   celt_assert(layer->nb_inputs == LACE_COND_DIM && layer->nb_outputs == 16);
   if (layer->float_weights != NULL && layer->weights_idx == NULL && layer->bias != NULL && layer->diag == NULL)
   {
      const float *w = layer->float_weights;
      __m256 s[8];
      for (q = 0; q < 8; q++) s[q] = _mm256_setzero_ps();
      for (j = 0; j < LACE_COND_DIM; j++, w += 16)
      {
         const __m256 a = _mm256_loadu_ps(w), b = _mm256_loadu_ps(w + 8);
         __m256 v;
#define STEP(q) \
         v = _mm256_broadcast_ss(x + (q)*LACE_COND_DIM + j); \
         s[2*(q)] = LACE_MLA(s[2*(q)], a, v); \
         s[2*(q) + 1] = LACE_MLA(s[2*(q) + 1], b, v)
         STEP(0); STEP(1); STEP(2); STEP(3);
#undef STEP
      }
      for (q = 0; q < 8; q++) _mm256_storeu_ps(out + 8*q, _mm256_add_ps(s[q], _mm256_loadu_ps(layer->bias + 8*(q & 1))));
   }
   else for (q = 0; q < 4; q++) compute_linear(layer, out + 16*q, x + q*LACE_COND_DIM, arch);
}

/* exp(a * tanh(g) + b), of the first four */
static OPUS_INLINE __m256 lace_tanh_gain(__m256 g, float a, float b)
{
   return LACE_MLA(LACE_SET(b), LACE_SET(a), tanh8_approx(g));
}
/* two sets of four gains, in place */
static OPUS_INLINE void lace_exp2(float *g, float *h, __m256 x)
{
   x = osce_exp_ps(x, 1);
   _mm_storeu_ps(g, _mm256_castps256_ps128(x));
   _mm_storeu_ps(h, _mm256_extractf128_ps(x, 1));
}
static OPUS_INLINE __m256 lace_ld2(const float *g, const float *h) { return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(g)), _mm_loadu_ps(h), 1); }

/* scale_kernel for one channel of 16 taps */
static OPUS_INLINE void lace_scale_kernel(float *kernel, float gain)
{
   float norm = 0;
   __m256 g;
   int i;
   for (i = 0; i < 16; i++) norm += kernel[i] * kernel[i];
   norm = 1.f / (1e-6f + sqrt(norm));
   g = LACE_SET(norm * gain);
   _mm256_storeu_ps(kernel, _mm256_mul_ps(_mm256_loadu_ps(kernel), g));
   _mm256_storeu_ps(kernel + 8, _mm256_mul_ps(_mm256_loadu_ps(kernel + 8), g));
}

/* celt_pitch_xcorr for 16 taps and 40 lags, twice: every lag adds its products in the order of the taps */
static OPUS_INLINE void lace_xcorr2_avx2(__m256 *a, const float *ka, const float *ya, __m256 *b, const float *kb, const float *yb)
{
   __m256 a0, a1, a2, a3, a4, b0, b1, b2, b3, b4;
   int j;
   a0 = a1 = a2 = a3 = a4 = b0 = b1 = b2 = b3 = b4 = _mm256_setzero_ps();
   for (j = 0; j < 16; j++)
   {
      const __m256 u = _mm256_broadcast_ss(ka + j), v = _mm256_broadcast_ss(kb + j);
#define ADD(i) a##i = LACE_MLA(a##i, u, _mm256_loadu_ps(ya + j + 8*i)); b##i = LACE_MLA(b##i, v, _mm256_loadu_ps(yb + j + 8*i))
      ADD(0); ADD(1); ADD(2); ADD(3); ADD(4);
#undef ADD
   }
   a[0] = a0; a[1] = a1; a[2] = a2; a[3] = a3; a[4] = a4;
   b[0] = b0; b[1] = b1; b[2] = b2; b[3] = b3; b[4] = b4;
}

static OPUS_INLINE void lace_xcorr1_avx2(__m256 *a, const float *ka, const float *ya)
{
   __m256 a0, a1, a2, a3, a4;
   int j;
   a0 = a1 = a2 = a3 = a4 = _mm256_setzero_ps();
   for (j = 0; j < 16; j++)
   {
      const __m256 u = _mm256_broadcast_ss(ka + j);
#define ADD(i) a##i = LACE_MLA(a##i, u, _mm256_loadu_ps(ya + j + 8*i))
      ADD(0); ADD(1); ADD(2); ADD(3); ADD(4);
#undef ADD
   }
   a[0] = a0; a[1] = a1; a[2] = a2; a[3] = a3; a[4] = a4;
}

/* adacomb_process_frame for the four subframes: x is the input with LACE_HISTORY samples before it (filled in here), y the output.
 * g, gg: gain and global gain. */
static void lace_comb_avx2(AdaCombState *st, float *y, float *x, const float *features, const LinearLayer *kernel_layer, const float *g, const float *gg,
   const int *periods, const float *window, int arch)
{
   float kernels[4*16];
   int q, i;
   OPUS_COPY(x - LACE_HISTORY, st->history, LACE_HISTORY);
   lace_kernels_avx2(kernels, kernel_layer, features, arch);
   for (q = 0; q < 4; q++)
   {
      float *kernel = kernels + 16*q;
      __m256 a[5], b[5], c[5];
      const float last_gain = st->last_global_gain, global_gain = gg[q];
      const __m256 g0 = LACE_SET(last_gain), g1 = LACE_SET(global_gain);
      const float *p = x - LACE_CF1_LEFT_PADDING - periods[q];
      lace_scale_kernel(kernel, g[q]);
      lace_xcorr2_avx2(b, kernel, p, c, kernel, p + 40);
      lace_xcorr1_avx2(a, st->last_kernel, x - LACE_CF1_LEFT_PADDING - st->last_pitch_lag);
      for (i = 0; i < 5; i++)
      {
         const __m256 w = _mm256_loadu_ps(window + 8*i), v = _mm256_mul_ps(_mm256_sub_ps(LACE_SET(1.f), w), g1), u = _mm256_mul_ps(g0, w);
         const __m256 s = _mm256_add_ps(_mm256_mul_ps(u, a[i]), _mm256_mul_ps(v, b[i]));
         _mm256_storeu_ps(y + 8*i, LACE_MLA(s, _mm256_add_ps(u, v), _mm256_loadu_ps(x + 8*i)));
      }
      for (i = 0; i < 5; i++) _mm256_storeu_ps(y + 40 + 8*i, _mm256_mul_ps(g1, _mm256_add_ps(c[i], _mm256_loadu_ps(x + 40 + 8*i))));
      OPUS_COPY(st->last_kernel, kernel, ADACOMB_MAX_KERNEL_SIZE);
      st->last_pitch_lag = periods[q];
      st->last_global_gain = global_gain;
      x += LACE_FRAME_SIZE;
      y += LACE_FRAME_SIZE;
   }
   OPUS_COPY(st->history, x - LACE_HISTORY, LACE_HISTORY);
}

/* adaconv_process_frame, one channel, for the four subframes: x is the input with 16 samples before it (filled in here) */
static void lace_conv_avx2(AdaConvState *st, float *y, float *x, const float *features, const LinearLayer *kernel_layer, const float *g,
   const float *window, int arch)
{
   const __m256 zero = _mm256_setzero_ps();
   float kernels[4*16];
   int q, i;
   OPUS_COPY(x - LACE_AF1_KERNEL_SIZE, st->history, LACE_AF1_KERNEL_SIZE);
   lace_kernels_avx2(kernels, kernel_layer, features, arch);
   for (q = 0; q < 4; q++)
   {
      float *kernel = kernels + 16*q;
      __m256 a[5], b[5], c[5];
      lace_scale_kernel(kernel, g[q]);
      lace_xcorr2_avx2(b, kernel, x - LACE_AF1_LEFT_PADDING, c, kernel, x + 40 - LACE_AF1_LEFT_PADDING);
      lace_xcorr1_avx2(a, st->last_kernel, x - LACE_AF1_LEFT_PADDING);
      for (i = 0; i < 5; i++)
      {
         const __m256 w = _mm256_loadu_ps(window + 8*i);
         _mm256_storeu_ps(y + 8*i, LACE_MLA(LACE_MLA(zero, w, a[i]), _mm256_sub_ps(LACE_SET(1.f), w), b[i]));
      }
      for (i = 0; i < 5; i++) _mm256_storeu_ps(y + 40 + 8*i, _mm256_add_ps(zero, c[i]));
      OPUS_COPY(st->last_kernel, kernel, LACE_AF1_KERNEL_SIZE);
      x += LACE_FRAME_SIZE;
      y += LACE_FRAME_SIZE;
   }
   OPUS_COPY(st->history, x - LACE_AF1_KERNEL_SIZE, LACE_AF1_KERNEL_SIZE);
}

/* The three filter stages of a frame, y in place */
static void lace_filters_avx2(LACE *hLACE, LACEState *state, float *y, const float *features, const int *periods, int arch)
{
   const LACELayers *l = &hLACE->layers;
   const LinearLayer *const gl[5] = {&l->lace_cf1_gain, &l->lace_cf1_global_gain, &l->lace_cf2_gain, &l->lace_cf2_global_gain, &l->lace_af1_gain};
   float x1[LACE_HISTORY + 4*LACE_FRAME_SIZE], x2[LACE_HISTORY + 4*LACE_FRAME_SIZE], x3[LACE_AF1_KERNEL_SIZE + 4*LACE_FRAME_SIZE], g[5][4];
   const __m256 zero = _mm256_setzero_ps();
   __m256 r;
   celt_assert(LACE_FRAME_SIZE == 80 && LACE_OVERLAP_SIZE == 40 && LACE_CF1_KERNEL_SIZE == 16 && LACE_CF2_KERNEL_SIZE == 16 && LACE_AF1_KERNEL_SIZE == 16
      && LACE_CF2_LEFT_PADDING == LACE_CF1_LEFT_PADDING && LACE_AF1_LEFT_PADDING == 15 && LACE_AF1_SHAPE_GAIN == 1
      && LACE_CF1_FILTER_GAIN_A == LACE_CF2_FILTER_GAIN_A && LACE_CF1_FILTER_GAIN_B == LACE_CF2_FILTER_GAIN_B && LACE_CF1_LOG_GAIN_LIMIT == LACE_CF2_LOG_GAIN_LIMIT);
   lace_gains_avx2(g, gl, features);
   /* exp(limit - relu(g)), exp(a * tanh(g) + b) */
   r = lace_ld2(g[0], g[2]);
   lace_exp2(g[0], g[2], _mm256_sub_ps(LACE_SET(LACE_CF1_LOG_GAIN_LIMIT), _mm256_blendv_ps(r, zero, _mm256_cmp_ps(r, zero, _CMP_LT_OQ))));
   lace_exp2(g[1], g[3], lace_tanh_gain(lace_ld2(g[1], g[3]), LACE_CF1_FILTER_GAIN_A, LACE_CF1_FILTER_GAIN_B));
   {
      float t[4];
      lace_exp2(g[4], t, lace_tanh_gain(lace_ld2(g[4], g[4]), LACE_AF1_FILTER_GAIN_A, LACE_AF1_FILTER_GAIN_B));
   }
   OPUS_COPY(x1 + LACE_HISTORY, y, 4*LACE_FRAME_SIZE);
   lace_comb_avx2(&state->cf1_state, x2 + LACE_HISTORY, x1 + LACE_HISTORY, features, &l->lace_cf1_kernel, g[0], g[1], periods, hLACE->window, arch);
   lace_comb_avx2(&state->cf2_state, x3 + LACE_AF1_KERNEL_SIZE, x2 + LACE_HISTORY, features, &l->lace_cf2_kernel, g[2], g[3], periods, hLACE->window, arch);
   lace_conv_avx2(&state->af1_state, y, x3 + LACE_AF1_KERNEL_SIZE, features, &l->lace_af1_kernel, g[4], hLACE->window, arch);
}

/* the sines of compute_lace_numbits_embedding */
static OPUS_INLINE void lace_sin8_avx2(float *emb, float x, const float *scale)
{
   _mm256_storeu_ps(emb, osce_sin_ps(_mm256_sub_ps(_mm256_mul_ps(LACE_SET(x), _mm256_loadu_ps(scale)), LACE_SET(0.5f)), 1));
}

/* y[n] = x[n] - c * x[n-1] for 320 samples; *mem is x[-1] and becomes x[319] */
static void osce_preemph_avx2(float *y, const float *x, float *mem, float c)
{
   const __m256 k = LACE_SET(c), a = _mm256_loadu_ps(x);
   const __m256 b = _mm256_blend_ps(_mm256_permutevar8x32_ps(a, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6)), LACE_SET(*mem), 1);
   const float last = x[319];
   int n;
   _mm256_storeu_ps(y, _mm256_sub_ps(a, _mm256_mul_ps(k, b)));
   for (n = 8; n < 320; n += 8) _mm256_storeu_ps(y + n, _mm256_sub_ps(_mm256_loadu_ps(x + n), _mm256_mul_ps(k, _mm256_loadu_ps(x + n - 1))));
   *mem = last;
}

static OPUS_INLINE void osce_transpose8(__m256 *a)
{
   __m256 t[8], u[8];
   int i;
   for (i = 0; i < 4; i++) { t[2*i] = _mm256_unpacklo_ps(a[2*i], a[2*i + 1]); t[2*i + 1] = _mm256_unpackhi_ps(a[2*i], a[2*i + 1]); }
   for (i = 0; i < 8; i += 4)
   {
      u[i] = _mm256_shuffle_ps(t[i], t[i + 2], 0x44); u[i + 1] = _mm256_shuffle_ps(t[i], t[i + 2], 0xEE);
      u[i + 2] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0x44); u[i + 3] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0xEE);
   }
   for (i = 0; i < 4; i++) { a[i] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x20); a[i + 4] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x31); }
}

/* y[n] = x[n] + 0.85 * y[n-1] for 320 samples; *mem is y[-1] and becomes y[319]. y and x must not overlap.
 *
 * One sample waits for the one before, so 8 pieces of 40 samples run side by side. A piece starts 24 samples early from an estimate of y
 * there. The filter forgets: after those 24 samples the value is nearly always the true one, to the bit. Each piece is compared with the
 * end of the piece before it, and if the bits differ it is done again from there. So by induction every piece starts from the C's value
 * and has the C's output. */
static void osce_deemph_avx2(float *y, const float *x, float *mem)
{
   const __m256 c = LACE_SET(0.85f), c8 = LACE_SET(0.27249053f);   /* 0.85^8 */
   const __m256 w = _mm256_setr_ps(0.32057709f, 0.37714952f, 0.44370531f, 0.52200625f, 0.614125f, 0.7225f, 0.85f, 1.f);
   float start[8], t = *mem;
   __m256 a[8], s;
   int n, q;
   /* estimates of y[40q - 25]; these sums need not be exact */
   for (n = 0; n < 15; n++) t = x[n] + 0.85f * t;
   start[0] = 0;
   start[1] = t;
   for (q = 2; q < 8; q++)
   {
      const float *p = x + 40*q - 64;
      __m256 d = _mm256_loadu_ps(p);
      float e[8];
      for (n = 8; n < 40; n += 8) d = LACE_MLA(_mm256_loadu_ps(p + n), d, c8);
      _mm256_storeu_ps(e, _mm256_mul_ps(d, w));
      start[q] = t = (((e[0] + e[4]) + (e[1] + e[5])) + ((e[2] + e[6]) + (e[3] + e[7]))) + 0.0015023f * t;   /* 0.85^40 */
   }
   s = _mm256_loadu_ps(start);
   for (n = -24; n < 40; n += 8)
   {
      if (n == 0) { s = _mm256_blend_ps(s, LACE_SET(*mem), 1); _mm256_storeu_ps(start, s); }
      a[0] = n < 0 ? _mm256_setzero_ps() : _mm256_loadu_ps(x + n);
      for (q = 1; q < 8; q++) a[q] = _mm256_loadu_ps(x + 40*q + n);
      osce_transpose8(a);
      for (q = 0; q < 8; q++) a[q] = s = LACE_MLA(a[q], c, s);
      if (n >= 0)
      {
         osce_transpose8(a);
         for (q = 0; q < 8; q++) _mm256_storeu_ps(y + 40*q + n, a[q]);
      }
   }
   for (q = 1; q < 8; q++)
   {
      if (memcmp(&start[q], &y[40*q - 1], sizeof(float)) != 0)
         for (n = 40*q; n < 40*q + 40; n++) y[n] = x[n] + 0.85f * y[n - 1];
   }
   *mem = y[319];
}

/* the enhancer's output: 32768 * x, clamped, rounded to nearest with ties to even as float2int() */
static void osce_scale_out_avx2(opus_int16 *xq, const float *x)
{
   const __m256 f = LACE_SET(32768.f), hi = LACE_SET(32767.f), lo = LACE_SET(-32767.f);
   int i;
   for (i = 0; i < 320; i += 16)
   {
      const __m256i a = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(f, _mm256_loadu_ps(x + i)), hi), lo));
      const __m256i b = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(f, _mm256_loadu_ps(x + i + 8)), hi), lo));
      _mm256_storeu_si256((__m256i *)(xq + i), _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8));
   }
}

#endif

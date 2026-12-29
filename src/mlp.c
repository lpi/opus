/* Copyright (c) 2008-2011 Octasic Inc.
                 2012-2017 Jean-Marc Valin */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <math.h>
#include "opus_types.h"
#include "opus_defines.h"
#include "arch.h"
#include "mlp.h"
#ifdef OPUS_FAST
#include "arm/enc_neon_exact.h"
#endif

#define fmadd(a, b, c) ((a)*(b)+(c))
static OPUS_INLINE float tansig_approx(float x)
{
    const float N0 = 952.52801514f;
    const float N1 = 96.39235687f;
    const float N2 = 0.60863042f;
    const float D0 = 952.72399902f;
    const float D1 = 413.36801147f;
    const float D2 = 11.88600922f;
    float X2, num, den;
    X2 = x*x;
    num = fmadd(fmadd(N2, X2, N1), X2, N0);
    den = fmadd(fmadd(D2, X2, D1), X2, D0);
    num = num*x/den;
    return MAX32(-1.f, MIN32(1.f, num));
}

static OPUS_INLINE float sigmoid_approx(float x)
{
   return .5f + .5f*tansig_approx(.5f*x);
}

#ifdef ENC_NEON
/* the same for four values; the comparisons keep the C's result for a NaN */
static OPUS_INLINE float32x4_t tansig_approx_neon(float32x4_t x)
{
    const float32x4_t one = vdupq_n_f32(1.f), minus = vdupq_n_f32(-1.f), X2 = vmulq_f32(x, x);
    const float32x4_t num = vfmaq_f32(vdupq_n_f32(952.52801514f), vfmaq_n_f32(vdupq_n_f32(96.39235687f), X2, 0.60863042f), X2);
    const float32x4_t den = vfmaq_f32(vdupq_n_f32(952.72399902f), vfmaq_n_f32(vdupq_n_f32(413.36801147f), X2, 11.88600922f), X2);
    float32x4_t y = vdivq_f32(vmulq_f32(num, x), den);
    y = vbslq_f32(vcltq_f32(one, y), one, y);
    return vbslq_f32(vcgtq_f32(minus, y), minus, y);
}

static OPUS_INLINE float32x4_t sigmoid_approx_neon(float32x4_t x)
{
   const float32x4_t half = vdupq_n_f32(.5f);
   return vfmaq_f32(half, half, tansig_approx_neon(enc_mulq(half, x)));
}
#endif

#ifdef ENC_NEON_SUMS
/* gemm_accum() for 24 or 32 rows, all in registers: the same fused multiply-adds in the
   same order per row, a column at a time, which is how the weights lie. An int8 weight w becomes a
   float as the bits of 2^23 + (w + 128), minus 2^23 + 128 (exact). No array for the sums: gcc
   would store it in every column. */
static OPUS_INLINE void gemm_accum_neon(float *out, const opus_int8 *weights, const int rows, int cols, int col_stride, const float *x)
{
   const int32x4_t magic = vdupq_n_s32(0x4B000080);
   const float32x4_t bias = vdupq_n_f32(8388608.f + 128.f);
   float32x4_t s0 = vld1q_f32(out), s1 = vld1q_f32(out+4), s2 = vld1q_f32(out+8), s3 = vld1q_f32(out+12);
   float32x4_t s4 = vld1q_f32(out+16), s5 = vld1q_f32(out+20), s6 = bias, s7 = bias;
   int j;
   if (rows == 32) { s6 = vld1q_f32(out+24); s7 = vld1q_f32(out+28); }
#define ROWS8(a, b, k) do { \
      const int16x8_t w = vmovl_s8(vld1_s8(weights + (k))); \
      a = vfmaq_f32(a, vsubq_f32(vreinterpretq_f32_s32(vaddw_s16(magic, vget_low_s16(w))), bias), xj); \
      b = vfmaq_f32(b, vsubq_f32(vreinterpretq_f32_s32(vaddw_high_s16(magic, w)), bias), xj); \
   } while (0)
   for (j=0;j<cols;j++)
   {
      const float32x4_t xj = vld1q_dup_f32(x + j);
      ROWS8(s0, s1, 0);
      ROWS8(s2, s3, 8);
      ROWS8(s4, s5, 16);
      if (rows == 32) ROWS8(s6, s7, 24);
      weights += col_stride;
   }
#undef ROWS8
   vst1q_f32(out, s0); vst1q_f32(out+4, s1); vst1q_f32(out+8, s2); vst1q_f32(out+12, s3);
   vst1q_f32(out+16, s4); vst1q_f32(out+20, s5);
   if (rows == 32) { vst1q_f32(out+24, s6); vst1q_f32(out+28, s7); }
}
#elif defined(OPUS_X86_COPY_AVX2)
#include "x86/mlp_avx2.h"
#endif

static void gemm_accum(float *out, const opus_int8 *weights, int rows, int cols, int col_stride, const float *x)
{
   int i, j;
#ifdef ENC_NEON_SUMS
   if (rows == 24) { gemm_accum_neon(out, weights, 24, cols, col_stride, x); return; }
   if (rows == 32) { gemm_accum_neon(out, weights, 32, cols, col_stride, x); return; }
#endif
#ifdef OPUS_X86_COPY_AVX2
   for (i=gemm_accum_avx2(out, weights, rows, cols, col_stride, x);i<rows;i++)
#else
   for (i=0;i<rows;i++)
#endif
   {
      for (j=0;j<cols;j++)
         out[i] += weights[j*col_stride + i]*x[j];
   }
}

void analysis_compute_dense(const AnalysisDenseLayer *layer, float *output, const float *input)
{
   int i;
   int N, M;
   int stride;
   M = layer->nb_inputs;
   N = layer->nb_neurons;
   stride = N;
   for (i=0;i<N;i++)
      output[i] = layer->bias[i];
   gemm_accum(output, layer->input_weights, N, M, stride, input);
   for (i=0;i<N;i++)
      output[i] *= WEIGHTS_SCALE;
   if (layer->sigmoid) {
      for (i=0;i<N;i++)
         output[i] = sigmoid_approx(output[i]);
   } else {
      for (i=0;i<N;i++)
         output[i] = tansig_approx(output[i]);
   }
}

void analysis_compute_gru(const AnalysisGRULayer *gru, float *state, const float *input)
{
   int i;
   int N, M;
   int stride;
   float tmp[MAX_NEURONS];
   float z[MAX_NEURONS];
   float r[MAX_NEURONS];
   float h[MAX_NEURONS];
   M = gru->nb_inputs;
   N = gru->nb_neurons;
   stride = 3*N;
   /* Compute update gate. */
   for (i=0;i<N;i++)
      z[i] = gru->bias[i];
   gemm_accum(z, gru->input_weights, N, M, stride, input);
   gemm_accum(z, gru->recurrent_weights, N, N, stride, state);
#ifdef OPUS_FAST
   i = 0;
#ifdef ENC_NEON
   for (;i<N-3;i+=4)
      vst1q_f32(z+i, sigmoid_approx_neon(enc_mulq(vdupq_n_f32(WEIGHTS_SCALE), vld1q_f32(z+i))));
#endif
   for (;i<N;i++)
#else
   for (i=0;i<N;i++)
#endif
      z[i] = sigmoid_approx(WEIGHTS_SCALE*z[i]);

   /* Compute reset gate. */
   for (i=0;i<N;i++)
      r[i] = gru->bias[N + i];
   gemm_accum(r, &gru->input_weights[N], N, M, stride, input);
   gemm_accum(r, &gru->recurrent_weights[N], N, N, stride, state);
#ifdef OPUS_FAST
   i = 0;
#ifdef ENC_NEON
   for (;i<N-3;i+=4)
      vst1q_f32(r+i, sigmoid_approx_neon(enc_mulq(vdupq_n_f32(WEIGHTS_SCALE), vld1q_f32(r+i))));
#endif
   for (;i<N;i++)
#else
   for (i=0;i<N;i++)
#endif
      r[i] = sigmoid_approx(WEIGHTS_SCALE*r[i]);

   /* Compute output. */
   for (i=0;i<N;i++)
      h[i] = gru->bias[2*N + i];
   for (i=0;i<N;i++)
      tmp[i] = state[i] * r[i];
   gemm_accum(h, &gru->input_weights[2*N], N, M, stride, input);
   gemm_accum(h, &gru->recurrent_weights[2*N], N, N, stride, tmp);
#ifdef OPUS_FAST
   i = 0;
#ifdef ENC_NEON
   for (;i<N-3;i+=4)
   {
      const float32x4_t zi = vld1q_f32(z+i);
      const float32x4_t t = tansig_approx_neon(enc_mulq(vdupq_n_f32(WEIGHTS_SCALE), vld1q_f32(h+i)));
      const float32x4_t u = enc_mulq(vsubq_f32(vdupq_n_f32(1.f), zi), t);
      /* The branches of the clamp keep gcc from fusing this sum; clang does not mind them. */
#ifdef __clang__
      vst1q_f32(h+i, vfmaq_f32(u, zi, vld1q_f32(state+i)));
#else
      vst1q_f32(h+i, vaddq_f32(enc_mulq(zi, vld1q_f32(state+i)), u));
#endif
   }
#endif
   for (;i<N;i++)
#else
   for (i=0;i<N;i++)
#endif
      h[i] = z[i]*state[i] + (1-z[i])*tansig_approx(WEIGHTS_SCALE*h[i]);
   for (i=0;i<N;i++)
      state[i] = h[i];
}

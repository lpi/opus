/* Copyright (c) 2018 Mozilla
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

/* int8 layers on four inputs that are known at the same time, for the AVX-512 copy.
 *
 * The layers' weights are larger than the L1 cache, and a call for each input reads them from L2 each time, which takes longer than the
 * arithmetic. Here each line of weights is loaded once for the four inputs.
 */
#ifndef LINEAR4_AVX512_H
#define LINEAR4_AVX512_H

#include "nnet.h"
#include "vec_avx.h"

#define LINEAR4_MAX_INPUTS 352
#ifdef USE_SU_BIAS
#define LINEAR4_BIAS(layer) ((layer)->subias)
#else
#define LINEAR4_BIAS(layer) ((layer)->bias)
#endif

/* Can opus_x86_linear4() do this layer? */
static OPUS_INLINE int opus_x86_linear4_fits(const LinearLayer *layer)
{
   return layer->float_weights == NULL && layer->weights != NULL && ((size_t)layer->weights & 63) == 0 && layer->weights_idx == NULL
      && LINEAR4_BIAS(layer) != NULL && layer->diag == NULL && (layer->nb_inputs & 7) == 0 && (layer->nb_outputs & 31) == 0
      && layer->nb_inputs <= LINEAR4_MAX_INPUTS;
}

/* compute_linear of an int8 layer on Q = 2 or 4 inputs of M floats each, for weights that start on a cache line: a line of them, two blocks of four
 * columns and eight rows, is loaded once for all. */
static inline __attribute__((always_inline)) void opus_x86_linear_q(const LinearLayer *layer, float *out, const float *in, const int Q)
{
   const __m512i each = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
   const int M = layer->nb_inputs, N = layer->nb_outputs;
   const opus_int8 *w = layer->weights;
   __m512i x[LINEAR4_MAX_INPUTS/2];
   int i, j, q;
   const float *const bias = LINEAR4_BIAS(layer);
   celt_assert(opus_x86_linear4_fits(layer));
   for (q = 0; q < Q; q++)
   {
      unsigned char u[MAX_INPUTS];
      vector_ps_to_epi8(u, in + q*M, M);
      for (j = 0; j < M; j += 8)
         x[j/2 + q] = _mm512_permutexvar_epi32(each, _mm512_castsi128_si512(_mm_loadl_epi64((const __m128i *)(const void*)&u[j])));
   }
   for (i = 0; i < N; i += 32, w += 32*M)
   {
      __m512i a[4], b[4], c[4], d[4];
#define EACH(M_) M_(0) M_(1) if (Q == 4) { M_(2) M_(3) }
#define ZERO(q) a[q] = b[q] = c[q] = d[q] = _mm512_setzero_si512();
#define ADD(q) { const __m512i v = x[j/2 + (q)]; \
         a[q] = _mm512_dpbusd_epi32(a[q], v, w0); b[q] = _mm512_dpbusd_epi32(b[q], v, w1); \
         c[q] = _mm512_dpbusd_epi32(c[q], v, w2); d[q] = _mm512_dpbusd_epi32(d[q], v, w3); }
#define OUT1(s, k, q) _mm256_storeu_ps(out + (q)*N + i + 8*(k), _mm256_add_ps(_mm256_mul_ps( \
         _mm256_cvtepi32_ps(_mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1))), \
         _mm256_loadu_ps(layer->scale + i + 8*(k))), _mm256_loadu_ps(bias + i + 8*(k))));
#define OUT(q) OUT1(a[q], 0, q) OUT1(b[q], 1, q) OUT1(c[q], 2, q) OUT1(d[q], 3, q)
      EACH(ZERO)
      for (j = 0; j < M; j += 8)
      {
         const __m512i w0 = _mm512_load_si512((const void*)(w + 8*j)), w1 = _mm512_load_si512((const void*)(w + 8*(M + j)));
         const __m512i w2 = _mm512_load_si512((const void*)(w + 8*(2*M + j))), w3 = _mm512_load_si512((const void*)(w + 8*(3*M + j)));
         EACH(ADD)
      }
      EACH(OUT)
#undef EACH
#undef ZERO
#undef ADD
#undef OUT1
#undef OUT
   }
}

static OPUS_INLINE void opus_x86_linear4(const LinearLayer *layer, float *out, const float *in) { opus_x86_linear_q(layer, out, in, 4); }

/* compute_generic_gru after its input layer, whose output is zrh */
static OPUS_INLINE void opus_x86_gru_step(const LinearLayer *recurrent, float *state, float *zrh, int arch)
{
   const int N = recurrent->nb_inputs;
   const __m512 one = _mm512_set1_ps(1.f);
   float recur[3 * MAX_INPUTS], *h = zrh + 2*N;
   int i;
   compute_linear(recurrent, recur, state, arch);
   for (i = 0; i < 2*N; i += 16) _mm512_storeu_ps(zrh + i, _mm512_add_ps(_mm512_loadu_ps(zrh + i), _mm512_loadu_ps(recur + i)));
   compute_activation(zrh, zrh, 2*N, ACTIVATION_SIGMOID, arch);
   for (i = 0; i < N; i += 16) _mm512_storeu_ps(h + i, _mm512_add_ps(_mm512_loadu_ps(h + i), _mm512_mul_ps(_mm512_loadu_ps(recur + 2*N + i), _mm512_loadu_ps(zrh + N + i))));
   compute_activation(h, h, N, ACTIVATION_TANH, arch);
   for (i = 0; i < N; i += 16)
   {
      const __m512 z = _mm512_loadu_ps(zrh + i);
      _mm512_storeu_ps(state + i, _mm512_add_ps(_mm512_mul_ps(z, _mm512_loadu_ps(state + i)), _mm512_mul_ps(_mm512_sub_ps(one, z), _mm512_loadu_ps(h + i))));
   }
}

#endif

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

/* the layers of the LACE and NoLACE feature nets that run on each of the four subframes, in one pass over the weights. After
 * dnn/arm/osce_fnet_neon.h.
 *
 * The first layer's weights are 66 KB, more than the L1 cache, and four calls read them from L2 four times. Here each register of weights
 * is loaded once for the four inputs. The spectra come first in the input and are updated every other subframe only, so in those columns
 * two subframes have the same sums, and they are added up once. Every sum adds its columns in the C's order, each product rounded first; one
 * that stops at the end of a block of columns goes on from the same value in the next.
 */
#ifndef OSCE_FNET_AVX2_H
#define OSCE_FNET_AVX2_H

#include "vec_avx.h"
#ifdef OPUS_X86_COPY_AVX512
#include "x86/linear4_avx512.h"
#endif

#define FNET_ROWS 96           /* outputs of the first layer in both nets */
#define FNET_MAX_INPUTS 320

/* The rows of a strip are FNET_R registers of FNET_W. The AVX-512 copy has registers enough for all 96 rows and the four inputs at once,
 * and does not need blocks of columns to keep the weights in L1. */
#ifdef OPUS_X86_COPY_AVX512
typedef __m512 fnet_v;
#define FNET_W 16
#define FNET_BLOCK FNET_MAX_INPUTS
#define FNET_SET(x)    _mm512_set1_ps(x)
#define FNET_LD(p)     _mm512_loadu_ps(p)
#define FNET_ST(p, a)  _mm512_storeu_ps(p, a)
#define FNET_MLA(a, b, c) _mm512_add_ps(a, _mm512_mul_ps(b, c))
#define FNET_PAIR_R 6
#define FNET_QUAD_R 6
#define FNET_FOR_PAIR(M) M(0) M(1) M(2) M(3) M(4) M(5)
#define FNET_FOR_QUAD(M) M(0) M(1) M(2) M(3) M(4) M(5)
#else
typedef __m256 fnet_v;
#define FNET_W 8
#define FNET_BLOCK 48
#define FNET_SET(x)    _mm256_set1_ps(x)
#define FNET_LD(p)     _mm256_loadu_ps(p)
#define FNET_ST(p, a)  _mm256_storeu_ps(p, a)
#define FNET_MLA(a, b, c) _mm256_add_ps(a, _mm256_mul_ps(b, c))
#define FNET_PAIR_R 4
#define FNET_QUAD_R 2
#define FNET_FOR_PAIR(M) M(0) M(1) M(2) M(3)
#define FNET_FOR_QUAD(M) M(0) M(1)
#endif

/* n columns for a strip of rows; x has the four inputs side by side. The sums go on from y[q*FNET_ROWS ..]: for inputs 0 and 2 ... */
static OPUS_INLINE void osce_fnet_pair(float *y, const float *w, const float *x, int n)
{
   fnet_v a[FNET_PAIR_R], b[FNET_PAIR_R];
#define LD(r) a[r] = FNET_LD(y + FNET_W*(r)); b[r] = FNET_LD(y + 2*FNET_ROWS + FNET_W*(r));
#define ADD(r) { const fnet_v v = FNET_LD(w + FNET_W*(r)); a[r] = FNET_MLA(a[r], v, x0); b[r] = FNET_MLA(b[r], v, x2); }
#define ST(r) FNET_ST(y + FNET_W*(r), a[r]); FNET_ST(y + 2*FNET_ROWS + FNET_W*(r), b[r]);
   FNET_FOR_PAIR(LD)
   for (; n > 0; n--, x += 4, w += FNET_ROWS)
   {
      const fnet_v x0 = FNET_SET(x[0]), x2 = FNET_SET(x[2]);
      FNET_FOR_PAIR(ADD)
   }
   FNET_FOR_PAIR(ST)
#undef LD
#undef ADD
#undef ST
}

/* ... and for all four */
static OPUS_INLINE void osce_fnet_quad(float *y, const float *w, const float *x, int n)
{
   fnet_v a[FNET_QUAD_R], b[FNET_QUAD_R], c[FNET_QUAD_R], d[FNET_QUAD_R];
#define LD(r) a[r] = FNET_LD(y + FNET_W*(r));               b[r] = FNET_LD(y + FNET_ROWS + FNET_W*(r)); \
              c[r] = FNET_LD(y + 2*FNET_ROWS + FNET_W*(r)); d[r] = FNET_LD(y + 3*FNET_ROWS + FNET_W*(r));
#define ADD(r) { const fnet_v v = FNET_LD(w + FNET_W*(r)); \
              a[r] = FNET_MLA(a[r], v, x0); b[r] = FNET_MLA(b[r], v, x1); c[r] = FNET_MLA(c[r], v, x2); d[r] = FNET_MLA(d[r], v, x3); }
#define ST(r) FNET_ST(y + FNET_W*(r), a[r]);               FNET_ST(y + FNET_ROWS + FNET_W*(r), b[r]); \
              FNET_ST(y + 2*FNET_ROWS + FNET_W*(r), c[r]); FNET_ST(y + 3*FNET_ROWS + FNET_W*(r), d[r]);
   FNET_FOR_QUAD(LD)
   for (; n > 0; n--, x += 4, w += FNET_ROWS)
   {
      const fnet_v x0 = FNET_SET(x[0]), x1 = FNET_SET(x[1]), x2 = FNET_SET(x[2]), x3 = FNET_SET(x[3]);
      FNET_FOR_QUAD(ADD)
   }
   FNET_FOR_QUAD(ST)
#undef LD
#undef ADD
#undef ST
}

/* Are n >= 8 floats the same bits? musl's memcmp goes byte by byte. */
static OPUS_INLINE int osce_same_bits(const float *a, const float *b, int n)
{
#define DIFF(i) _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void*)(a + (i))), _mm256_loadu_si256((const __m256i *)(const void*)(b + (i))))
   __m256i d = DIFF(n - 8);
   int i;
   for (i = 0; i < n - 8; i += 8) d = _mm256_or_si256(d, DIFF(i));
#undef DIFF
   return _mm256_testz_si256(d, d);
}

/* The first layer (tanh) on the four subframes. Its inputs: a subframe's features, its pitch embedding, the embedding of the bit counts. */
static void osce_fnet_conv1(const LinearLayer *layer, const LinearLayer *pitch_embedding, float *out, const float *features, const int *periods,
   const float *numbits, int numbits_dim, int arch)
{
   const int P = pitch_embedding->nb_outputs, M = OSCE_FEATURE_DIM + P + numbits_dim;
   const float *const w = layer->float_weights, *pitch[4];
   float x[4 * FNET_MAX_INPUTS];
   int b, i, j, n, q, same = OSCE_CLEAN_SPEC_LENGTH + OSCE_NOISY_CEPSTRUM_LENGTH;
   celt_assert(layer->nb_inputs == M && M <= FNET_MAX_INPUTS && layer->nb_outputs == FNET_ROWS);
   celt_assert(w != NULL && layer->weights_idx == NULL && layer->bias != NULL && layer->diag == NULL);
   if (!osce_same_bits(features, features + OSCE_FEATURE_DIM, same)
      || !osce_same_bits(features + 2*OSCE_FEATURE_DIM, features + 3*OSCE_FEATURE_DIM, same)) same = 0;
   for (q = 0; q < 4; q++) pitch[q] = pitch_embedding->float_weights + periods[q]*P;
   /* the inputs side by side */
#define FNET_SIDE(p0, p1, p2, p3, len) do { \
      for (i = 0; i < (len) - 3; i += 4) { \
         __m128 a0_ = _mm_loadu_ps((p0) + i), a1_ = _mm_loadu_ps((p1) + i), a2_ = _mm_loadu_ps((p2) + i), a3_ = _mm_loadu_ps((p3) + i); \
         _MM_TRANSPOSE4_PS(a0_, a1_, a2_, a3_); \
         _mm_storeu_ps(x + 4*(j + i), a0_); _mm_storeu_ps(x + 4*(j + i) + 4, a1_); _mm_storeu_ps(x + 4*(j + i) + 8, a2_); _mm_storeu_ps(x + 4*(j + i) + 12, a3_); } \
      for (; i < (len); i++) { x[4*(j + i)] = (p0)[i]; x[4*(j + i) + 1] = (p1)[i]; x[4*(j + i) + 2] = (p2)[i]; x[4*(j + i) + 3] = (p3)[i]; } \
      j += (len); } while (0)
   j = 0;
   FNET_SIDE(features, features + OSCE_FEATURE_DIM, features + 2*OSCE_FEATURE_DIM, features + 3*OSCE_FEATURE_DIM, OSCE_FEATURE_DIM);
   FNET_SIDE(pitch[0], pitch[1], pitch[2], pitch[3], P);
   FNET_SIDE(numbits, numbits, numbits, numbits, numbits_dim);
#undef FNET_SIDE
   OPUS_CLEAR(out, 4*FNET_ROWS);
   for (b = 0; b < same; b += n)
   {
      n = IMIN(FNET_BLOCK, same - b);
      for (i = 0; i < FNET_ROWS; i += FNET_PAIR_R*FNET_W) osce_fnet_pair(out + i, w + b*FNET_ROWS + i, x + 4*b, n);
   }
   if (same) for (q = 0; q < 4; q += 2) OPUS_COPY(out + (q + 1)*FNET_ROWS, out + q*FNET_ROWS, FNET_ROWS);
   for (; b < M; b += n)
   {
      n = IMIN(FNET_BLOCK, M - b);
      for (i = 0; i < FNET_ROWS; i += FNET_QUAD_R*FNET_W) osce_fnet_quad(out + i, w + b*FNET_ROWS + i, x + 4*b, n);
   }
   for (q = 0; q < 4; q++)
      for (i = 0; i < FNET_ROWS; i += 8) _mm256_storeu_ps(out + q*FNET_ROWS + i, _mm256_add_ps(_mm256_loadu_ps(out + q*FNET_ROWS + i), _mm256_loadu_ps(layer->bias + i)));
   compute_activation(out, out, 4*FNET_ROWS, ACTIVATION_TANH, arch);
}

/* compute_generic_gru for four steps, the state after each to out. In the AVX-512 copy the input layer runs on the four in one pass; without
 * vpdpbusd that has no gain, the arithmetic takes longer than the loads. */
static void osce_fnet_gru(const LinearLayer *input_layer, const LinearLayer *recurrent, float *state, float *out, const float *in, int arch)
{
   const int N = recurrent->nb_inputs;
   int q;
#ifdef OPUS_X86_COPY_AVX512
   float zrh[4 * 3 * 160];
   celt_assert(N <= 160 && (N & 15) == 0 && input_layer->nb_inputs == N && input_layer->nb_outputs == 3*N && recurrent->nb_outputs == 3*N);
   if (opus_x86_linear4_fits(input_layer))
   {
      opus_x86_linear4(input_layer, zrh, in);
      for (q = 0; q < 4; q++)
      {
         opus_x86_gru_step(recurrent, state, zrh + q*3*N, arch);
         OPUS_COPY(out + q*N, state, N);
      }
      return;
   }
#endif
   for (q = 0; q < 4; q++)
   {
      compute_generic_gru(input_layer, recurrent, state, in + q*N, arch);
      OPUS_COPY(out + q*N, state, N);
   }
}

#endif

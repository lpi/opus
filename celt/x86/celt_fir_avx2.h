/* Copyright (c) 2009-2010 Xiph.Org Foundation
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

/* celt_fir_c() in AVX2, an output to a lane: each adds its products in the C's order. Included by celt/celt_lpc.c only. */
#ifndef CELT_FIR_AVX2_H
#define CELT_FIR_AVX2_H

#include <immintrin.h>

/* m registers of outputs; rnum: the coefficients from the last to the first */
static inline __attribute__((always_inline)) void celt_fir_block( const float *x, const float *rnum, float *y, int ord, const int m )
{
   __m256 s0, s1, s2, s3, s4;
   int j;
   s0 = s1 = s2 = s3 = s4 = _mm256_setzero_ps();
#define FIR_EACH( op ) do { op( 0 ); if( m > 1 ) { op( 1 ); op( 2 ); op( 3 ); op( 4 ); } } while( 0 )
#define FIR_LOAD( k )  s##k = _mm256_loadu_ps( x + 8 * k )
#define FIR_ADD( k )   s##k = _mm256_add_ps( s##k, _mm256_mul_ps( c, _mm256_loadu_ps( x - ord + j + 8 * k ) ) )
#define FIR_STORE( k ) _mm256_storeu_ps( y + 8 * k, s##k )
   FIR_EACH( FIR_LOAD );
   for( j = 0; j < ord; j++ )
   {
      const __m256 c = _mm256_broadcast_ss( &rnum[ j ] );
      FIR_EACH( FIR_ADD );
   }
   FIR_EACH( FIR_STORE );
#undef FIR_STORE
#undef FIR_ADD
#undef FIR_LOAD
#undef FIR_EACH
}

/* Returns how many of the N outputs were done, all but N & 7 */
static int celt_fir_blocks( const float *x, const float *rnum, float *y, int N, int ord )
{
   int i;
   for( i = 0; i + 40 <= N; i += 40 ) celt_fir_block( x + i, rnum, y + i, ord, 5 );
   for( ; i + 8 <= N; i += 8 ) celt_fir_block( x + i, rnum, y + i, ord, 1 );
   return i;
}

#endif

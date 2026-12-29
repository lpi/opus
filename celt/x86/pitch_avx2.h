/* Copyright (c) 2007-2008 CSIRO
   Copyright (c) 2007-2009 Xiph.Org Foundation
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

/* celt_pitch_xcorr_c() in AVX2, eight lags per register.
 *
 * The C adds the products of a lag one by one, in the order of the samples. Here every lag has a lane that does the same additions in the
 * same order: bit-identical. Eight registers at a time, so that the additions of one sample do not wait for those of the last.
 *
 * Included by celt/pitch.c only.
 */
#ifndef PITCH_AVX2_H
#define PITCH_AVX2_H

#include <immintrin.h>

/* m registers of lags; the last one is not full and must not be read past its end: mask */
static inline __attribute__((always_inline)) void xcorr_block_avx2( const float *x, const float *y, float *xcorr, int len, const int m,
      const int masked, const __m256i mask )
{
   __m256 s0, s1, s2, s3, s4, s5, s6, s7;
   int j;
   s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = _mm256_setzero_ps();
#define XC_LOAD( p, k ) ( masked && (k) == m - 1 ? _mm256_maskload_ps( p, mask ) : _mm256_loadu_ps( p ) )
#define XC_ADD( k ) if( m > k ) s##k = _mm256_add_ps( s##k, _mm256_mul_ps( v, XC_LOAD( y + j + 8 * k, k ) ) )
#define XC_STORE( k ) if( m > k ) { \
      if( masked && k == m - 1 ) _mm256_maskstore_ps( xcorr + 8 * k, mask, s##k ); else _mm256_storeu_ps( xcorr + 8 * k, s##k ); }
   for( j = 0; j < len; j++ )
   {
      const __m256 v = _mm256_broadcast_ss( &x[ j ] );
      XC_ADD( 0 ); XC_ADD( 1 ); XC_ADD( 2 ); XC_ADD( 3 ); XC_ADD( 4 ); XC_ADD( 5 ); XC_ADD( 6 ); XC_ADD( 7 );
   }
   XC_STORE( 0 ); XC_STORE( 1 ); XC_STORE( 2 ); XC_STORE( 3 ); XC_STORE( 4 ); XC_STORE( 5 ); XC_STORE( 6 ); XC_STORE( 7 );
#undef XC_LOAD
#undef XC_ADD
#undef XC_STORE
}

#ifdef OPUS_X86_COPY_AVX512
/* The shape of the DNN features' search, in 512 bits. Loads from y would cross a cache line at 15 of 16 steps, which costs all that wider registers
 * gain. So what a step loads from y it also stores in a line of its own, for the step 16 samples on, which needs the same but one register. */
#define XL_LEN  160
#define XL_REGS 14
#define XL_ROW  ( XL_REGS + XL_LEN / 16 - 1 )
static void xcorr_long_avx512( const float *x, const float *y, float *xcorr )
{
   __attribute__((aligned(64))) float c[ 16 * XL_ROW * 16 ];
   __m512 s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13;
   int j;
   s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = s8 = s9 = s10 = s11 = s12 = s13 = _mm512_setzero_ps();
#define XL_NEW( n ) do { const __m512 t = _mm512_loadu_ps( &y[ j + 16 * n ] ); _mm512_store_ps( &r[ 16 * n ], t ); s##n = _mm512_add_ps( s##n, _mm512_mul_ps( v, t ) ); } while( 0 )
#define XL_OLD( n ) s##n = _mm512_add_ps( s##n, _mm512_mul_ps( v, _mm512_load_ps( &r[ 16 * n ] ) ) )
#define XL_STORE( n ) _mm512_storeu_ps( &xcorr[ 16 * n ], s##n )
#define XL_13( M ) M( 0 ); M( 1 ); M( 2 ); M( 3 ); M( 4 ); M( 5 ); M( 6 ); M( 7 ); M( 8 ); M( 9 ); M( 10 ); M( 11 ); M( 12 )
   for( j = 0; j < 16; j++ )
   {
      const __m512 v = _mm512_set1_ps( x[ j ] );
      float *r = &c[ j * XL_ROW * 16 ];
      XL_13( XL_NEW ); XL_NEW( 13 );
   }
   for( ; j < XL_LEN; j++ )
   {
      const __m512 v = _mm512_set1_ps( x[ j ] );
      float *r = &c[ ( j & 15 ) * XL_ROW * 16 + ( j & ~15 ) ];
      XL_13( XL_OLD ); XL_NEW( 13 );
   }
   XL_13( XL_STORE ); XL_STORE( 13 );
#undef XL_NEW
#undef XL_OLD
#undef XL_STORE
#undef XL_13
}
#endif

static void pitch_xcorr_avx2( const float *x, const float *y, float *xcorr, int len, int max_pitch )
{
   const __m256i none = _mm256_setzero_si256();
   int i;
#ifdef OPUS_X86_COPY_AVX512
   if( len == XL_LEN && max_pitch == 16 * XL_REGS ) { xcorr_long_avx512( x, y, xcorr ); return; }
#endif
   for( i = 0; i + 64 <= max_pitch; i += 64 ) xcorr_block_avx2( x, y + i, xcorr + i, len, 8, 0, none );
   if( max_pitch - i >= 32 ) { xcorr_block_avx2( x, y + i, xcorr + i, len, 4, 0, none ); i += 32; }
   if( max_pitch - i >= 16 ) { xcorr_block_avx2( x, y + i, xcorr + i, len, 2, 0, none ); i += 16; }
   if( i < max_pitch )
   {
      const int n = max_pitch - i;
      const __m256i mask = _mm256_cmpgt_epi32( _mm256_set1_epi32( n > 8 ? n - 8 : n ), _mm256_setr_epi32( 0, 1, 2, 3, 4, 5, 6, 7 ) );
      if( n > 8 ) xcorr_block_avx2( x, y + i, xcorr + i, len, 2, 1, mask );
      else        xcorr_block_avx2( x, y + i, xcorr + i, len, 1, 1, mask );
   }
}

#endif

/* Copyright (c) 2006-2011, Skype Limited. All rights reserved.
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

/* silk_VQ_WMat_EC_c() with eight codebook vectors at a time, one per lane. Integer arithmetic, with the C's wrapping.
 *
 * Included by silk/VQ_WMat_EC.c only.
 */
#ifndef SILK_VQ_WMAT_EC_AVX2_H
#define SILK_VQ_WMAT_EC_AVX2_H

#include <immintrin.h>

/* silk_lin2log() of each lane */
static OPUS_INLINE __m256i vq_lin2log( const __m256i in )
{
    /* leading zeros from a float's exponent; without the bit after the leading one the conversion cannot round up to the next power */
    const __m256i e = _mm256_srli_epi32( _mm256_castps_si256( _mm256_cvtepi32_ps( _mm256_andnot_si256( _mm256_srli_epi32( in, 1 ), in ) ) ), 23 );
    const __m256i lz = _mm256_andnot_si256( _mm256_srai_epi32( in, 31 ), _mm256_min_epi32( _mm256_sub_epi32( _mm256_set1_epi32( 158 ), e ), _mm256_set1_epi32( 32 ) ) );
    /* the 7 bits right after the leading one */
    const __m256i f = _mm256_srli_epi32( _mm256_sllv_epi32( in, _mm256_add_epi32( lz, _mm256_set1_epi32( 1 ) ) ), 25 );
    /* below 2^16 all through */
    const __m256i par = _mm256_mulhi_epu16( _mm256_mullo_epi16( f, _mm256_sub_epi16( _mm256_set1_epi32( 128 ), f ) ), _mm256_set1_epi32( 179 ) );
    return _mm256_add_epi32( _mm256_add_epi32( f, par ), _mm256_slli_epi32( _mm256_sub_epi32( _mm256_set1_epi32( 31 ), lz ), 7 ) );
}

static OPUS_INLINE opus_int32 vq_row( const opus_int8 *p ) { opus_int32 r; silk_memcpy( &r, p, 4 ); return r; }

/* L is a multiple of 8, up to 32 */
static OPUS_INLINE void vq_wmat_ec_avx2(
    opus_int8                   *ind,                           /* O    index of best codebook vector               */
    opus_int32                  *res_nrg_Q15,                   /* O    best residual energy                        */
    opus_int32                  *rate_dist_Q8,                  /* O    best total bitrate                          */
    opus_int                    *gain_Q7,                       /* O    sum of absolute LTP coefficients            */
    const opus_int32            *XX,                            /* I    correlation matrix                          */
    const opus_int32            *xX_Q17,                        /* I    correlation vector                          */
    const opus_int8             *cb_Q7,                         /* I    codebook                                    */
    const opus_uint8            *cb_gain_Q7,                    /* I    codebook effective gain                     */
    const opus_uint8            *cl_Q5,                         /* I    code length for each codebook vector        */
    const opus_int              subfr_len,                      /* I    number of samples per subframe              */
    const opus_int32            max_gain_Q7,                    /* I    maximum sum of absolute LTP coefficients    */
    const opus_int              L                               /* I    number of vectors in codebook               */
)
{
    opus_int32 nrg[ 32 ], bits[ 32 ], best;
    __m256i vbest = _mm256_set1_epi32( silk_int32_MAX );
    __m128i h;
    opus_int i, k;

    for( k = 0; k < L; k += 8 ) {
        const opus_int8 *r = &cb_Q7[ 5 * k ];
        const __m256i v0 = _mm256_setr_epi32( vq_row( r     ), vq_row( r + 5 ), vq_row( r + 10 ), vq_row( r + 15 ), vq_row( r + 20 ), vq_row( r + 25 ), vq_row( r + 30 ), vq_row( r + 35 ) );
        const __m256i v1 = _mm256_setr_epi32( vq_row( r + 1 ), vq_row( r + 6 ), vq_row( r + 11 ), vq_row( r + 16 ), vq_row( r + 21 ), vq_row( r + 26 ), vq_row( r + 31 ), vq_row( r + 36 ) );
        __m256i c[ 5 ], s[ 5 ], sum1, pen, b;
        c[ 0 ] = _mm256_srai_epi32( _mm256_slli_epi32( v0, 24 ), 24 );
        c[ 1 ] = _mm256_srai_epi32( _mm256_slli_epi32( v0, 16 ), 24 );
        c[ 2 ] = _mm256_srai_epi32( _mm256_slli_epi32( v0,  8 ), 24 );
        c[ 3 ] = _mm256_srai_epi32( v0, 24 );
        c[ 4 ] = _mm256_srai_epi32( v1, 24 );
#define VQ_MLA( s, i, j ) s = _mm256_add_epi32( s, _mm256_mullo_epi32( c[ j ], _mm256_set1_epi32( XX[ 5 * (i) + (j) ] ) ) )
        for( i = 0; i < 5; i++ ) {
            s[ i ] = _mm256_set1_epi32( (opus_int32)-( (opus_uint32)xX_Q17[ i ] << 7 ) );
        }
        VQ_MLA( s[ 0 ], 0, 1 ); VQ_MLA( s[ 0 ], 0, 2 ); VQ_MLA( s[ 0 ], 0, 3 ); VQ_MLA( s[ 0 ], 0, 4 );
        VQ_MLA( s[ 1 ], 1, 2 ); VQ_MLA( s[ 1 ], 1, 3 ); VQ_MLA( s[ 1 ], 1, 4 );
        VQ_MLA( s[ 2 ], 2, 3 ); VQ_MLA( s[ 2 ], 2, 4 );
        VQ_MLA( s[ 3 ], 3, 4 );
        sum1 = _mm256_set1_epi32( SILK_FIX_CONST( 1.001, 15 ) );
        for( i = 0; i < 5; i++ ) {
            __m256i e, o;
            s[ i ] = _mm256_add_epi32( s[ i ], s[ i ] );
            VQ_MLA( s[ i ], i, i );
            e = _mm256_srli_epi64( _mm256_mul_epi32( s[ i ], c[ i ] ), 16 );
            o = _mm256_slli_epi64( _mm256_mul_epi32( _mm256_srli_epi64( s[ i ], 32 ), _mm256_srli_epi64( c[ i ], 32 ) ), 16 );
            sum1 = _mm256_add_epi32( sum1, _mm256_blend_epi32( e, o, 0xAA ) );
        }
#undef VQ_MLA
        /* Penalty for too large gain */
        pen = _mm256_sub_epi32( _mm256_cvtepu8_epi32( _mm_loadl_epi64( (const __m128i *)&cb_gain_Q7[ k ] ) ), _mm256_set1_epi32( max_gain_Q7 ) );
        pen = _mm256_add_epi32( sum1, _mm256_slli_epi32( _mm256_max_epi32( pen, _mm256_setzero_si256() ), 11 ) );
        _mm256_storeu_si256( (__m256i *)&nrg[ k ], pen );

        /* Rate; a negative energy never wins */
        b = _mm256_mullo_epi32( _mm256_sub_epi32( vq_lin2log( pen ), _mm256_set1_epi32( 15 << 7 ) ), _mm256_set1_epi32( subfr_len ) );
        b = _mm256_add_epi32( b, _mm256_slli_epi32( _mm256_cvtepu8_epi32( _mm_loadl_epi64( (const __m128i *)&cl_Q5[ k ] ) ), 3 - 1 ) );
        b = _mm256_blendv_epi8( b, _mm256_set1_epi32( silk_int32_MAX ), _mm256_srai_epi32( sum1, 31 ) );
        _mm256_storeu_si256( (__m256i *)&bits[ k ], b );
        vbest = _mm256_min_epi32( vbest, b );
    }

    /* The last of the best */
    h = _mm_min_epi32( _mm256_castsi256_si128( vbest ), _mm256_extracti128_si256( vbest, 1 ) );
    h = _mm_min_epi32( h, _mm_shuffle_epi32( h, 0x4E ) );
    h = _mm_min_epi32( h, _mm_shuffle_epi32( h, 0xB1 ) );
    best = _mm_cvtsi128_si32( h );
    *rate_dist_Q8 = best;
    *res_nrg_Q15 = silk_int32_MAX;
    *ind = 0;
    if( best < silk_int32_MAX ) {
        for( k = L - 1; bits[ k ] != best; k-- ) {}
        *res_nrg_Q15 = nrg[ k ];
        *ind = (opus_int8)k;
        *gain_Q7 = cb_gain_Q7[ k ];
    }
}

#endif

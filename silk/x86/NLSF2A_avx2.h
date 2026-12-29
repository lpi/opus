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

/* silk_interpolate() and silk_NLSF2A_FLP() for the four interpolation factors 3, 2, 1, 0 of silk_find_LPC_FLP(), one a lane.
 *
 * The candidates do not depend on each other, and making one is mostly waiting: each step of the test for stability begins with a coefficient of the
 * step before and has a division. So four together take little longer than one.
 *
 * All integers are the C's. A lane of 64 bits holds one in its low half, what is above is not read. Where the C saturates, limits or expands the
 * filter, or a coefficient of the test gets to 32 or more, the lane is left to the C.
 *
 * Included by silk/float/find_LPC_FLP.c only.
 */
#ifndef SILK_NLSF2A_AVX2_H
#define SILK_NLSF2A_AVX2_H

#include <immintrin.h>
#include "tables.h"

#define NL_SET( x )          _mm256_set1_epi64x( x )
#define NL_HIGH( x )         _mm256_srli_epi64( x, 32 )
#define NL_TO_DOUBLE( x )    _mm256_sub_pd( _mm256_castsi256_pd( _mm256_or_si256( x, NL_SET( (opus_int64)0x433 << 52 ) ) ), _mm256_set1_pd( 4503599627370496.0 ) )   /* 0 <= x < 2^52 */

/* Lanes in which silk_LPC_inverse_pred_gain() of these coefficients, in Q24, is known not to be 0 */
static OPUS_INLINE __m256i nlsf2a_stable( __m256i A[ MAX_LPC_ORDER ], const opus_int d )
{
    const __m256i one = NL_SET( (opus_int64)1 << 30 ), limit = NL_SET( SILK_FIX_CONST( 0.99975, 24 ) ), bias = NL_SET( (opus_int64)1 << 29 );
    const __m256i least = NL_SET( SILK_FIX_CONST( 1.0f / MAX_PREDICTION_POWER_GAIN, 30 ) );
    __m256i bad = _mm256_setzero_si256( ), over = bad, gain = one;
    opus_int k, n;
    for( k = d - 1; ; k-- ) {
        /* rc = -A[ k ] in Q31, m = 1 - rc^2 in Q30, gain *= m */
        const __m256i rc = _mm256_sub_epi32( _mm256_setzero_si256( ), _mm256_slli_epi32( A[ k ], 7 ) );
        const __m256i m  = _mm256_sub_epi64( one, NL_HIGH( _mm256_mul_epi32( rc, rc ) ) );
        __m256i e, nrm, inv, err, mult, Q, add;
        gain = _mm256_slli_epi64( NL_HIGH( _mm256_mul_epi32( gain, m ) ), 2 );
        bad  = _mm256_or_si256( bad, _mm256_or_si256( _mm256_cmpgt_epi32( _mm256_abs_epi32( A[ k ] ), limit ), _mm256_cmpgt_epi32( least, gain ) ) );
        if( k == 0 ) break;
        /* silk_INVERSE32_varQ( m, Q + 30 ), Q = 32 - silk_CLZ32( m ) from the exponent of m as a double. The quotient, below 2^15 with a divisor below
           2^15, is rounded down: its fraction is 0 or at least 2^-15 away from 0 and from 1. */
        e    = _mm256_srli_epi64( _mm256_castpd_si256( NL_TO_DOUBLE( m ) ), 52 );
        Q    = _mm256_sub_epi64( e, NL_SET( 1022 ) );
        nrm  = _mm256_sllv_epi64( m, _mm256_sub_epi64( NL_SET( 1053 ), e ) );
        inv  = _mm256_castpd_si256( _mm256_add_pd( _mm256_add_pd( _mm256_div_pd( _mm256_set1_pd( silk_int32_MAX >> 2 ), NL_TO_DOUBLE( _mm256_srli_epi64( nrm, 16 ) ) ),
                                                                  _mm256_set1_pd( -0.5 + 1.0 / 131072 ) ), _mm256_set1_pd( 4503599627370496.0 ) ) );
        err  = _mm256_slli_epi32( _mm256_sub_epi32( NL_SET( 1 << 29 ), _mm256_srli_epi64( _mm256_mul_epi32( nrm, inv ), 16 ) ), 3 );
        mult = _mm256_add_epi32( _mm256_slli_epi32( inv, 16 ), _mm256_srli_epi64( _mm256_mul_epi32( err, inv ), 16 ) );
        /* ( x - ( y * rc >> 31 ) ) * mult >> Q, both rounded, plus 2^29, which has to be in [ 0, 2^30 ): then the next difference fits as well */
        add  = _mm256_sllv_epi64( NL_SET( ( (opus_int64)1 << 30 ) + 1 ), _mm256_sub_epi64( Q, NL_SET( 1 ) ) );
#define NL_STEP( r, x, y ) do { \
            r = _mm256_sub_epi32( x, _mm256_srli_epi64( _mm256_add_epi64( _mm256_mul_epi32( y, rc ), one ), 31 ) ); \
            r = _mm256_srlv_epi64( _mm256_add_epi64( _mm256_mul_epi32( r, mult ), add ), Q ); \
            over = _mm256_or_si256( over, r ); \
            r = _mm256_sub_epi32( r, bias ); } while( 0 )
        for( n = 0; n < ( k + 1 ) >> 1; n++ ) {
            const __m256i x = A[ n ], y = A[ k - n - 1 ];
            __m256i r, s;
            NL_STEP( r, x, y );
            NL_STEP( s, y, x );
            A[ n ] = r;
            A[ k - n - 1 ] = s;
        }
#undef NL_STEP
    }
    /* bad in the low half, over anywhere from bit 30 */
    return _mm256_and_si256( _mm256_cmpeq_epi64( _mm256_srli_epi64( over, 30 ), _mm256_setzero_si256( ) ),
                             _mm256_cmpeq_epi64( _mm256_slli_epi64( bad, 32 ), _mm256_setzero_si256( ) ) );
}

/* pAR[ i ] is the filter for silk_interpolate( x0, x1, 3 - i ). Returns a bit for each that is done. */
static opus_int nlsf2a_four( silk_float pAR[ 4 ][ MAX_LPC_ORDER ], const opus_int16 *x0, const opus_int16 *x1, const opus_int d )
{
    /* where silk_NLSF2A() takes the factors of its polynomials from: P, Q, P, Q, .. */
    static const unsigned char from16[ 16 ] = { 0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1 };
    static const unsigned char from10[ 10 ] = { 0, 7, 8, 3, 4, 5, 2, 9, 6, 1 };
    const unsigned char *const from = d == 16 ? from16 : from10;
    const __m256i factor = _mm256_setr_epi32( 3, 2, 1, 0, 3, 2, 1, 0 ), half = NL_SET( 1 << 15 );
    __m256i P[ 2 ][ MAX_LPC_ORDER / 2 + 1 ], A[ MAX_LPC_ORDER ], big = _mm256_setzero_si256( ), dc = big, ok;
    __m128i a[ MAX_LPC_ORDER ];
    const opus_int dd = d >> 1;
    opus_int k, n, j;

    for( k = 0; k < dd; k++ ) {
        /* interpolate, and 2 * cos() from the table: the entry and the next one with weights that add up to 256 */
        const opus_int p = from[ 2 * k ], q = from[ 2 * k + 1 ];
        const __m256i b = _mm256_setr_m128i( _mm_set1_epi32( x0[ p ] ), _mm_set1_epi32( x0[ q ] ) );
        const __m256i f = _mm256_setr_m128i( _mm_set1_epi32( x1[ p ] - x0[ p ] ), _mm_set1_epi32( x1[ q ] - x0[ q ] ) );
        const __m256i x = _mm256_add_epi32( b, _mm256_srai_epi32( _mm256_mullo_epi32( f, factor ), 2 ) );
        const __m256i w = _mm256_and_si256( x, _mm256_set1_epi32( 255 ) );
        const __m256i t = _mm256_i32gather_epi32( (const int *)silk_LSFCosTab_FIX_Q12, _mm256_srli_epi32( x, 8 ), 2 );
        __m256i c = _mm256_madd_epi16( t, _mm256_add_epi32( _mm256_set1_epi32( 256 ), _mm256_sub_epi32( _mm256_slli_epi32( w, 16 ), w ) ) );
        c = _mm256_srai_epi32( _mm256_add_epi32( c, _mm256_set1_epi32( 8 ) ), 4 );
        /* silk_NLSF2A_find_poly(): one more factor for both polynomials */
        for( j = 0; j < 2; j++ ) {
            __m256i *const o = P[ j ];
            const __m256i g = _mm256_cvtepi32_epi64( j ? _mm256_extracti128_si256( c, 1 ) : _mm256_castsi256_si128( c ) );
#define NL_MUL( y ) _mm256_srli_epi64( _mm256_add_epi64( _mm256_mul_epi32( g, y ), half ), 16 )
            if( k == 0 ) {
                o[ 0 ] = NL_SET( 1 << 16 );
                o[ 1 ] = _mm256_sub_epi32( _mm256_setzero_si256( ), g );
                continue;
            }
            o[ k + 1 ] = _mm256_sub_epi32( _mm256_slli_epi32( o[ k - 1 ], 1 ), NL_MUL( o[ k ] ) );
            for( n = k; n > 1; n-- ) o[ n ] = _mm256_add_epi32( o[ n ], _mm256_sub_epi32( o[ n - 2 ], NL_MUL( o[ n - 1 ] ) ) );
            o[ 1 ] = _mm256_sub_epi32( o[ 1 ], g );
#undef NL_MUL
        }
    }

    /* The filter in Q17; silk_LPC_fit() only rounds it to Q12 if that fits in 16 bits */
    for( k = 0; k < dd; k++ ) {
        const __m256i p = _mm256_add_epi32( P[ 0 ][ k + 1 ], P[ 0 ][ k ] ), q = _mm256_sub_epi32( P[ 1 ][ k + 1 ], P[ 1 ][ k ] );
        A[ k ]         = _mm256_sub_epi32( _mm256_setzero_si256( ), _mm256_add_epi32( q, p ) );
        A[ d - k - 1 ] = _mm256_sub_epi32( q, p );
    }
    for( k = 0; k < d; k++ ) {
        big = _mm256_max_epu32( big, _mm256_abs_epi32( A[ k ] ) );
        A[ k ] = _mm256_srai_epi32( _mm256_add_epi32( _mm256_srai_epi32( A[ k ], 4 ), _mm256_set1_epi32( 1 ) ), 1 );
        a[ k ] = _mm256_castsi256_si128( _mm256_permutevar8x32_epi32( A[ k ], _mm256_setr_epi32( 0, 2, 4, 6, 0, 2, 4, 6 ) ) );
        dc = _mm256_add_epi32( dc, A[ k ] );
        A[ k ] = _mm256_slli_epi32( A[ k ], 12 );
    }
    ok = _mm256_cmpeq_epi32( _mm256_max_epu32( big, NL_SET( ( 32767 << 5 ) + 15 ) ), NL_SET( ( 32767 << 5 ) + 15 ) );
    ok = _mm256_and_si256( ok, _mm256_cmpgt_epi32( NL_SET( 4096 ), dc ) );
    ok = _mm256_and_si256( _mm256_slli_epi64( ok, 32 ), nlsf2a_stable( A, d ) );

    for( k = 0; k < d; k += 4 ) {
        const __m128i z = _mm_setzero_si128( ), a2 = k + 2 < d ? a[ k + 2 ] : z, a3 = k + 2 < d ? a[ k + 3 ] : z;
        const __m128i l0 = _mm_unpacklo_epi32( a[ k ], a[ k + 1 ] ), h0 = _mm_unpackhi_epi32( a[ k ], a[ k + 1 ] ), l1 = _mm_unpacklo_epi32( a2, a3 ), h1 = _mm_unpackhi_epi32( a2, a3 );
        const __m128 s = _mm_set1_ps( 1.0f / 4096.0f );
        _mm_storeu_ps( &pAR[ 0 ][ k ], _mm_mul_ps( _mm_cvtepi32_ps( _mm_unpacklo_epi64( l0, l1 ) ), s ) );
        _mm_storeu_ps( &pAR[ 1 ][ k ], _mm_mul_ps( _mm_cvtepi32_ps( _mm_unpackhi_epi64( l0, l1 ) ), s ) );
        _mm_storeu_ps( &pAR[ 2 ][ k ], _mm_mul_ps( _mm_cvtepi32_ps( _mm_unpacklo_epi64( h0, h1 ) ), s ) );
        _mm_storeu_ps( &pAR[ 3 ][ k ], _mm_mul_ps( _mm_cvtepi32_ps( _mm_unpackhi_epi64( h0, h1 ) ), s ) );
    }
    return _mm256_movemask_pd( _mm256_castsi256_pd( ok ) );
}

#endif

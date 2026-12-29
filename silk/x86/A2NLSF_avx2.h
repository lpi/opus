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

/* the root search of silk_A2NLSF() for the usual case that all roots are found at the first try.
 *
 * The C walks the cosine table and refines every root where it finds it. But where a root lies only depends on the polynomials at the
 * table's points, not on the refinement of the roots before. So: both polynomials at all points, then the interval of every root, then
 * all roots refined side by side. Integer arithmetic with the C's wrapping throughout. Values sit in the low halves of 64-bit lanes; the
 * high halves never matter.
 *
 * Included by silk/A2NLSF.c only.
 */
#ifndef SILK_A2NLSF_AVX2_H
#define SILK_A2NLSF_AVX2_H

#include <immintrin.h>

/* mask ? a : b, see NLSF_SEL */
#ifdef OPUS_X86_COPY_AVX512
#define A2NLSF_SEL( mask, a, b ) _mm256_ternarylogic_epi32( mask, a, b, 0xCA )
#else
#define A2NLSF_SEL( mask, a, b ) _mm256_blendv_epi8( b, a, mask )
#endif

/* silk_A2NLSF_eval_poly() at sixteen points; coef[ n ] has a coefficient per lane */
static inline __attribute__((always_inline)) void a2nlsf_eval16( __m256i y[ 4 ], const __m256i x_Q16[ 4 ], const __m256i coef[], const opus_int dd )
{
    __m256i y0 = coef[ dd ], y1 = y0, y2 = y0, y3 = y0;
    opus_int n;
#define A2NLSF_STEP( i ) y##i = _mm256_add_epi32( coef[ n ], _mm256_srli_epi64( _mm256_mul_epi32( y##i, x_Q16[ i ] ), 16 ) )
    for( n = dd - 1; n >= 0; n-- ) {
        A2NLSF_STEP( 0 ); A2NLSF_STEP( 1 ); A2NLSF_STEP( 2 ); A2NLSF_STEP( 3 );
    }
#undef A2NLSF_STEP
    y[ 0 ] = y0; y[ 1 ] = y1; y[ 2 ] = y2; y[ 3 ] = y3;
}

/* First k above the given one with a crossing between points k - 1 and k; 0 if there is none */
static OPUS_INLINE opus_int a2nlsf_next( const opus_uint64 bits[ 2 ], const opus_int k )
{
    /* bit j of the 128 is k = j + 1 */
    opus_int w = k >> 6;
    opus_uint64 b;
    if( w > 1 ) return 0;
    b = bits[ w ] >> ( k & 63 ) << ( k & 63 );
    if( b == 0 ) {
        if( w == 1 || bits[ 1 ] == 0 ) return 0;
        b = bits[ 1 ];
        w = 1;
    }
    return 64 * w + (opus_int)_tzcnt_u64( b ) + 1;
}

/* Returns 0, with NLSF[] undefined, if a root is missing */
static opus_int a2nlsf_avx2( opus_int16 *NLSF, opus_int32 P[], opus_int32 Q[], const opus_int d )
{
    const opus_int dd = d >> 1;
    const __m256i zero = _mm256_setzero_si256();
    __m256i     coef[ 3 ][ SILK_MAX_ORDER_LPC / 2 + 1 ];        /* P, Q, and P in the even and Q in the odd lanes */
    opus_int32  v[ 2 ][ LSF_COS_TAB_SZ_FIX + 1 ];
    opus_uint64 bits[ 2 ][ 2 ];
    opus_int32  k_[ 16 ], xlo[ 16 ], ylo[ 16 ], xhi[ 16 ], yhi[ 16 ], ffrac[ 16 ];
    opus_int    h, i, j, k, m, n, root, first, zero_end;

    if( d > 16 ) return 0;

    for( n = 0; n <= dd; n++ ) {
        coef[ 0 ][ n ] = _mm256_set1_epi32( P[ n ] );
        coef[ 1 ][ n ] = _mm256_set1_epi32( Q[ n ] );
        coef[ 2 ][ n ] = _mm256_blend_epi32( coef[ 0 ][ n ], coef[ 1 ][ n ], 0xCC );
    }

    /* Both polynomials at all points of the table, and where they cross zero */
    v[ 0 ][ 0 ] = silk_A2NLSF_eval_poly( P, silk_LSFCosTab_FIX_Q12[ 0 ], dd );
    v[ 1 ][ 0 ] = silk_A2NLSF_eval_poly( Q, silk_LSFCosTab_FIX_Q12[ 0 ], dd );
    {
        opus_uint64 neg[ 2 ][ 2 ] = { { 0, 0 }, { 0, 0 } }, pos[ 2 ][ 2 ] = { { 0, 0 }, { 0, 0 } };
        for( i = 0; i < LSF_COS_TAB_SZ_FIX; i += 16 ) {
            __m256i x[ 4 ], y[ 4 ];
            for( j = 0; j < 4; j++ ) {
                x[ j ] = _mm256_slli_epi64( _mm256_cvtepi16_epi64( _mm_loadl_epi64( (const __m128i *)&silk_LSFCosTab_FIX_Q12[ i + 1 + 4 * j ] ) ), 4 );
            }
            for( h = 0; h < 2; h++ ) {
                __m256i a, b;
                if( dd == 8 ) a2nlsf_eval16( y, x, coef[ h ], 8 );
                else          a2nlsf_eval16( y, x, coef[ h ], dd );
#define A2NLSF_LOW( a, b ) _mm256_permute4x64_epi64( _mm256_castps_si256( _mm256_shuffle_ps( _mm256_castsi256_ps( a ), _mm256_castsi256_ps( b ), 0x88 ) ), 0xD8 )
#define A2NLSF_MASK( a )   ( (opus_uint64)(unsigned)_mm256_movemask_ps( _mm256_castsi256_ps( a ) ) )
                a = A2NLSF_LOW( y[ 0 ], y[ 1 ] );
                b = A2NLSF_LOW( y[ 2 ], y[ 3 ] );
                _mm256_storeu_si256( (__m256i *)&v[ h ][ i + 1 ], a );
                _mm256_storeu_si256( (__m256i *)&v[ h ][ i + 9 ], b );
                neg[ h ][ i >> 6 ] |= ( A2NLSF_MASK( a ) | A2NLSF_MASK( b ) << 8 ) << ( i & 63 );
                pos[ h ][ i >> 6 ] |= ( A2NLSF_MASK( _mm256_cmpgt_epi32( a, zero ) ) | A2NLSF_MASK( _mm256_cmpgt_epi32( b, zero ) ) << 8 ) << ( i & 63 );
#undef A2NLSF_LOW
#undef A2NLSF_MASK
            }
        }
        /* a crossing, as the C tests it with a threshold of 0: not both above and not both below zero */
        for( h = 0; h < 2; h++ ) {
            const opus_uint64 n0 = neg[ h ][ 0 ] << 1 | ( v[ h ][ 0 ] < 0 ), n1 = neg[ h ][ 1 ] << 1 | neg[ h ][ 0 ] >> 63;
            const opus_uint64 p0 = pos[ h ][ 0 ] << 1 | ( v[ h ][ 0 ] > 0 ), p1 = pos[ h ][ 1 ] << 1 | pos[ h ][ 0 ] >> 63;
            bits[ h ][ 0 ] = ~( ( neg[ h ][ 0 ] & n0 ) | ( pos[ h ][ 0 ] & p0 ) );
            bits[ h ][ 1 ] = ~( ( neg[ h ][ 1 ] & n1 ) | ( pos[ h ][ 1 ] & p1 ) );
        }
    }

    /* The interval of every root, alternating between P and Q */
    first = v[ 0 ][ 0 ] < 0;                                /* the first NLSF is zero */
    k = a2nlsf_next( bits[ first ], 0 );
    if( k == 0 ) return 0;
    ylo[ first ] = v[ first ][ k - 1 ];
    for( root = first; ; ) {
        const opus_int32 y = v[ root & 1 ][ k ];
        k_[ root ]  = k;
        xlo[ root ] = silk_LSFCosTab_FIX_Q12[ k - 1 ];
        xhi[ root ] = silk_LSFCosTab_FIX_Q12[ k ];
        yhi[ root ] = y;
        /* a root right at the end of the interval: look for the next one in the next interval */
        zero_end = y == 0;
        if( ++root >= d ) break;
        /* the next one may be in the same interval; its start gets the sign it must have there */
        ylo[ root ] = silk_LSHIFT( 1 - ( root & 2 ), 12 );
        {
            const opus_int32 y1 = v[ root & 1 ][ k ];
            if( !( ylo[ root ] <= 0 ? y1 >= zero_end : y1 <= -zero_end ) ) {
                k = a2nlsf_next( bits[ root & 1 ], k );
                if( k == 0 ) return 0;
                ylo[ root ] = v[ root & 1 ][ k - 1 ];
            }
        }
    }

    /* Binary division of all intervals */
    if( first ) { k_[ 0 ] = xlo[ 0 ] = ylo[ 0 ] = xhi[ 0 ] = yhi[ 0 ] = 0; }
    for( i = d; i < 16; i++ ) xlo[ i ] = ylo[ i ] = xhi[ i ] = yhi[ i ] = 0;
    {
        __m256i xl[ 4 ], yl[ 4 ], xh[ 4 ], yh[ 4 ], f[ 4 ];
#define A2NLSF_WIDE( p ) _mm256_cvtepi32_epi64( _mm_loadu_si128( (const __m128i *)&( p )[ 4 * j ] ) )
        for( j = 0; j < 4; j++ ) {
            xl[ j ] = A2NLSF_WIDE( xlo ); yl[ j ] = A2NLSF_WIDE( ylo );
            xh[ j ] = A2NLSF_WIDE( xhi ); yh[ j ] = A2NLSF_WIDE( yhi );
            f[ j ] = _mm256_set1_epi32( -256 );
        }
#undef A2NLSF_WIDE
        for( m = 0; m < BIN_DIV_STEPS_A2NLSF_FIX; m++ ) {
            __m256i xm[ 4 ], x[ 4 ], ym[ 4 ];
            for( j = 0; j < 4; j++ ) {
                xm[ j ] = _mm256_srai_epi32( _mm256_sub_epi32( _mm256_add_epi32( xl[ j ], xh[ j ] ), _mm256_set1_epi32( -1 ) ), 1 );
                x[ j ] = _mm256_slli_epi32( xm[ j ], 4 );
            }
            if( dd == 8 ) a2nlsf_eval16( ym, x, coef[ 2 ], 8 );
            else          a2nlsf_eval16( ym, x, coef[ 2 ], dd );
            for( j = 0; j < 4; j++ ) {
                /* no crossing: both above or both below zero */
                const __m256i c = _mm256_or_si256( _mm256_and_si256( _mm256_cmpgt_epi32( yl[ j ], zero ), _mm256_cmpgt_epi32( ym[ j ], zero ) ),
                                                   _mm256_srai_epi32( _mm256_and_si256( yl[ j ], ym[ j ] ), 31 ) );
                xh[ j ] = A2NLSF_SEL( c, xh[ j ], xm[ j ] );
                yh[ j ] = A2NLSF_SEL( c, yh[ j ], ym[ j ] );
                xl[ j ] = A2NLSF_SEL( c, xm[ j ], xl[ j ] );
                yl[ j ] = A2NLSF_SEL( c, ym[ j ], yl[ j ] );
                f[ j ] = _mm256_add_epi32( f[ j ], _mm256_and_si256( _mm256_set1_epi32( 128 >> m ), c ) );
            }
        }
        for( j = 0; j < 4; j++ ) {
            const __m256i even = _mm256_setr_epi32( 0, 2, 4, 6, 0, 2, 4, 6 );
#define A2NLSF_NARROW( p, a ) _mm_storeu_si128( (__m128i *)&( p )[ 4 * j ], _mm256_castsi256_si128( _mm256_permutevar8x32_epi32( a, even ) ) )
            A2NLSF_NARROW( ylo, yl[ j ] );
            A2NLSF_NARROW( yhi, yh[ j ] );
            A2NLSF_NARROW( ffrac, f[ j ] );
#undef A2NLSF_NARROW
        }
    }

    /* Interpolate */
    if( first ) NLSF[ 0 ] = 0;
    for( root = first; root < d; root++ ) {
        opus_int32 fr = ffrac[ root ], nom, den;
        if( silk_abs( ylo[ root ] ) < 65536 ) {
            /* Avoid dividing by zero */
            den = ylo[ root ] - yhi[ root ];
            nom = silk_LSHIFT( ylo[ root ], 8 - BIN_DIV_STEPS_A2NLSF_FIX ) + silk_RSHIFT( den, 1 );
            if( den != 0 ) {
                fr += silk_DIV32( nom, den );
            }
        } else {
            /* No risk of dividing by zero because abs(ylo - yhi) >= abs(ylo) >= 65536 */
            fr += silk_DIV32( ylo[ root ], silk_RSHIFT( ylo[ root ] - yhi[ root ], 8 - BIN_DIV_STEPS_A2NLSF_FIX ) );
        }
        NLSF[ root ] = (opus_int16)silk_min_32( silk_LSHIFT( (opus_int32)k_[ root ], 8 ) + fr, silk_int16_MAX );
        silk_assert( NLSF[ root ] >= 0 );
    }
    return 1;
}

#endif

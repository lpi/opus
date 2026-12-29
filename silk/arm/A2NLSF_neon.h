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

/* the root search of silk_A2NLSF() for the usual case that all roots
 * are found at the first try.
 *
 * The C walks the cosine table and refines every root where it finds it. But
 * where a root lies only depends on the polynomials at the table's points, not
 * on the refinement of the roots before. So: both polynomials at all points,
 * then the interval of every root, then all roots refined side by side. Integer
 * arithmetic with the C's wrapping throughout.
 *
 * Included by silk/A2NLSF.c only.
 */
#ifndef SILK_A2NLSF_NEON_H
#define SILK_A2NLSF_NEON_H

#include <arm_neon.h>

/* silk_SMLAWW( a, y, x_Q16 ) */
static OPUS_INLINE int32x4_t a2nlsf_smlaww( const int32x4_t a, const int32x4_t y, const int32x4_t x_Q16 )
{
    const int32x2_t lo = vshrn_n_s64( vmull_s32( vget_low_s32( y ), vget_low_s32( x_Q16 ) ), 16 );
    return vaddq_s32( a, vshrn_high_n_s64( lo, vmull_high_s32( y, x_Q16 ), 16 ) );
}

/* silk_A2NLSF_eval_poly() at sixteen points; coef[ n ] has a coefficient per lane */
static inline __attribute__((always_inline)) void a2nlsf_eval16( int32x4_t y[ 4 ], const int32x4_t x_Q16[ 4 ], const int32x4_t coef[], const opus_int dd )
{
    opus_int i, n;
    for( i = 0; i < 4; i++ ) y[ i ] = coef[ dd ];
    for( n = dd - 1; n >= 0; n-- ) {
        for( i = 0; i < 4; i++ ) y[ i ] = a2nlsf_smlaww( coef[ n ], y[ i ], x_Q16[ i ] );
    }
}

/* P in y[ 0 .. 3 ] and Q in y[ 4 .. 7 ] at sixteen neighbours in the cosine
 * table, which are all >= 0 or all < 0. With x = 1 + r or x = -1 + r, where
 * -1 <= r < 1, ( y * x ) >> 16 is y or -y plus one high half doubling multiply.
 * That saturates for r = -1 and the smallest y only: the caller puts in the
 * values at x = 0 and x = -2 itself. Side by side, the two polynomials fill the
 * time that each step waits for the one before. */
static inline __attribute__((always_inline)) void a2nlsf_table16( int32x4_t y[ 8 ], const opus_int16 x_Q12[ 16 ], const opus_int32 P[], const opus_int32 Q[], const opus_int dd, const opus_int neg )
{
    int32x4_t r[ 4 ];
    opus_int i, n;
    for( i = 0; i < 4; i++ ) {
        r[ i ] = vshlq_n_s32( vaddq_s32( vmovl_s16( vld1_s16( &x_Q12[ 4 * i ] ) ), vdupq_n_s32( neg ? 4096 : -4096 ) ), 19 );
        y[ i ]     = vld1q_dup_s32( &P[ dd ] );
        y[ i + 4 ] = vld1q_dup_s32( &Q[ dd ] );
    }
    for( n = dd - 1; n >= 0; n-- ) {
        const int32x4_t p = vld1q_dup_s32( &P[ n ] ), q = vld1q_dup_s32( &Q[ n ] );
        for( i = 0; i < 8; i++ ) {
            const int32x4_t c = i < 4 ? p : q;
            y[ i ] = vaddq_s32( neg ? vsubq_s32( c, y[ i ] ) : vaddq_s32( c, y[ i ] ), vqdmulhq_s32( y[ i ], r[ i & 3 ] ) );
        }
    }
}

/* The signs of sixteen values, as bytes < 0, 0 or > 0 */
static OPUS_INLINE int8x16_t a2nlsf_signs( const int32x4_t y[ 4 ] )
{
    return vqmovn_high_s16( vqmovn_s16( vqmovn_high_s32( vqmovn_s32( y[ 0 ] ), y[ 1 ] ) ), vqmovn_high_s32( vqmovn_s32( y[ 2 ] ), y[ 3 ] ) );
}

/* a2nlsf_crossing() on signs: one is <= 0 and the other >= 0 */
static OPUS_INLINE uint8x16_t a2nlsf_crossing_signs( const int8x16_t a, const int8x16_t b )
{
    return vandq_u8( vclezq_s8( vminq_s8( a, b ) ), vcgezq_s8( vmaxq_s8( a, b ) ) );
}

/* a zero crossing from a to b, as the C tests it (threshold 0) */
static OPUS_INLINE uint32x4_t a2nlsf_crossing( const int32x4_t a, const int32x4_t b )
{
    return vorrq_u32( vandq_u32( vclezq_s32( a ), vcgezq_s32( b ) ), vandq_u32( vcgezq_s32( a ), vclezq_s32( b ) ) );
}

/* First k above the given one with a crossing between points k - 1 and k; 0 if there is none */
static OPUS_INLINE opus_int a2nlsf_next( const uint64_t bits[ 2 ], const opus_int k )
{
    /* bit j of the 128 is k = j + 1 */
    opus_int w = k >> 6;
    uint64_t b;
    if( w > 1 ) return 0;
    b = bits[ w ] >> ( k & 63 ) << ( k & 63 );
    if( b == 0 ) {
        if( w == 1 || bits[ 1 ] == 0 ) return 0;
        b = bits[ 1 ];
        w = 1;
    }
    return 64 * w + __builtin_ctzll( b ) + 1;
}

/* Returns 0, with NLSF[] undefined, if a root is missing */
static opus_int a2nlsf_neon( opus_int16 *NLSF, const opus_int32 P[], const opus_int32 Q[], const opus_int d )
{
    const opus_int dd = d >> 1;
    static const uint8_t bit_[ 16 ] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint8x16_t bit = vld1q_u8( bit_ );
    int32x4_t PQ[ SILK_MAX_ORDER_LPC / 2 + 1 ];             /* P in lanes 0 and 2, Q in 1 and 3 */
    opus_int32 v[ 2 ][ LSF_COS_TAB_SZ_FIX + 1 ];
    uint64_t bits[ 2 ][ 2 ];
    opus_int32 k_[ 16 ], xlo[ 16 ], ylo[ 16 ], xhi[ 16 ], yhi[ 16 ], ffrac[ 16 ];
    opus_int h, i, j, k, m, n, root, first, zero_end;

    if( d > 16 ) return 0;

    /* Both polynomials at all points of the table, and where they cross zero */
    {
        int8x16_t before[ 2 ];
        bits[ 0 ][ 0 ] = bits[ 0 ][ 1 ] = bits[ 1 ][ 0 ] = bits[ 1 ][ 1 ] = 0;
        for( h = 0; h < 2; h++ ) {
            v[ h ][ 0 ] = silk_A2NLSF_eval_poly( (opus_int32 *)( h ? Q : P ), silk_LSFCosTab_FIX_Q12[ 0 ], dd );
            before[ h ] = vdupq_n_s8( (int8_t)( ( v[ h ][ 0 ] > 0 ) - ( v[ h ][ 0 ] < 0 ) ) );
        }
        for( i = 0; i < LSF_COS_TAB_SZ_FIX; i += 16 ) {
            const opus_int16 *x = &silk_LSFCosTab_FIX_Q12[ i + 1 ];
            int32x4_t y[ 8 ];
            uint8x16_t c[ 2 ], b;
            /* the cosine is 0 in the middle of the table and -2 at the end */
            if( i < LSF_COS_TAB_SZ_FIX / 2 ) {
                if( dd == 8 ) a2nlsf_table16( y, x, P, Q, 8, 0 );
                else          a2nlsf_table16( y, x, P, Q, dd, 0 );
                if( i == LSF_COS_TAB_SZ_FIX / 2 - 16 ) {
                    y[ 3 ] = vsetq_lane_s32( P[ 0 ], y[ 3 ], 3 );
                    y[ 7 ] = vsetq_lane_s32( Q[ 0 ], y[ 7 ], 3 );
                }
            } else {
                if( dd == 8 ) a2nlsf_table16( y, x, P, Q, 8, 1 );
                else          a2nlsf_table16( y, x, P, Q, dd, 1 );
                if( i == LSF_COS_TAB_SZ_FIX - 16 ) {
                    y[ 3 ] = vsetq_lane_s32( silk_A2NLSF_eval_poly( (opus_int32 *)P, x[ 15 ], dd ), y[ 3 ], 3 );
                    y[ 7 ] = vsetq_lane_s32( silk_A2NLSF_eval_poly( (opus_int32 *)Q, x[ 15 ], dd ), y[ 7 ], 3 );
                }
            }
            for( h = 0; h < 2; h++ ) {
                const int8x16_t now = a2nlsf_signs( &y[ 4 * h ] );
                c[ h ] = vandq_u8( a2nlsf_crossing_signs( vextq_s8( before[ h ], now, 15 ), now ), bit );
                before[ h ] = now;
                for( j = 0; j < 4; j++ ) vst1q_s32( &v[ h ][ i + 1 + 4 * j ], y[ 4 * h + j ] );
            }
            b = vpaddq_u8( c[ 0 ], c[ 1 ] ); b = vpaddq_u8( b, b ); b = vpaddq_u8( b, b );
            bits[ 0 ][ i >> 6 ] |= (uint64_t)vgetq_lane_u16( vreinterpretq_u16_u8( b ), 0 ) << ( i & 63 );
            bits[ 1 ][ i >> 6 ] |= (uint64_t)vgetq_lane_u16( vreinterpretq_u16_u8( b ), 1 ) << ( i & 63 );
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
    for( n = 0; n <= dd; n++ ) PQ[ n ] = vreinterpretq_s32_s64( vdupq_n_s64( (int64_t)( (uint64_t)(uint32_t)P[ n ] | (uint64_t)(uint32_t)Q[ n ] << 32 ) ) );
    {
        int32x4_t xl[ 4 ], yl[ 4 ], xh[ 4 ], yh[ 4 ], f[ 4 ];
        for( j = 0; j < 4; j++ ) {
            xl[ j ] = vld1q_s32( &xlo[ 4 * j ] ); yl[ j ] = vld1q_s32( &ylo[ 4 * j ] );
            xh[ j ] = vld1q_s32( &xhi[ 4 * j ] ); yh[ j ] = vld1q_s32( &yhi[ 4 * j ] );
            f[ j ] = vdupq_n_s32( -256 );
        }
        for( m = 0; m < BIN_DIV_STEPS_A2NLSF_FIX; m++ ) {
            int32x4_t xm[ 4 ], x[ 4 ], ym[ 4 ];
            for( j = 0; j < 4; j++ ) {
                xm[ j ] = vrhaddq_s32( xl[ j ], xh[ j ] );
                x[ j ] = vshlq_n_s32( xm[ j ], 4 );
            }
            if( dd == 8 ) a2nlsf_eval16( ym, x, PQ, 8 );
            else          a2nlsf_eval16( ym, x, PQ, dd );
            for( j = 0; j < 4; j++ ) {
                const uint32x4_t c = a2nlsf_crossing( yl[ j ], ym[ j ] );
                xh[ j ] = vbslq_s32( c, xm[ j ], xh[ j ] );
                yh[ j ] = vbslq_s32( c, ym[ j ], yh[ j ] );
                xl[ j ] = vbslq_s32( c, xl[ j ], xm[ j ] );
                yl[ j ] = vbslq_s32( c, yl[ j ], ym[ j ] );
                f[ j ] = vaddq_s32( f[ j ], vbicq_s32( vdupq_n_s32( 128 >> m ), vreinterpretq_s32_u32( c ) ) );
            }
        }
        for( j = 0; j < 4; j++ ) {
            vst1q_s32( &ylo[ 4 * j ], yl[ j ] );
            vst1q_s32( &yhi[ 4 * j ], yh[ j ] );
            vst1q_s32( &ffrac[ 4 * j ], f[ j ] );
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

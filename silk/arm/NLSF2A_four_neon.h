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

/* silk_NLSF2A() of four NLSF vectors, one per lane.
 *
 * Most of it is the stability check: 15 steps, each with a division and each
 * waiting for the one before. Four candidates at once take as long as one.
 *
 * Integer arithmetic with the C's results. A lane where the C would scale the
 * coefficients down, expand the bandwidth, or where a value does not fit the
 * short cut below is not finished here: the caller uses silk_NLSF2A() for it.
 *
 * Static, for the encoder files that have several vectors to convert.
 */
#ifndef SILK_NLSF2A_FOUR_NEON_H
#define SILK_NLSF2A_FOUR_NEON_H

#include <arm_neon.h>
#include "SigProc_FIX.h"
#include "define.h"
#include "tables.h"

/* silk_RSHIFT_ROUND64( silk_SMULL( a, b ), 16 ) */
static OPUS_INLINE int32x4_t nlsf2a_mul_Q16( const int32x4_t a, const int32x4_t b )
{
    return vrshrn_high_n_s64( vrshrn_n_s64( vmull_s32( vget_low_s32( a ), vget_low_s32( b ) ), 16 ), vmull_high_s32( a, b ), 16 );
}

/* silk_NLSF2A_find_poly() */
static OPUS_INLINE void nlsf2a_find_poly( int32x4_t out[], const int32x4_t cLSF[], const opus_int dd )
{
    opus_int k, n;
    out[ 0 ] = vdupq_n_s32( 1 << 16 );
    out[ 1 ] = vnegq_s32( cLSF[ 0 ] );
    for( k = 1; k < dd; k++ ) {
        const int32x4_t f = cLSF[ 2 * k ];
        out[ k + 1 ] = vsubq_s32( vshlq_n_s32( out[ k - 1 ], 1 ), nlsf2a_mul_Q16( f, out[ k ] ) );
        for( n = k; n > 1; n-- ) {
            out[ n ] = vaddq_s32( out[ n ], vsubq_s32( out[ n - 2 ], nlsf2a_mul_Q16( f, out[ n - 1 ] ) ) );
        }
        out[ 1 ] = vsubq_s32( out[ 1 ], f );
    }
}

/* The stability check, silk_LPC_inverse_pred_gain() != 0, by steps */
typedef struct {
    int32x4_t  A[ MAX_LPC_ORDER ], gain_Q30;
    uint32x4_t bad;                             /* lanes where the result is, or may be, 0 */
} nlsf2a_check;

static OPUS_INLINE void nlsf2a_check_open( nlsf2a_check *c, const int32x4_t a_Q12[], const opus_int d )
{
    int32x4_t sum = vdupq_n_s32( 0 );
    opus_int k;
    for( k = 0; k < d; k++ ) {
        sum = vaddq_s32( sum, a_Q12[ k ] );
        c->A[ k ] = vshlq_n_s32( a_Q12[ k ], 12 );
    }
    c->gain_Q30 = vdupq_n_s32( 1 << 30 );
    c->bad = vcgeq_s32( sum, vdupq_n_s32( 4096 ) );
}

/* Steps k = d - 1 .. 0. Mostly one long wait: there is room for other work between them. */
static inline __attribute__((always_inline)) void nlsf2a_check_step( nlsf2a_check *c, const opus_int k )
{
    const int32x4_t limit = vdupq_n_s32( SILK_FIX_CONST( 0.99975, 24 ) ), one_Q30 = vdupq_n_s32( 1 << 30 );
    const int32x4_t min_gain = vdupq_n_s32( SILK_FIX_CONST( 1.0f / MAX_PREDICTION_POWER_GAIN, 30 ) );
    int32x4_t *A = c->A;
    opus_int n;
    {
        const int32x4_t rc_Q31 = vnegq_s32( vshlq_n_s32( A[ k ], 7 ) );
        /* vqdmulh and a shift: silk_SMMUL */
        const int32x4_t mult1_Q30 = vsubq_s32( one_Q30, vshrq_n_s32( vqdmulhq_s32( rc_Q31, rc_Q31 ), 1 ) );
        int32x4_t headrm, b_nrm, h, b_inv, mult2;
        uint32x4_t large = vdupq_n_u32( 0 );

        c->bad = vorrq_u32( c->bad, vcgtq_s32( vabsq_s32( A[ k ] ), limit ) );
        c->gain_Q30 = vshlq_n_s32( vshrq_n_s32( vqdmulhq_s32( c->gain_Q30, mult1_Q30 ), 1 ), 2 );
        c->bad = vorrq_u32( c->bad, vcltq_s32( c->gain_Q30, min_gain ) );
        if( k == 0 ) return;

        /* silk_INVERSE32_varQ( mult1_Q30, mult2Q + 30 ) with mult2Q = 32 - silk_CLZ32( mult1_Q30 ):
         * its last shift is by 0. The float quotient of 2^29 / h is never below the integer
         * ( 2^29 - 1 ) / h and at most one above it. */
        headrm = vsubq_s32( vclzq_s32( mult1_Q30 ), vdupq_n_s32( 1 ) );
        b_nrm = vshlq_s32( mult1_Q30, headrm );
        h = vshrq_n_s32( b_nrm, 16 );
        b_inv = vcvtq_s32_f32( vdivq_f32( vdupq_n_f32( 536870912.0f ), vcvtq_f32_s32( h ) ) );
        b_inv = vaddq_s32( b_inv, vshrq_n_s32( vmlsq_s32( vdupq_n_s32( silk_int32_MAX >> 2 ), b_inv, h ), 31 ) );
        h = vshlq_n_s32( b_inv, 15 );                       /* vqdmulh by it: silk_SMULWW by b_inv */
        mult2 = vshlq_n_s32( vsubq_s32( vdupq_n_s32( 1 << 29 ), vqdmulhq_s32( b_nrm, h ) ), 3 );
        mult2 = vaddq_s32( vshlq_n_s32( b_inv, 16 ), vqdmulhq_s32( mult2, h ) );

        /* ( v * mult2 ) >> mult2Q, rounded, is the rounded high half of 2 * ( v << ( 31 - mult2Q ) ) * mult2
         * if that shift, which is headrm, loses nothing. Then the result fits in 32 bits as well. */
#define NLSF2A_UPDATE( to, a, b ) do {                                                      \
            const int32x4_t v = vqsubq_s32( a, vqrdmulhq_s32( b, rc_Q31 ) );                \
            large = vorrq_u32( large, vreinterpretq_u32_s32( vabsq_s32( v ) ) );            \
            to = vqrdmulhq_s32( vshlq_s32( v, headrm ), mult2 );                             \
        } while( 0 )
        for( n = 0; n < ( k + 1 ) >> 1; n++ ) {
            const int32x4_t t1 = A[ n ], t2 = A[ k - n - 1 ];
            NLSF2A_UPDATE( A[ n ], t1, t2 );
            NLSF2A_UPDATE( A[ k - n - 1 ], t2, t1 );
        }
#undef NLSF2A_UPDATE
        /* | v | < 2 ^ ( 31 - headrm ) */
        c->bad = vorrq_u32( c->bad, vcgtzq_s32( vreinterpretq_s32_u32( vshlq_u32( large, vsubq_s32( headrm, vdupq_n_s32( 31 ) ) ) ) ) );
    }
}

/* NLSF[ k ] and a_Q12[ k ]: coefficient k of the four. Without the stability check: returns the lanes that fit. */
static OPUS_INLINE uint32x4_t nlsf2a_four_convert( int32x4_t a_Q12[ MAX_LPC_ORDER ], const int32x4_t NLSF[ MAX_LPC_ORDER ], const opus_int d )
{
    static const unsigned char ordering16[ 16 ] = { 0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1 };
    static const unsigned char ordering10[ 10 ] = { 0, 9, 6, 3, 4, 5, 8, 1, 2, 7 };
    const unsigned char *ordering = d == 16 ? ordering16 : ordering10;
    int32x4_t cos_LSF[ MAX_LPC_ORDER ], P[ MAX_LPC_ORDER / 2 + 1 ], Q[ MAX_LPC_ORDER / 2 + 1 ];
    uint32x4_t size = vdupq_n_u32( 0 );
    const opus_int dd = d >> 1;
    opus_int k, l;

    celt_assert( d == 10 || d == 16 );
    for( k = 0; k < d; k++ ) {
        opus_int32 at[ 4 ], pair[ 4 ];
        int32x4_t v, cos_val, delta;
        vst1q_s32( at, vshrq_n_s32( NLSF[ k ], 8 ) );
        for( l = 0; l < 4; l++ ) silk_memcpy( &pair[ l ], &silk_LSFCosTab_FIX_Q12[ at[ l ] ], sizeof( pair[ l ] ) );
        v = vld1q_s32( pair );
        cos_val = vshrq_n_s32( vshlq_n_s32( v, 16 ), 16 );
        delta = vsubq_s32( vshrq_n_s32( v, 16 ), cos_val );
        cos_LSF[ ordering[ k ] ] = vrshrq_n_s32( vmlaq_s32( vshlq_n_s32( cos_val, 8 ), delta, vandq_s32( NLSF[ k ], vdupq_n_s32( 255 ) ) ), 4 );
    }
    nlsf2a_find_poly( P, &cos_LSF[ 0 ], dd );
    nlsf2a_find_poly( Q, &cos_LSF[ 1 ], dd );
    for( k = 0; k < dd; k++ ) {
        const int32x4_t p = vaddq_s32( P[ k + 1 ], P[ k ] ), q = vsubq_s32( Q[ k + 1 ], Q[ k ] );
        const int32x4_t a = vnegq_s32( vaddq_s32( q, p ) ), b = vsubq_s32( q, p );
        size = vorrq_u32( size, vorrq_u32( vrshrq_n_u32( vreinterpretq_u32_s32( vabsq_s32( a ) ), 5 ), vrshrq_n_u32( vreinterpretq_u32_s32( vabsq_s32( b ) ), 5 ) ) );
        a_Q12[ k ] = vrshrq_n_s32( a, 5 );
        a_Q12[ d - k - 1 ] = vrshrq_n_s32( b, 5 );
    }
    /* silk_LPC_fit() changes nothing if all fit in 16 bits */
    return vcleq_u32( size, vdupq_n_u32( silk_int16_MAX ) );
}

/* With the check. Returns the lanes that are done. */
static OPUS_INLINE uint32x4_t nlsf2a_four_neon( int32x4_t a_Q12[ MAX_LPC_ORDER ], const int32x4_t NLSF[ MAX_LPC_ORDER ], const opus_int d )
{
    const uint32x4_t fit = nlsf2a_four_convert( a_Q12, NLSF, d );
    nlsf2a_check c;
    opus_int k;
    nlsf2a_check_open( &c, a_Q12, d );
    for( k = d - 1; k >= 0; k-- ) nlsf2a_check_step( &c, k );
    return vbicq_u32( fit, c.bad );
}

#endif

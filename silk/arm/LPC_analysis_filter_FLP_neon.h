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

/* silk_LPC_analysis_filter_FLP(), skewed.
 *
 * The products of one sample are added in order, each addition waiting for the
 * one before, so several output registers must be in work at a time. Going from
 * the end of the signal to its start, one register of input is the next factor
 * of up to four of them, four coefficients apart: a quarter of the loads. Two
 * halves of the signal at once fill the waits.
 *
 * Every sum is the C's as the compilers fuse it: the second product, plus the
 * first, plus the rest in order.
 *
 * Included by silk/float/LPC_analysis_filter_FLP.c only.
 */
#ifndef SILK_LPC_ANALYSIS_FILTER_FLP_NEON_H
#define SILK_LPC_ANALYSIS_FILTER_FLP_NEON_H

#include <arm_neon.h>

/* s += a * c[ l ]. Clang always fuses the C's multiply-adds, gcc only when it
 * optimises. One instruction each, kept in the order written, in which a
 * register comes up again when its last sum is ready: gcc would move them
 * around and copy registers. */
#if defined(__OPTIMIZE__) || defined(__clang__)
/* by way of locals, or gcc keeps the arrays in memory */
#define LAF_MADD( s, a, c, l ) do {                                                                             \
        float32x4_t s_ = s;                                                                                     \
        const float32x4_t a_ = a, c_ = c;                                                                       \
        __asm__ __volatile__( "fmla %0.4s, %1.4s, %2.s[" #l "]" : "+w"( s_ ) : "w"( a_ ), "w"( c_ ) );          \
        s = s_;                                                                                                 \
    } while( 0 )
#define LAF_LOAD( v, p ) do {                                                                                   \
        float32x4_t v_;                                                                                         \
        __asm__ __volatile__( "ldr %q0, %1" : "=w"( v_ ) : "m"( *(const float32x4_t *)( p ) ) );                \
        v = v_;                                                                                                 \
    } while( 0 )
#else
#define LAF_MADD( s, a, c, l ) ( s = vaddq_f32( s, vmulq_laneq_f32( a, c, l ) ) )
#define LAF_LOAD( v, p )       ( v = vld1q_f32( p ) )
#endif

/* Four coefficients further with the outputs from 4 * g on; the oldest one is
 * done after this. t mod 4 is the step's place in the rotation of p[][]. */
static inline __attribute__((always_inline)) void laf_step( float32x4_t p[ 2 ][ 4 ], const float32x4_t c[ 4 ],
    silk_float *r, const silk_float *s, const opus_int hop, const opus_int g, const opus_int t, const opus_int order, const opus_int done )
{
    const opus_int Q = ( order + 3 ) >> 2;
    float32x4_t v[ 2 ], w;
    opus_int h, q;
#define LAF_P( q ) p[ h ][ ( ( q ) + 8 - ( t ) ) & 3 ]
    for( h = 0; h < 2; h++ ) {
        LAF_LOAD( v[ h ], &s[ h * hop + 4 * g - 1 ] );
        for( q = 1; q < Q; q++ ) LAF_MADD( LAF_P( q ), v[ h ], c[ q ], 0 );
    }
    for( h = 0; h < 2; h++ ) {
        LAF_LOAD( w, &s[ h * hop + 4 * g - 2 ] );
        LAF_P( 0 ) = vmulq_laneq_f32( w, c[ 0 ], 1 );
        for( q = 1; q < Q; q++ ) LAF_MADD( LAF_P( q ), w, c[ q ], 1 );
        LAF_MADD( LAF_P( 0 ), v[ h ], c[ 0 ], 0 );
    }
    /* With order 6 or 10 the first output is complete, and this is before the signal */
    if( !( ( order & 3 ) && g == 1 - Q ) ) {
        for( h = 0; h < 2; h++ ) {
            LAF_LOAD( w, &s[ h * hop + 4 * g - 3 ] );
            for( q = 0; 4 * q + 2 < order; q++ ) LAF_MADD( LAF_P( q ), w, c[ q ], 2 );
        }
        for( h = 0; h < 2; h++ ) {
            LAF_LOAD( w, &s[ h * hop + 4 * g - 4 ] );
            for( q = 0; 4 * q + 3 < order; q++ ) LAF_MADD( LAF_P( q ), w, c[ q ], 3 );
        }
    }
    if( done ) {
        for( h = 0; h < 2; h++ ) {
            const opus_int k = h * hop + 4 * ( g + Q - 1 );
            vst1q_f32( &r[ k ], vsubq_f32( vld1q_f32( &s[ k ] ), LAF_P( Q - 1 ) ) );
        }
    }
#undef LAF_P
}

/* Returns the index of the first sample not written */
static inline __attribute__((always_inline)) opus_int lpc_analysis_neon(
    silk_float *r_LPC, const silk_float *PredCoef, const silk_float *signal, const opus_int length, const opus_int order )
{
    const opus_int n = silk_RSHIFT( length - order, 3 );            /* output registers of each half */
    const opus_int first = -( ( ( order + 3 ) >> 2 ) - 1 );         /* the step which ends the first output */
    silk_float coef[ 16 ] = { 0 };
    float32x4_t p[ 2 ][ 4 ], c[ 4 ];
    opus_int g, i;

    if( n < 4 ) return order;

    silk_memcpy( coef, PredCoef, order * sizeof( silk_float ) );
    for( i = 0; i < 4; i++ ) {
        c[ i ] = vld1q_f32( &coef[ 4 * i ] );
        p[ 0 ][ i ] = p[ 1 ][ i ] = vdupq_n_f32( 0 );
    }

    /* The outputs past the end that the first steps work on are never written */
    g = n - 1;
#define LAF_STEP( t, done ) laf_step( p, c, &r_LPC[ order ], &signal[ order ], 4 * n, g, t, order, done )
    for( i = 0; i < -first; i++ ) {
        if( i == 0 )      LAF_STEP( 0, 0 );
        else if( i == 1 ) LAF_STEP( 1, 0 );
        else              LAF_STEP( 2, 0 );
        g--;
    }
    for( ; ; ) {
        LAF_STEP( -first + 0, 1 ); if( --g < first ) break;
        LAF_STEP( -first + 1, 1 ); if( --g < first ) break;
        LAF_STEP( -first + 2, 1 ); if( --g < first ) break;
        LAF_STEP( -first + 3, 1 ); if( --g < first ) break;
    }
#undef LAF_STEP
    return order + 8 * n;
}

#endif

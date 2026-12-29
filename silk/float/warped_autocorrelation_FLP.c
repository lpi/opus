/***********************************************************************
Copyright (c) 2006-2011, Skype Limited. All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
- Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.
- Neither the name of Internet Society, IETF or IETF Trust, nor the
names of specific contributors, may be used to endorse or promote
products derived from this software without specific prior written
permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
***********************************************************************/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "main_FLP.h"

#if defined(OPUS_ARM_NEON_EXACT)
#include <arm_neon.h>

/* the C below, eight samples at a time. Sample n + 1 can start on
 * section i as soon as sample n has left it, so at step t lane k holds sample
 * n + k in section t - k. The operations, their order per state and per C[],
 * and the fused multiply-adds are the C's, so the result is bit-identical. */
#define LANES 8
/* Clang always fuses the C's multiply-adds, gcc only when it optimises; an
 * unoptimised gcc build rounds twice, and so does this. */
#if defined(__OPTIMIZE__) || defined(__clang__)
#define MADD( s, a, b ) vfmaq_f64( s, a, b )
#define MSUB( s, a, b ) vfmsq_f64( s, a, b )
#else
#define MADD( s, a, b ) vaddq_f64( s, vmulq_f64( a, b ) )
#define MSUB( s, a, b ) vsubq_f64( s, vmulq_f64( a, b ) )
#endif
/* Lanes move up by one; lane 0 comes from memory. */
#define SHIFT_IN( d, first, v ) do {                        \
        d##3 = vextq_f64( v##2, v##3, 1 );                  \
        d##2 = vextq_f64( v##1, v##2, 1 );                  \
        d##1 = vextq_f64( v##0, v##1, 1 );                  \
        d##0 = vextq_f64( vld1q_dup_f64( first ), v##0, 1 ); \
    } while( 0 )
/* x: the input of section t - k. C[ t - k ] += in * x */
#define CORR() do {                                         \
        c0 = MADD( cs0, in0, x0 );                          \
        c1 = MADD( cs1, in1, x1 );                          \
        c2 = MADD( cs2, in2, x2 );                          \
        c3 = MADD( cs3, in3, x3 );                          \
    } while( 0 )
/* x: the output of that section; b: state[] before it, a: state[] after it */
#define SECTION( t ) do {                                   \
        SHIFT_IN( a, &state[ (t) + 1 ], x );                \
        SHIFT_IN( cs, &C[ (t) + 1 ], c );                   \
        x0 = MSUB( MADD( b0, w, a0 ), w, x0 );              \
        x1 = MSUB( MADD( b1, w, a1 ), w, x1 );              \
        x2 = MSUB( MADD( b2, w, a2 ), w, x2 );              \
        x3 = MSUB( MADD( b3, w, a3 ), w, x3 );              \
        b0 = a0; b1 = a1; b2 = a2; b3 = a3;                 \
    } while( 0 )
/* Sample n + t + 1 enters section 0 in lane t + 1. */
#define RAMP( t, V, L ) do {                                \
        CORR(); SECTION( t );                               \
        x##V = vcopyq_laneq_f64( x##V, L, in##V, L );       \
    } while( 0 )

static opus_int warped_autocorrelation_neon(
    double *state, double *C, const silk_float *input, const double warping, const opus_int length, const opus_int order )
{
    opus_int n, t;
    const float64x2_t w = vdupq_n_f64( warping );
    for( n = 0; n + LANES <= length; n += LANES ) {
        const float32x4_t lo = vld1q_f32( &input[ n ] ), hi = vld1q_f32( &input[ n + 4 ] );
        const float64x2_t in0 = vcvt_f64_f32( vget_low_f32( lo ) ), in1 = vcvt_high_f64_f32( lo );
        const float64x2_t in2 = vcvt_f64_f32( vget_low_f32( hi ) ), in3 = vcvt_high_f64_f32( hi );
        const float64x2_t zero = vdupq_n_f64( 0 );
        float64x2_t x0 = in0, x1 = zero, x2 = zero, x3 = zero;
        float64x2_t c0 = zero, c1 = zero, c2 = zero, c3 = zero;
        float64x2_t a0, a1, a2, a3, b0, b1, b2, b3, cs0, cs1, cs2, cs3;
        SHIFT_IN( b, &state[ 0 ], x );
        SHIFT_IN( cs, &C[ 0 ], c );
        RAMP( 0, 0, 1 );
        RAMP( 1, 1, 0 );
        RAMP( 2, 1, 1 );
        RAMP( 3, 2, 0 );
        RAMP( 4, 2, 1 );
        RAMP( 5, 3, 0 );
        RAMP( 6, 3, 1 );
        for( t = LANES - 1; t < order + LANES; t++ ) {
            CORR();
            vst1q_lane_f64( &state[ t - ( LANES - 1 ) ], x3, 1 );
            vst1q_lane_f64( &C[     t - ( LANES - 1 ) ], c3, 1 );
            SECTION( t );
        }
    }
    return n;
}
#endif

/* Autocorrelations for a warped frequency axis */
void silk_warped_autocorrelation_FLP(
    silk_float                      *corr,                              /* O    Result [order + 1]                          */
    const silk_float                *input,                             /* I    Input data to correlate                     */
    const silk_float                warping,                            /* I    Warping coefficient                         */
    const opus_int                  length,                             /* I    Length of input                             */
    const opus_int                  order                               /* I    Correlation order (even)                    */
)
{
    opus_int    n, i;
    double      tmp1, tmp2;
#ifdef OPUS_FAST
    double      state[ MAX_SHAPE_LPC_ORDER + 1 + 8 ] = { 0 };
    double      C[     MAX_SHAPE_LPC_ORDER + 1 + 8 ] = { 0 };

    /* Order must be even */
    celt_assert( ( order & 1 ) == 0 );

    n = 0;
#if defined(OPUS_ARM_NEON_EXACT)
    n = warped_autocorrelation_neon( state, C, input, warping, length, order );
#endif
    /* Loop over samples */
    for( ; n < length; n++ ) {
#else
    double      state[ MAX_SHAPE_LPC_ORDER + 1 ] = { 0 };
    double      C[     MAX_SHAPE_LPC_ORDER + 1 ] = { 0 };

    /* Order must be even */
    celt_assert( ( order & 1 ) == 0 );

    /* Loop over samples */
    for( n = 0; n < length; n++ ) {
#endif
        tmp1 = input[ n ];
        /* Loop over allpass sections */
        for( i = 0; i < order; i += 2 ) {
            /* Output of allpass section */
            /* We voluntarily use two multiples instead of factoring the expression to
               reduce the length of the dependency chain (tmp1->tmp2->tmp1... ). */
            tmp2 = state[ i ] + warping * state[ i + 1 ] - warping * tmp1;
            state[ i ] = tmp1;
            C[ i ] += state[ 0 ] * tmp1;
            /* Output of allpass section */
            tmp1 = state[ i + 1 ] + warping * state[ i + 2 ] - warping * tmp2;
            state[ i + 1 ] = tmp2;
            C[ i + 1 ] += state[ 0 ] * tmp2;
        }
        state[ order ] = tmp1;
        C[ order ] += state[ 0 ] * tmp1;
    }

    /* Copy correlations in silk_float output format */
    for( i = 0; i < order + 1; i++ ) {
        corr[ i ] = ( silk_float )C[ i ];
    }
}

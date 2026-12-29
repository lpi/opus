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

/* silk_schur_FLP() for even orders, two steps of the recursion per
 * pass over the arrays and two elements per register: a quarter of the loads
 * and stores. Step k + 1 needs from step k only the elements before and the
 * two that give its reflection coefficient, which are made first. Each value
 * goes through the C's operations.
 *
 * Every pass waits for two divisions, one after the other. silk_k2a_FLP() needs
 * the coefficients one by one, so it can run meanwhile.
 *
 * Included by silk/float/schur_FLP.c and find_pitch_lags_FLP.c.
 */
#ifndef SILK_SCHUR_FLP_NEON_H
#define SILK_SCHUR_FLP_NEON_H

#include <arm_neon.h>

/* Clang always fuses the C's multiply-adds, gcc only when it optimises */
#if defined(__OPTIMIZE__) || defined(__clang__)
#define SCHUR_MADD( s, a, b )  vfmaq_n_f64( s, a, b )
#define SCHUR_MADD1( s, a, b ) __builtin_fma( a, b, s )
#else
#define SCHUR_MADD( s, a, b )  vaddq_f64( s, vmulq_n_f64( a, b ) )
#define SCHUR_MADD1( s, a, b ) ( ( s ) + ( a ) * ( b ) )
#endif

/* Step k of silk_k2a_FLP() */
static OPUS_INLINE void schur_k2a_step( silk_float A[], const silk_float rck, const opus_int k )
{
    opus_int n;
    for( n = 0; n < (k + 1) >> 1; n++ ) {
        const silk_float tmp1 = A[ n ], tmp2 = A[ k - n - 1 ];
        A[ n ]         = tmp1 + tmp2 * rck;
        A[ k - n - 1 ] = tmp2 + tmp1 * rck;
    }
    A[ k ] = -rck;
}

/* A: also the prediction coefficients, unless NULL */
static OPUS_INLINE silk_float schur_neon( silk_float refl_coef[], silk_float A[], const silk_float auto_corr[], const opus_int order )
{
    double C0[ SILK_MAX_ORDER_LPC + 1 ], C1[ SILK_MAX_ORDER_LPC + 1 ];
    opus_int k, n;

    for( k = 0; k <= order; k++ ) C0[ k ] = C1[ k ] = auto_corr[ k ];
    for( k = 0; k < order; k += 2 ) {
        /* c0[ n ] and C1[ n ] are what step k pairs, c0[ n + 1 ] and C1[ n ] what step k + 1 does */
        double *c0 = &C0[ k + 1 ];
        const opus_int len = order - k - 1;                     /* of step k + 1 */
        const double rc0 = -c0[ 0 ] / silk_max_float( C1[ 0 ], 1e-9f );
        const double y0 = SCHUR_MADD1( C1[ 0 ], c0[ 0 ], rc0 ), x1 = SCHUR_MADD1( c0[ 1 ], C1[ 1 ], rc0 );
        /* not -x1: clang would fuse the negation as well, which turns a -0 into 0 */
        const double rc1 = x1 / -silk_max_float( y0, 1e-9f );
        float64x2_t last = vdupq_n_f64( y0 );
        refl_coef[ k ]     = (silk_float)rc0;
        refl_coef[ k + 1 ] = (silk_float)rc1;
        if( A ) schur_k2a_step( A, refl_coef[ k ], k );
        for( n = 0; n < len - 1; n += 2 ) {
            const float64x2_t a = vld1q_f64( &c0[ n + 1 ] ), b = vld1q_f64( &C1[ n + 1 ] );
            const float64x2_t x = SCHUR_MADD( a, b, rc0 ), y = SCHUR_MADD( b, a, rc0 );
            const float64x2_t before = vextq_f64( last, y, 1 );
            vst1q_f64( &c0[ n + 1 ], SCHUR_MADD( x, before, rc1 ) );
            vst1q_f64( &C1[ n ],     SCHUR_MADD( before, x, rc1 ) );
            last = y;
        }
        if( n < len ) {
            const double x = SCHUR_MADD1( c0[ n + 1 ], C1[ n + 1 ], rc0 ), before = vgetq_lane_f64( last, 1 );
            c0[ n + 1 ] = SCHUR_MADD1( x, before, rc1 );
            C1[ n ]     = SCHUR_MADD1( before, x, rc1 );
        }
        if( A ) schur_k2a_step( A, refl_coef[ k + 1 ], k + 1 );
    }
    return (silk_float)C1[ 0 ];
}

#endif

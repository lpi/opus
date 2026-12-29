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

/* NEON for burg.c, bit for bit the C. Only included under OPUS_ARM_NEON_EXACT; everything here is static.
   The product of two floats is exact in double, so in the correlations a fused and a plain multiply-add give the same sum; only the
   order of the additions counts, and it is the C's. The recursion's products are not exact. There each vfmaq/vfmsq stands for a
   multiply-add that gcc fuses in the C. clang fuses only some of them (its vectoriser splits "sum += a * b" into a product and a sum, but
   not in a loop's tail), so with clang the recursion stays C: phones must keep their output too. */
#ifndef BURG_NEON_H
#define BURG_NEON_H

#include <arm_neon.h>

/* r + the products of x and y, summed like silk_inner_product_FLP() */
static double burg_inner_product( double r, const double *x, const double *y, int n )
{
    int i;
    for( i = 0; i < n - 3; i += 4 ) {
        r += x[ i + 0 ] * y[ i + 0 ] + x[ i + 1 ] * y[ i + 1 ] + x[ i + 2 ] * y[ i + 2 ] + x[ i + 3 ] * y[ i + 3 ];
    }
    for( ; i < n; i++ ) r += x[ i ] * y[ i ];
    return r;
}

/* one group of four samples for the lags l and l + 1 */
#define BURG_GROUP( r, l ) do { \
    float64x2_t s_ = vmulq_laneq_f64( vld1q_f64( y + (l) + 1 ), x0, 1 ); \
    s_ = vfmaq_laneq_f64( s_, vld1q_f64( y + (l) + 0 ), x0, 0 ); \
    s_ = vfmaq_laneq_f64( s_, vld1q_f64( y + (l) + 2 ), x1, 0 ); \
    s_ = vfmaq_laneq_f64( s_, vld1q_f64( y + (l) + 3 ), x1, 1 ); \
    r = vaddq_f64( r, s_ ); } while( 0 )

/* xd = x in double, and c[ n ] = inner product of x and x + n for n = 0..16; xd has room for len + 1, len >= 16 */
static void burg_correlation_neon( double *c, double *xd, const float *x_flp, int len )
{
    int i, n, lag;
    const double *x = xd;
    for( i = 0; i < len - 3; i += 4 ) {
        const float32x4_t v = vld1q_f32( &x_flp[ i ] );
        vst1q_f64( &xd[ i + 0 ], vcvt_f64_f32( vget_low_f32( v ) ) );
        vst1q_f64( &xd[ i + 2 ], vcvt_high_f64_f32( v ) );
    }
    for( ; i < len; i++ ) xd[ i ] = x_flp[ i ];
    xd[ len ] = 0; /* read by the last vector of lags, for lag 17 */
    for( lag = 0; lag < 16; lag += 8 ) {
        const int m = ( len - lag - 8 ) & ~3; /* whole groups of the longest of these lags */
        float64x2_t r0 = vdupq_n_f64( 0 ), r1 = r0, r2 = r0, r3 = r0, r4 = r0;
        for( i = 0; i < m; i += 4 ) {
            const float64x2_t x0 = vld1q_f64( &x[ i ] ), x1 = vld1q_f64( &x[ i + 2 ] );
            const double *y = &x[ i + lag ];
            BURG_GROUP( r0, 0 ); BURG_GROUP( r1, 2 ); BURG_GROUP( r2, 4 ); BURG_GROUP( r3, 6 );
            if( lag == 8 ) BURG_GROUP( r4, 8 );
        }
        vst1q_f64( &c[ lag + 0 ], r0 ); vst1q_f64( &c[ lag + 2 ], r1 ); vst1q_f64( &c[ lag + 4 ], r2 ); vst1q_f64( &c[ lag + 6 ], r3 );
        if( lag == 8 ) vst1q_lane_f64( &c[ 16 ], r4, 0 );
        for( n = lag; n < ( lag == 8 ? 17 : 8 ); n++ ) c[ n ] = burg_inner_product( c[ n ], &x[ m ], &x[ m + n ], len - n - m );
    }
}

#if defined(__GNUC__) && !defined(__clang__)
#define BURG_NEON_RECURSION
/* The recursion of silk_burg_analysis() for one subframe and order 16, with the forward and the backward half side by side in the two
   lanes. xd = x in double, c = its correlations, CA0 = CAf[ 0 ] and CAb[ 0 ]. Returns reached_max_gain. The caller's C does everything
   around it: which of those multiply-adds are fused is the compiler's choice, and must stay the one it made for the C. */
static int burg_recursion_neon( double *Af_out, double *CAf_out, double *invGain_out, const float *x, const double *xd, const double *c, double CA0, const float minInvGain, const int len )
{
    int k, n, reached_max_gain = 0;
    double invGain = 1.0f, num, rc, tmp1, a0 = 0;
    double Af_buf[ 2 ][ 16 ];
    double *Af = Af_buf[ 0 ], *Af_new = Af_buf[ 1 ], *Af_tmp;
    float ends[ 2 * 17 ];              /* x[ len - 1 - k ], x[ k ] */
    float64x2_t xe[ 17 ];              /* x[ 16 - k ], x[ len - 17 + k ] */
    float64x2_t C_row[ 16 ];           /* C_last_row[ 15 - k ], C_first_row[ 15 - k ] */
    float64x2_t CA_buf[ 2 ][ 17 ];     /* CAf[ k ], CAb[ k ] */
    float64x2_t *CA = CA_buf[ 0 ], *CA_new = CA_buf[ 1 ], *CA_tmp;

    for( k = 0; k < 16; k++ ) C_row[ 15 - k ] = vdupq_n_f64( c[ k + 1 ] );
    for( k = 0; k < 17; k++ ) {
        ends[ 2 * k + 0 ] = x[ len - 1 - k ];
        ends[ 2 * k + 1 ] = x[ k ];
        xe[ 16 - k ] = vcombine_f64( vld1_f64( &xd[ k ] ), vld1_f64( &xd[ len - 1 - k ] ) );
    }

    CA[ 0 ] = vdupq_n_f64( CA0 );
    for( n = 0; n < 16; n++ ) {
        const float32x2_t e = vld1_f32( &ends[ 2 * n ] );
        const float32x4_t ee = vcombine_f32( e, e );
        float64x2_t t = xe[ 16 - n ], next = vextq_f64( C_row[ 15 - n ], C_row[ 15 - n ], 1 ), nrg, last, ca;

        /* tmp1 and tmp2; a0 = Af[ 0 ], from the register, because the whole recursion waits for this sum */
        if( n > 0 ) t = vfmaq_n_f64( t, xe[ 17 - n ], a0 );
        for( k = 1; k < n; k++ ) t = vfmaq_lane_f64( t, xe[ 17 - n + k ], vld1_f64( &Af[ k ] ), 0 );

        /* Update the first and the last row of the correlation matrix, and with them CAf[ n + 1 ] and CAb[ n + 1 ] */
        for( k = 0; k < n - 1; k += 2 ) {
            const float32x4_t p = vmulq_f32( ee, vld1q_f32( &ends[ 2 * k ] ) );
            const float64x2_t s0 = vsubq_f64( C_row[ 16 - n + k ], vcvt_f64_f32( vget_low_f32( p ) ) );
            const float64x2_t s1 = vsubq_f64( C_row[ 17 - n + k ], vcvt_high_f64_f32( p ) );
            C_row[ 16 - n + k ] = s0;
            C_row[ 17 - n + k ] = s1;
            next = vfmaq_lane_f64( next, s0, vld1_f64( &Af[ k + 0 ] ), 0 );
            next = vfmaq_lane_f64( next, s1, vld1_f64( &Af[ k + 1 ] ), 0 );
        }
        if( k < n ) {
            C_row[ 15 ] = vsubq_f64( C_row[ 15 ], vcvt_f64_f32( vmul_f32( e, vld1_f32( &ends[ 2 * k ] ) ) ) );
            next = vfmaq_lane_f64( next, C_row[ 15 ], vld1_f64( &Af[ k ] ), 0 );
        }

        /* Update C * Af and C * flipud(Af); nominator and denominator for the next order reflection (parcor) coefficient */
        ca = vfmsq_f64( CA[ 0 ], t, xe[ 16 - n ] );
        CA[ 0 ] = ca;
        nrg = ca;
        last = next;
        if( n > 0 ) {
            ca = vfmsq_f64( CA[ 1 ], t, xe[ 17 - n ] );
            CA[ 1 ] = ca;
            nrg = vfmaq_n_f64( nrg, ca, a0 );
            for( k = 1; k < n; k++ ) {
                ca = vfmsq_f64( CA[ k + 1 ], t, xe[ 17 - n + k ] );
                CA[ k + 1 ] = ca;
                nrg = vfmaq_lane_f64( nrg, ca, vld1_f64( &Af[ k ] ), 0 );
            }
            last = vfmaq_n_f64( last, ca, a0 );
            for( k = 1; k < n; k++ ) last = vfmaq_lane_f64( last, CA[ n - k ], vld1_f64( &Af[ k ] ), 0 );
        }
        CA[ n + 1 ] = next;
        num = vgetq_lane_f64( last, 1 );
        celt_sig_assert( vgetq_lane_f64( nrg, 0 ) > 0.0 );
        celt_sig_assert( vgetq_lane_f64( nrg, 1 ) > 0.0 );

        /* Calculate the next order reflection (parcor) coefficient */
        rc = -2.0 * num / ( vgetq_lane_f64( nrg, 0 ) + vgetq_lane_f64( nrg, 1 ) );
        celt_sig_assert( rc > -1.0 && rc < 1.0 );

        /* Update inverse prediction gain */
        tmp1 = invGain * ( 1.0 - rc * rc );
        if( tmp1 <= minInvGain ) {
            rc = sqrt( 1.0 - minInvGain / invGain );
            if( num > 0 ) rc = -rc;
            invGain = minInvGain;
            reached_max_gain = 1;
        } else {
            invGain = tmp1;
        }

        /* Update the AR coefficients */
        a0 = rc;
        if( n > 0 ) {
            a0 = Af[ 0 ] + rc * Af[ n - 1 ];
            Af_new[ 0 ] = a0;
            for( k = 1; k < n; k++ ) Af_new[ k ] = Af[ k ] + rc * Af[ n - 1 - k ];
        }
        Af_new[ n ] = rc;
        Af_tmp = Af; Af = Af_new; Af_new = Af_tmp;
        if( reached_max_gain ) {
            for( k = n + 1; k < 16; k++ ) Af[ k ] = 0.0;
            break;
        }

        /* Update C * Af and C * Ab */
        for( k = 0; k <= n + 1; k++ ) CA_new[ k ] = vfmaq_n_f64( CA[ k ], vextq_f64( CA[ n + 1 - k ], CA[ n + 1 - k ], 1 ), rc );
        CA_tmp = CA; CA = CA_new; CA_new = CA_tmp;
    }

    for( k = 0; k < 16; k++ ) Af_out[ k ] = Af[ k ];
    if( !reached_max_gain ) for( k = 0; k < 17; k++ ) CAf_out[ k ] = vgetq_lane_f64( CA[ k ], 0 );
    *invGain_out = invGain;
    return reached_max_gain;
}
#endif

#endif

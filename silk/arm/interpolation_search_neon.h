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

/* the search for the NLSF interpolation index in silk_find_LPC_FLP()
 * without filtering.
 *
 * The C filters the first half of the frame with every candidate and compares
 * the residual energies. Nothing else is done with them. The energy is also the
 * quadratic form v' * R * v with v = ( 1, -a ) and R the covariance matrix of the
 * signal, which is the same for all candidates and mostly known from Burg's
 * correlations.
 *
 * The C's energy differs from the exact one by the roundings of its filter: in
 * single precision, at most 2 * order + 2 for a sample, so its error e has
 *     | e | <= g * S * | x |,   g = ( 2 * order + 4 ) * 2^-24,  S = sum of | v |
 * as vectors, and the energy is off by at most 2 * | e | * sqrt( E ) + | e |^2.
 * The roundings here, in double, are far below the second term. A comparison
 * closer than that, or with NaN, sends the whole search to the C's way.
 *
 * Included by silk/float/find_LPC_FLP.c only.
 */
#ifndef SILK_INTERPOLATION_SEARCH_NEON_H
#define SILK_INTERPOLATION_SEARCH_NEON_H

#include <arm_neon.h>
#include "arm/burg_modified_neon.h"
#include "arm/NLSF2A_four_neon.h"

#define ISF_N ( MAX_LPC_ORDER + 1 )

/* R[ i ][ j ], j >= i: the sum of x[ n - i ] * x[ n - j ] over samples D .. L - 1 of the first two subframes */
typedef struct {
    double R[ ISF_N ][ ISF_N + 3 ];
    double head[ 2 ][ ISF_N + 3 ], tail[ 2 ][ ISF_N + 3 ];
} isf_covariance;

/* Row 0, and the samples for the others. Returns the energy of both subframes. */
static OPUS_INLINE double isf_covariance_open( isf_covariance *c, const burg_input *b )
{
    const opus_int D = b->D, L = b->subfr_length;
    double from[ ISF_N + 3 ] = { 0 }, nrg;
    float64x2_t e0 = vdupq_n_f64( 0 ), e1 = e0, e2 = e0, e3 = e0;
    opus_int i, j, s;

    for( i = 0; i < 2 * L - 7; i += 8 ) {
        const float64x2_t a = vld1q_f64( &b->x[ i ] ), c = vld1q_f64( &b->x[ i + 2 ] ), d = vld1q_f64( &b->x[ i + 4 ] ), f = vld1q_f64( &b->x[ i + 6 ] );
        e0 = vfmaq_f64( e0, a, a ); e1 = vfmaq_f64( e1, c, c ); e2 = vfmaq_f64( e2, d, d ); e3 = vfmaq_f64( e3, f, f );
    }
    nrg = vaddvq_f64( vaddq_f64( vaddq_f64( e0, e1 ), vaddq_f64( e2, e3 ) ) );
    for( ; i < 2 * L; i++ ) nrg += b->x[ i ] * b->x[ i ];

    /* first row: the correlations without what is before sample D */
    for( s = 0; s < 2; s++ ) {
        const double *x = &b->x[ s * L ];
        double start[ 2 * ISF_N + 2 ] = { 0 };
        for( i = D; i < ISF_N + 3; i++ ) c->head[ s ][ i ] = c->tail[ s ][ i ] = 0;
        for( i = 0; i < D; i++ ) {
            start[ i ] = x[ i ];
            c->head[ s ][ i ] = x[ D - 1 - i ];
            c->tail[ s ][ i ] = x[ L - 1 - i ];
        }
        for( i = 0; i < D; i++ ) {
            const float64x2_t v = vdupq_n_f64( x[ i ] );
            for( j = 0; j < D - i; j += 2 ) vst1q_f64( &from[ j ], vfmaq_f64( vld1q_f64( &from[ j ] ), v, vld1q_f64( &start[ i + j ] ) ) );
        }
    }
    c->R[ 0 ][ 0 ] = nrg - from[ 0 ];
    c->R[ 0 ][ D + 1 ] = 0;                            /* read with the last pair, not used */
    for( j = 1; j <= D; j++ ) c->R[ 0 ][ j ] = b->corr[ 0 ][ j - 1 ] + b->corr[ 1 ][ j - 1 ] - from[ j ];
    return nrg;
}

/* Row i + 1 from row i, down the diagonals: one sample more at the start, one less at the end */
static inline __attribute__((always_inline)) void isf_covariance_row( isf_covariance *c, const opus_int i, const opus_int D )
{
    const float64x2_t h0 = vdupq_n_f64( c->head[ 0 ][ i ] ), h1 = vdupq_n_f64( c->head[ 1 ][ i ] ), t0 = vdupq_n_f64( c->tail[ 0 ][ i ] ), t1 = vdupq_n_f64( c->tail[ 1 ][ i ] );
    opus_int j;
    for( j = i; j < D; j += 2 ) {
        float64x2_t r = vld1q_f64( &c->R[ i ][ j ] ), u;
        u = vfmaq_f64( vmulq_f64( h0, vld1q_f64( &c->head[ 0 ][ j ] ) ), h1, vld1q_f64( &c->head[ 1 ][ j ] ) );
        u = vfmsq_f64( vfmsq_f64( u, t0, vld1q_f64( &c->tail[ 0 ][ j ] ) ), t1, vld1q_f64( &c->tail[ 1 ][ j ] ) );
        r = vaddq_f64( r, u );
        vst1q_f64( &c->R[ i + 1 ][ j + 1 ], r );
    }
}

/* The part of row i of the quadratic form, on and right of the diagonal, for two candidates */
static inline __attribute__((always_inline)) float64x2_t isf_form_row( const isf_covariance *c, float64x2_t v[ ISF_N ][ 2 ], const opus_int h, const opus_int i, const opus_int D )
{
    const double *R = c->R[ i ];
    float64x2_t y0 = vmulq_n_f64( v[ i ][ h ], 0.5 * R[ i ] ), y1 = vdupq_n_f64( 0 );
    opus_int j;
    for( j = i + 1; j < D; j += 2 ) {
        y0 = vfmaq_n_f64( y0, v[ j ][ h ], R[ j ] );
        y1 = vfmaq_n_f64( y1, v[ j + 1 ][ h ], R[ j + 1 ] );
    }
    if( j == D ) y0 = vfmaq_n_f64( y0, v[ j ][ h ], R[ j ] );
    return vmulq_f64( v[ i ][ h ], vaddq_f64( y0, y1 ) );
}

/* The C's search from k = 3 down to 0. Returns the index it chooses (4: none), or -1 if that is not certain.
 * NLSF[ i ] and a_Q12[ i ]: NLSF and coefficient i of the candidates k = 0 .. 3; done: those with valid coefficients.
 * The energies take turns with the steps of the stability check, which mostly wait for each other. */
static opus_int isf_search( int32x4_t a_Q12[ MAX_LPC_ORDER ], opus_uint32 done[ 4 ], const burg_input *b, const int32x4_t NLSF[ MAX_LPC_ORDER ], const silk_float res_nrg )
{
    isf_covariance c;
    nlsf2a_check check;
    double lo[ 4 ], hi[ 4 ], best_lo = res_nrg, best_hi = res_nrg, last_lo = silk_float_MAX, last_hi = silk_float_MAX;
    const opus_int D = b->D;
    const double nrg = isf_covariance_open( &c, b ), g = ( 2 * D + 4 ) / 16777216.0 * sqrt( nrg );
    float64x2_t v[ ISF_N ][ 2 ], S[ 2 ], sum[ 2 ];
    const uint32x4_t fit = nlsf2a_four_convert( a_Q12, NLSF, D );
    opus_int h, i, k, best = 4;

    v[ 0 ][ 0 ] = v[ 0 ][ 1 ] = S[ 0 ] = S[ 1 ] = vdupq_n_f64( 1.0 );
    for( i = 0; i < D; i++ ) {
        const float32x4_t a = vcvtq_n_f32_s32( vnegq_s32( a_Q12[ i ] ), 12 );
        v[ i + 1 ][ 0 ] = vcvt_f64_f32( vget_low_f32( a ) );
        v[ i + 1 ][ 1 ] = vcvt_high_f64_f32( a );
        for( h = 0; h < 2; h++ ) S[ h ] = vaddq_f64( S[ h ], vabsq_f64( v[ i + 1 ][ h ] ) );
    }
    nlsf2a_check_open( &check, a_Q12, D );
    sum[ 0 ] = sum[ 1 ] = vdupq_n_f64( 0 );
    for( i = 0; i < D; i++ ) {
        nlsf2a_check_step( &check, D - 1 - i );
        isf_covariance_row( &c, i, D );
        for( h = 0; h < 2; h++ ) sum[ h ] = vaddq_f64( sum[ h ], isf_form_row( &c, v, h, i, D ) );
    }
    for( h = 0; h < 2; h++ ) sum[ h ] = vaddq_f64( sum[ h ], isf_form_row( &c, v, h, D, D ) );
    vst1q_u32( done, vbicq_u32( fit, check.bad ) );
    for( h = 0; h < 2; h++ ) {
        float64x2_t E = sum[ h ], e, d;
        E = vaddq_f64( E, E );
        e = vmulq_n_f64( S[ h ], g );
        d = vmulq_f64( e, e );
        /* twice the second term, and the C's rounding of the energy to float */
        d = vaddq_f64( vaddq_f64( d, d ), vfmaq_n_f64( vmulq_f64( vaddq_f64( e, e ), vsqrtq_f64( vaddq_f64( E, d ) ) ), E, 1.2e-7 ) );
        vst1q_f64( &lo[ 2 * h ], vsubq_f64( E, d ) );
        vst1q_f64( &hi[ 2 * h ], vaddq_f64( E, d ) );
    }
    /* far from underflow and overflow in the C's floats */
    if( !( nrg > 1e-3 && nrg < 1e25 ) ) return -1;
    for( k = 3; k >= 0; k-- ) {
        if( !done[ k ] ) return -1;
        if( hi[ k ] < best_lo ) {
            best_lo = lo[ k ]; best_hi = hi[ k ];
            best = k;
        } else if( !( lo[ k ] >= best_hi ) ) {
            return -1;
        } else if( lo[ k ] > last_hi ) {
            break;
        } else if( !( hi[ k ] <= last_lo ) ) {
            return -1;
        }
        last_lo = lo[ k ]; last_hi = hi[ k ];
    }
    return best;
}

#endif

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

/* silk_autocorrelation_FLP() for 384 samples and 17 lags, the pitch
 * analysis at 16 kHz, with a quarter fewer products.
 *
 * With e and o the even and the odd samples, and e+ the even ones moved on by one,
 *     r[ 2 j ]     = ee[ j ] + oo[ j ]
 *     r[ 2 j + 1 ] = sum of ( e + o )[ n ] * ( o + e+ )[ n + j ] - ee[ j + 1 ] - oo[ j ]
 * so 26 sums over 192 samples do the work of 34.
 *
 * The roundings are not the C's, but only floats leave. In units of
 * u * r[ 0 ], u = 2^-53, where | e |^2 + | o |^2 = r[ 0 ]:
 *   the C      100   4 for a group of four products, 96 for adding up the groups
 *   ee, oo      52   48 products in each of four sums, and adding those up
 *   e + o ...  110   the same and two rounded factors, of lengths whose
 *                    product is at most 2 * r[ 0 ]
 *   the rest     6
 * together 268. A result counts if everything within 300 rounds to one float.
 *
 * Included by silk/float/autocorrelation_FLP.c only.
 */
#ifndef SILK_AUTOCORRELATION_FLP_NEON_H
#define SILK_AUTOCORRELATION_FLP_NEON_H

#include <arm_neon.h>

#define ACF_LEN  384
#define ACF_HALF ( ACF_LEN / 2 )
#define ACF_LAGS 17

/* s += a * b[ l ]; the order and the registers stay as written */
#define ACF_FMLA( s, a, b, l ) __asm__( "fmla %0.2d, %1.2d, %2.d[" #l "]" : "+w"( s ) : "w"( a ), "w"( b ) )

/* out[ o ] = sum of a[ i ] * b[ i + o ], o < 8, i < len, len a multiple of 4. Sixteen sums, as each waits for its last term. */
static OPUS_INLINE void acf_eight( double out[ 8 ], const double a[], const double b[], const opus_int len )
{
    float64x2_t s0 = vdupq_n_f64( 0 ), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0, s8 = s0, s9 = s0, s10 = s0, s11 = s0, s12 = s0, s13 = s0, s14 = s0, s15 = s0;
    opus_int i;
#define ACF_LOAD( o ) vld1q_f64( &b[ i + ( o ) ] )
    for( i = 0; i < len - 3; i += 4 ) {
        const float64x2_t x = vld1q_f64( &a[ i ] ), y = vld1q_f64( &a[ i + 2 ] );
        const float64x2_t v0 = ACF_LOAD( 0 ), v1 = ACF_LOAD( 1 ), v2 = ACF_LOAD( 2 ), v3 = ACF_LOAD( 3 ), v4 = ACF_LOAD( 4 );
        const float64x2_t v5 = ACF_LOAD( 5 ), v6 = ACF_LOAD( 6 ), v7 = ACF_LOAD( 7 ), v8 = ACF_LOAD( 8 ), v9 = ACF_LOAD( 9 );
        ACF_FMLA( s0, v0, x, 0 );  ACF_FMLA( s1, v2, x, 0 );  ACF_FMLA( s2, v4, x, 0 );  ACF_FMLA( s3, v6, x, 0 );
        ACF_FMLA( s4, v1, x, 1 );  ACF_FMLA( s5, v3, x, 1 );  ACF_FMLA( s6, v5, x, 1 );  ACF_FMLA( s7, v7, x, 1 );
        ACF_FMLA( s8, v2, y, 0 );  ACF_FMLA( s9, v4, y, 0 );  ACF_FMLA( s10, v6, y, 0 ); ACF_FMLA( s11, v8, y, 0 );
        ACF_FMLA( s12, v3, y, 1 ); ACF_FMLA( s13, v5, y, 1 ); ACF_FMLA( s14, v7, y, 1 ); ACF_FMLA( s15, v9, y, 1 );
    }
#undef ACF_LOAD
    vst1q_f64( &out[ 0 ], vaddq_f64( vaddq_f64( s0, s4 ), vaddq_f64( s8, s12 ) ) );
    vst1q_f64( &out[ 2 ], vaddq_f64( vaddq_f64( s1, s5 ), vaddq_f64( s9, s13 ) ) );
    vst1q_f64( &out[ 4 ], vaddq_f64( vaddq_f64( s2, s6 ), vaddq_f64( s10, s14 ) ) );
    vst1q_f64( &out[ 6 ], vaddq_f64( vaddq_f64( s3, s7 ), vaddq_f64( s11, s15 ) ) );
}

/* Returns 0 if a result is not certain; then results[] is undefined. */
static opus_int acf_even_odd( silk_float results[ ACF_LAGS ], const silk_float x[ ACF_LEN ] )
{
    double r[ ACF_LAGS ], bound;
    double e_[ ACF_HALF + 24 ], o_[ ACF_HALF + 24 ], s[ ACF_HALF ], p[ ACF_HALF + 16 ], ee[ 9 ], oo[ 9 ], t[ 8 ], *e = e_ + 8, *o = o_ + 8;
    float64x2_t q0 = vdupq_n_f64( 0 ), q1 = q0, q2 = q0, q3 = q0, ob = q0, eb = q0;
    opus_int i;
    for( i = -8; i < 0; i += 2 ) { vst1q_f64( &e[ i ], q0 ); vst1q_f64( &o[ i ], q0 ); }
    for( i = 0; i < ACF_HALF; i += 4 ) {
        const float32x4x2_t v = vld2q_f32( &x[ 2 * i ] );
        const float64x2_t e0 = vcvt_f64_f32( vget_low_f32( v.val[ 0 ] ) ), e1 = vcvt_high_f64_f32( v.val[ 0 ] ), o0 = vcvt_f64_f32( vget_low_f32( v.val[ 1 ] ) ), o1 = vcvt_high_f64_f32( v.val[ 1 ] );
        /* ob, eb: the two before */
        if( i ) vst1q_f64( &p[ i - 2 ], vaddq_f64( ob, vextq_f64( eb, e0, 1 ) ) );
        vst1q_f64( &p[ i ], vaddq_f64( o0, vextq_f64( e0, e1, 1 ) ) );
        ob = o1; eb = e1;
        q0 = vfmaq_f64( q0, e0, vld1q_f64( &e[ i - 8 ] ) ); q1 = vfmaq_f64( q1, e1, vld1q_f64( &e[ i - 6 ] ) );
        q2 = vfmaq_f64( q2, o0, vld1q_f64( &o[ i - 8 ] ) ); q3 = vfmaq_f64( q3, o1, vld1q_f64( &o[ i - 6 ] ) );
        vst1q_f64( &e[ i ], e0 ); vst1q_f64( &e[ i + 2 ], e1 ); vst1q_f64( &o[ i ], o0 ); vst1q_f64( &o[ i + 2 ], o1 );
        vst1q_f64( &s[ i ], vaddq_f64( e0, o0 ) ); vst1q_f64( &s[ i + 2 ], vaddq_f64( e1, o1 ) );
    }
    ee[ 8 ] = vaddvq_f64( vaddq_f64( q0, q1 ) ); oo[ 8 ] = vaddvq_f64( vaddq_f64( q2, q3 ) );
    q0 = vdupq_n_f64( 0 );
    vst1q_f64( &p[ ACF_HALF - 2 ], vaddq_f64( ob, vextq_f64( eb, q0, 1 ) ) );
    for( i = ACF_HALF; i < ACF_HALF + 16; i += 2 ) { vst1q_f64( &e[ i ], q0 ); vst1q_f64( &o[ i ], q0 ); vst1q_f64( &p[ i ], q0 ); }
    acf_eight( ee, e, e, ACF_HALF );
    acf_eight( oo, o, o, ACF_HALF );
    acf_eight( t, s, p, ACF_HALF );
    for( i = 0; i < 8; i++ ) { r[ 2 * i ] = ee[ i ] + oo[ i ]; r[ 2 * i + 1 ] = t[ i ] - ee[ i + 1 ] - oo[ i ]; }
    r[ 16 ] = ee[ 8 ] + oo[ 8 ];

    /* far from underflow and overflow; false for NaN */
    if( !( r[ 0 ] > 1e-6 && r[ 0 ] < 1e30 ) ) return 0;
    bound = r[ 0 ] * ( 300 / 9007199254740992.0 );
    for( i = 0; i < ACF_LAGS; i++ ) {
        results[ i ] = (silk_float)( r[ i ] - bound );
        if( results[ i ] != (silk_float)( r[ i ] + bound ) ) return 0;
    }
    return 1;
}

#endif

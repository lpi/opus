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

/* silk_corrMatrix_FLP(), silk_corrVector_FLP() and the energy of the
 * target for one subframe of silk_find_LTP_FLP(), in one pass over the samples.
 *
 * With x the five columns' samples and t the target, a sample takes the pairs
 * ( x[ n ], x[ n + 1 ] ), ( x[ n + 2 ], x[ n + 3 ] ) and q = ( x[ n + 4 ], t[ n ] )
 * times x[ n + 4 ] and times t[ n ]. Both factors are lanes of q, too.
 *
 * The order of the sums is not the C's, but only floats leave. For two vectors
 * a and b of L <= 80 samples, in units of 2^-53 * | a | * | b |, the C is off by
 * at most 24 (four in a group, L / 4 groups) and this by 42 (two sums of L / 2
 * terms), so the C's double lies within 100 of the one here. The C makes the
 * other elements of the matrix from the first column by adding differences.
 * Adding the same to a lower and an upper bound keeps them bounds, as rounding
 * is monotonic. If both bounds give the same float, that is the C's.
 *
 * Included by silk/float/find_LTP_FLP.c only.
 */
#ifndef SILK_LTP_CORRELATIONS_NEON_H
#define SILK_LTP_CORRELATIONS_NEON_H

#include <arm_neon.h>

/* s += a * b[ l ]; the order and the registers stay as written */
#define LTC_FMLA( s, a, b, l ) __asm__( "fmla %0.2d, %1.2d, %2.d[" #l "]" : "+w"( s ) : "w"( a ), "w"( b ) )

/* Returns 0 if a result is not certain; then the outputs are undefined. Reads x[ 0 .. L + 3 ] and t[ 0 .. L + 4 ]. */
static OPUS_INLINE opus_int ltp_correlations(
    silk_float XX[ LTP_ORDER * LTP_ORDER ], silk_float xX[ LTP_ORDER ], silk_float *xx, const silk_float x[], const silk_float t[], const opus_int L )
{
    float64x2_t m0 = vdupq_n_f64( 0 ), m1 = m0, m2 = m0, c0 = m0, c1 = m0, c2 = m0, n0 = m0, n1 = m0, n2 = m0, d0 = m0, d1 = m0, d2 = m0;
    float64x2_t v0, v1, b;
    uint32x2_t same = vdup_n_u32( ~0u );
    double r[ 6 ], tt, S, e;
    opus_int i, j, lag;
    const silk_float *ptr1 = &x[ LTP_ORDER - 1 ], *ptr2;

    if( LTP_ORDER != 5 || L > 80 || ( L & 3 ) ) return 0;

    v0 = vcvt_f64_f32( vld1_f32( &x[ 0 ] ) );
    v1 = vcvt_f64_f32( vld1_f32( &x[ 1 ] ) );
    for( i = 0; i < L; i += 4 ) {
        const float32x4_t xa = vld1q_f32( &x[ i + 4 ] ), ta = vld1q_f32( &t[ i ] ), z0 = vzip1q_f32( xa, ta ), z1 = vzip2q_f32( xa, ta );
        const float64x2_t q0 = vcvt_f64_f32( vget_low_f32( z0 ) ), q1 = vcvt_high_f64_f32( z0 ), q2 = vcvt_f64_f32( vget_low_f32( z1 ) ), q3 = vcvt_high_f64_f32( z1 );
        const float64x2_t v2 = vcvt_f64_f32( vld1_f32( &x[ i + 2 ] ) ), v3 = vcvt_f64_f32( vld1_f32( &x[ i + 3 ] ) );
        const float64x2_t v4 = vcvt_f64_f32( vld1_f32( &x[ i + 4 ] ) ), v5 = vcvt_f64_f32( vld1_f32( &x[ i + 5 ] ) );
#define LTC_SAMPLE( a0, a1, a2, b0, b1, b2, v, w, q ) do {                                              \
            LTC_FMLA( a0, v, q, 0 ); LTC_FMLA( a1, w, q, 0 ); LTC_FMLA( a2, q, q, 0 );                  \
            LTC_FMLA( b0, v, q, 1 ); LTC_FMLA( b1, w, q, 1 ); LTC_FMLA( b2, q, q, 1 );                  \
        } while( 0 )
        LTC_SAMPLE( m0, m1, m2, c0, c1, c2, v0, v2, q0 );
        LTC_SAMPLE( n0, n1, n2, d0, d1, d2, v1, v3, q1 );
        LTC_SAMPLE( m0, m1, m2, c0, c1, c2, v2, v4, q2 );
        LTC_SAMPLE( n0, n1, n2, d0, d1, d2, v3, v5, q3 );
#undef LTC_SAMPLE
        v0 = v4;
        v1 = v5;
    }
    /* r[ o ]: x[ n + o ] with x[ n + 4 ], lag 4 - o of the matrix */
    vst1q_f64( &r[ 0 ], vaddq_f64( m0, n0 ) );
    vst1q_f64( &r[ 2 ], vaddq_f64( m1, n1 ) );
    vst1q_f64( &r[ 4 ], vaddq_f64( m2, n2 ) );
    c2 = vaddq_f64( c2, d2 );
    tt = vgetq_lane_f64( c2, 1 );
    for( i = L; i < L + LTP_ORDER; i++ ) tt += t[ i ] * (double)t[ i ];
    /* no column is longer than sqrt( S ) */
    S = r[ 4 ];
    for( i = 0; i < LTP_ORDER - 1; i++ ) S += x[ i ] * (double)x[ i ];
    /* far from underflow and overflow; false for NaN */
    if( !( S > 1e-6 && S < 1e30 && tt > 1e-6 && tt < 1e30 ) ) return 0;

#define LTC_CHECK( f, v ) const float32x2_t f = vcvt_f32_f64( v ); same = vand_u32( same, vceq_f32( f, vrev64_f32( f ) ) )
    /* target */
    e = tt * ( 100 / 9007199254740992.0 );
    {
        LTC_CHECK( f, vsetq_lane_f64( tt + e, vdupq_n_f64( tt - e ), 1 ) );
        *xx = vget_lane_f32( f, 0 );
    }
    /* vector: lag 4 - o at o */
    b = vdupq_n_f64( sqrt( S * tt ) * ( 100 / 9007199254740992.0 ) );
    {
        const float64x2_t a0 = vaddq_f64( c0, d0 ), a1 = vaddq_f64( c1, d1 );
        const float32x4_t lo = vcvt_high_f32_f64( vcvt_f32_f64( vsubq_f64( a0, b ) ), vsubq_f64( a1, b ) );
        const float32x4_t hi = vcvt_high_f32_f64( vcvt_f32_f64( vaddq_f64( a0, b ) ), vaddq_f64( a1, b ) );
        const float32x2_t lo4 = vcvt_f32_f64( vsubq_f64( c2, b ) ), hi4 = vcvt_f32_f64( vaddq_f64( c2, b ) );
        const uint32x4_t eq = vceqq_f32( lo, hi );
        const float32x4_t rev = vrev64q_f32( lo );
        same = vand_u32( same, vand_u32( vget_low_u32( eq ), vget_high_u32( eq ) ) );
        same = vand_u32( same, vdup_lane_u32( vceq_f32( lo4, hi4 ), 0 ) );
        xX[ 0 ] = vget_lane_f32( lo4, 0 );
        vst1q_f32( &xX[ 1 ], vextq_f32( rev, rev, 2 ) );
    }
    /* matrix: the loops of silk_corrMatrix_FLP() with both bounds */
    e = S * ( 100 / 9007199254740992.0 );
    b = vsetq_lane_f64( e, vdupq_n_f64( -e ), 1 );
    {
        float64x2_t energy = vaddq_f64( vdupq_n_f64( r[ 4 ] ), b );
        LTC_CHECK( f, energy );
        matrix_ptr( XX, 0, 0, LTP_ORDER ) = vget_lane_f32( f, 0 );
        for( j = 1; j < LTP_ORDER; j++ ) {
            energy = vaddq_f64( energy, vdupq_n_f64( ptr1[ -j ] * ptr1[ -j ] - ptr1[ L - j ] * ptr1[ L - j ] ) );
            {
                LTC_CHECK( g, energy );
                matrix_ptr( XX, j, j, LTP_ORDER ) = vget_lane_f32( g, 0 );
            }
        }
    }
    ptr2 = &x[ LTP_ORDER - 2 ];
    for( lag = 1; lag < LTP_ORDER; lag++ ) {
        float64x2_t energy = vaddq_f64( vdupq_n_f64( r[ LTP_ORDER - 1 - lag ] ), b );
        LTC_CHECK( f, energy );
        matrix_ptr( XX, lag, 0, LTP_ORDER ) = vget_lane_f32( f, 0 );
        matrix_ptr( XX, 0, lag, LTP_ORDER ) = vget_lane_f32( f, 0 );
        for( j = 1; j < ( LTP_ORDER - lag ); j++ ) {
            energy = vaddq_f64( energy, vdupq_n_f64( ptr1[ -j ] * ptr2[ -j ] - ptr1[ L - j ] * ptr2[ L - j ] ) );
            {
                LTC_CHECK( g, energy );
                matrix_ptr( XX, lag + j, j, LTP_ORDER ) = vget_lane_f32( g, 0 );
                matrix_ptr( XX, j, lag + j, LTP_ORDER ) = vget_lane_f32( g, 0 );
            }
        }
        ptr2--;
    }
#undef LTC_CHECK
    return vget_lane_u32( same, 0 ) != 0 && vget_lane_u32( same, 1 ) != 0;
}

#endif

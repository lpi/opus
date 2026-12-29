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

/* many silk_inner_product_FLP() of one vector with another at
 * consecutive offsets, two offsets per register, on doubles converted once.
 *
 * One inner product adds its groups of four products to the result in order,
 * and each addition waits for the one before, so single calls leave the core
 * idle. Every result here is the same groups, summed by the same fused
 * multiply-adds in the same order: bit-identical.
 *
 * Static, for the files in silk/float that need it.
 */
#ifndef SILK_INNER_PRODUCTS_NEON_H
#define SILK_INNER_PRODUCTS_NEON_H

#include <arm_neon.h>

/* Clang always fuses the C's multiply-adds, gcc only when it optimises; an
 * unoptimised gcc build rounds twice, and so does this. */
#if defined(__OPTIMIZE__) || defined(__clang__)
#define IP_MADD_LANE( s, a, b, l ) vfmaq_laneq_f64( s, a, b, l )
#define IP_MADD1( s, a, b )        __builtin_fma( a, b, s )
#else
#define IP_MADD_LANE( s, a, b, l ) vaddq_f64( s, vmulq_laneq_f64( a, b, l ) )
#define IP_MADD1( s, a, b )        ( ( s ) + ( a ) * ( b ) )
#endif

static OPUS_INLINE void ip_to_double( double *out, const silk_float *in, const opus_int n )
{
    opus_int i;
    for( i = 0; i < n - 3; i += 4 ) {
        const float32x4_t v = vld1q_f32( &in[ i ] );
        vst1q_f64( &out[ i ],     vcvt_f64_f32( vget_low_f32( v ) ) );
        vst1q_f64( &out[ i + 2 ], vcvt_high_f64_f32( v ) );
    }
    for( ; i < n; i++ ) out[ i ] = in[ i ];
}

/* One group of four samples for one pair of offsets: r += the sum of its
 * products; b0 .. b3 hold b[ offset .. offset + 3 ] and one more each */
#define IP_GROUP( r, a01, a23, b0, b1, b2, b3 ) do {    \
        float64x2_t s = vmulq_laneq_f64( b1, a01, 1 );  \
        s = IP_MADD_LANE( s, b0, a01, 0 );              \
        s = IP_MADD_LANE( s, b2, a23, 0 );              \
        s = IP_MADD_LANE( s, b3, a23, 1 );              \
        r = vaddq_f64( r, s );                          \
    } while( 0 )

/* out[ o ] = inner product of a[] and &b[ o ], for o < 2 * P. Reads b[ len + 2 * P - 2 ]. */
static inline __attribute__((always_inline)) void ip_pairs(
    double out[], const double a[], const double b[], const opus_int len, const opus_int P )
{
    float64x2_t r0 = vdupq_n_f64( 0 ), r1 = r0, r2 = r0, r3 = r0;
    opus_int i = 0;
#define IP_LOAD( o ) vld1q_f64( &b[ i + ( o ) ] )
    if( P == 4 && len >= 20 ) {
        /* Ten registers hold b[ i .. i + 9 ] and one more each. Six of them serve
         * the next group as well; the names are back after five groups. */
        float64x2_t v0 = IP_LOAD( 0 ), v1 = IP_LOAD( 1 ), v2 = IP_LOAD( 2 ), v3 = IP_LOAD( 3 ), v4 = IP_LOAD( 4 ), v5 = IP_LOAD( 5 ), v6, v7, v8, v9;
#define IP_FOUR( g, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9 ) do {                                               \
            const float64x2_t a01 = vld1q_f64( &a[ i + 4 * g ] ), a23 = vld1q_f64( &a[ i + 4 * g + 2 ] );       \
            v6 = IP_LOAD( 4 * g + 6 ); v7 = IP_LOAD( 4 * g + 7 ); v8 = IP_LOAD( 4 * g + 8 ); v9 = IP_LOAD( 4 * g + 9 ); \
            IP_GROUP( r0, a01, a23, v0, v1, v2, v3 );                                                           \
            IP_GROUP( r1, a01, a23, v2, v3, v4, v5 );                                                           \
            IP_GROUP( r2, a01, a23, v4, v5, v6, v7 );                                                           \
            IP_GROUP( r3, a01, a23, v6, v7, v8, v9 );                                                           \
        } while( 0 )
        for( ; i < len - 19; i += 20 ) {
            IP_FOUR( 0, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9 );
            IP_FOUR( 1, v4, v5, v6, v7, v8, v9, v0, v1, v2, v3 );
            IP_FOUR( 2, v8, v9, v0, v1, v2, v3, v4, v5, v6, v7 );
            IP_FOUR( 3, v2, v3, v4, v5, v6, v7, v8, v9, v0, v1 );
            IP_FOUR( 4, v6, v7, v8, v9, v0, v1, v2, v3, v4, v5 );
        }
#undef IP_FOUR
    }
    for( ; i < len - 3; i += 4 ) {
        const float64x2_t a01 = vld1q_f64( &a[ i ] ), a23 = vld1q_f64( &a[ i + 2 ] );
        IP_GROUP( r0, a01, a23, IP_LOAD( 0 ), IP_LOAD( 1 ), IP_LOAD( 2 ), IP_LOAD( 3 ) );
        if( P > 1 ) IP_GROUP( r1, a01, a23, IP_LOAD( 2 ), IP_LOAD( 3 ), IP_LOAD( 4 ), IP_LOAD( 5 ) );
        if( P > 2 ) IP_GROUP( r2, a01, a23, IP_LOAD( 4 ), IP_LOAD( 5 ), IP_LOAD( 6 ), IP_LOAD( 7 ) );
        if( P > 3 ) IP_GROUP( r3, a01, a23, IP_LOAD( 6 ), IP_LOAD( 7 ), IP_LOAD( 8 ), IP_LOAD( 9 ) );
    }
    for( ; i < len; i++ ) {
        const float64x2_t a0 = vld1q_dup_f64( &a[ i ] );
        r0 = IP_MADD_LANE( r0, IP_LOAD( 0 ), a0, 0 );
        if( P > 1 ) r1 = IP_MADD_LANE( r1, IP_LOAD( 2 ), a0, 0 );
        if( P > 2 ) r2 = IP_MADD_LANE( r2, IP_LOAD( 4 ), a0, 0 );
        if( P > 3 ) r3 = IP_MADD_LANE( r3, IP_LOAD( 6 ), a0, 0 );
    }
#undef IP_LOAD
    vst1q_f64( &out[ 0 ], r0 );
    if( P > 1 ) vst1q_f64( &out[ 2 ], r1 );
    if( P > 2 ) vst1q_f64( &out[ 4 ], r2 );
    if( P > 3 ) vst1q_f64( &out[ 6 ], r3 );
}
#undef IP_GROUP

/* out[ o ] for o < n, all of length len. If n is odd it also writes out[ n ]
 * and reads one double more of b[]. */
static OPUS_INLINE void ip_offsets( double out[], const double a[], const double b[], const opus_int len, const opus_int n )
{
    opus_int o;
    for( o = 0; o < n - 6; o += 8 ) ip_pairs( &out[ o ], a, &b[ o ], len, 4 );
    if( o < n - 4 )      ip_pairs( &out[ o ], a, &b[ o ], len, 3 );
    else if( o < n - 2 ) ip_pairs( &out[ o ], a, &b[ o ], len, 2 );
    else if( o < n )     ip_pairs( &out[ o ], a, &b[ o ], len, 1 );
}

/* out[ o ] = inner product of x[ 0 .. len - first - o ) and &x[ first + o ], for
 * o < n: an autocorrelation. Every length differs, so the end of each is done
 * on its own. Same extra output as above; reads one double after x[ len - 1 ]. */
static OPUS_INLINE void ip_autocorr( double out[], const double x[], const opus_int len, const opus_int first, const opus_int n )
{
    opus_int o, k;
    for( o = 0; o < n; o += 8 ) {
        const opus_int m = silk_min_int( n - o, 8 );
        const opus_int common = silk_max_int( len - first - o - m + 1, 0 ) & ~3;
        ip_offsets( &out[ o ], x, &x[ first + o ], common, m );
        for( k = o; k < o + m; k++ ) {
            const double *b = &x[ first + k ];
            const opus_int l = len - first - k;
            double r = out[ k ];
            opus_int i;
            for( i = common; i < l - 3; i += 4 ) {
                double s = x[ i + 1 ] * b[ i + 1 ];
                s = IP_MADD1( s, x[ i ], b[ i ] );
                s = IP_MADD1( s, x[ i + 2 ], b[ i + 2 ] );
                s = IP_MADD1( s, x[ i + 3 ], b[ i + 3 ] );
                r += s;
            }
            for( ; i < l; i++ ) r = IP_MADD1( r, x[ i ], b[ i ] );
            out[ k ] = r;
        }
    }
}

#endif

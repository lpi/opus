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

/* many silk_inner_product_FLP() of one vector with another at consecutive offsets, four offsets per register, on doubles
 * converted once.
 *
 * One inner product adds its groups of four products to the result in order, and each addition waits for the one before, so single calls
 * leave the core idle. Every result here is the same groups, summed in the same order: bit-identical. The vectors must come from floats
 * (ip_to_double()): the product of two is then exact in a double, so adding it can be one fused operation, which is why these have the FMA
 * flag that the rest of the copy must not have.
 *
 * Static, for the files in silk/float that need it.
 */
#ifndef SILK_INNER_PRODUCTS_AVX2_H
#define SILK_INNER_PRODUCTS_AVX2_H

#include <immintrin.h>

/* Results are made in fours: what the functions below write and read past the end */
#define IP_PAD 3

/* n values and IP_PAD zeros */
static OPUS_INLINE void ip_to_double( double *out, const silk_float *in, const opus_int n )
{
    opus_int i;
    for( i = 0; i < n - 3; i += 4 ) _mm256_storeu_pd( &out[ i ], _mm256_cvtps_pd( _mm_loadu_ps( &in[ i ] ) ) );
    for( ; i < n; i++ ) out[ i ] = in[ i ];
    for( ; i < n + IP_PAD; i++ ) out[ i ] = 0;
}

#define IP_FMA static __attribute__((noinline, unused, target("fma")))

/* out[ o ] = inner product of a[] and &b[ o ], for o < 4 * P */
static inline __attribute__((always_inline, target("fma"))) void ip_quads( double out[], const double a[], const double b[], const opus_int len, const opus_int P )
{
    __m256d r0 = _mm256_setzero_pd(), r1 = r0, r2 = r0;
    opus_int i;
#define IP_B( j, p ) _mm256_loadu_pd( &b[ i + (j) + 4 * (p) ] )
#define IP_GROUP( p ) r##p = _mm256_add_pd( r##p, _mm256_fmadd_pd( a3, IP_B( 3, p ), _mm256_fmadd_pd( a2, IP_B( 2, p ), \
        _mm256_fmadd_pd( a1, IP_B( 1, p ), _mm256_mul_pd( a0, IP_B( 0, p ) ) ) ) ) )
    for( i = 0; i < len - 3; i += 4 ) {
        const __m256d a0 = _mm256_broadcast_sd( &a[ i ] ),     a1 = _mm256_broadcast_sd( &a[ i + 1 ] );
        const __m256d a2 = _mm256_broadcast_sd( &a[ i + 2 ] ), a3 = _mm256_broadcast_sd( &a[ i + 3 ] );
        IP_GROUP( 0 );
        if( P > 1 ) IP_GROUP( 1 );
        if( P > 2 ) IP_GROUP( 2 );
    }
    for( ; i < len; i++ ) {
        const __m256d a0 = _mm256_broadcast_sd( &a[ i ] );
        r0 = _mm256_fmadd_pd( a0, IP_B( 0, 0 ), r0 );
        if( P > 1 ) r1 = _mm256_fmadd_pd( a0, IP_B( 0, 1 ), r1 );
        if( P > 2 ) r2 = _mm256_fmadd_pd( a0, IP_B( 0, 2 ), r2 );
    }
#undef IP_GROUP
#undef IP_B
    _mm256_storeu_pd( &out[ 0 ], r0 );
    if( P > 1 ) _mm256_storeu_pd( &out[ 4 ], r1 );
    if( P > 2 ) _mm256_storeu_pd( &out[ 8 ], r2 );
}

/* out[ o ] for o < n, all of length len; writes and reads up to IP_PAD more */
IP_FMA void ip_offsets( double out[], const double a[], const double b[], const opus_int len, const opus_int n )
{
    opus_int o;
    for( o = 0; o < n - 8; o += 12 ) ip_quads( &out[ o ], a, &b[ o ], len, 3 );
    if( o < n - 4 )  ip_quads( &out[ o ], a, &b[ o ], len, 2 );
    else if( o < n ) ip_quads( &out[ o ], a, &b[ o ], len, 1 );
}

/* out[ o ] = inner product of x[ 0 .. len - first - o ) and &x[ first + o ], for o < n: an autocorrelation. Every length differs, so the
 * end of each is done on its own. Same extra output as above; reads up to IP_PAD doubles after x[ len - 1 ]. */
IP_FMA void ip_autocorr( double out[], const double x[], const opus_int len, const opus_int first, const opus_int n )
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
                r += __builtin_fma( x[ i + 3 ], b[ i + 3 ], __builtin_fma( x[ i + 2 ], b[ i + 2 ], __builtin_fma( x[ i + 1 ], b[ i + 1 ], x[ i ] * b[ i ] ) ) );
            }
            for( ; i < l; i++ ) r = __builtin_fma( x[ i ], b[ i ], r );
            out[ k ] = r;
        }
    }
}

/* silk_energy_FLP() of four blocks of n values, one a lane. A square of a float is exact in a double, so adding it can be one operation. */
IP_FMA void ip_energy4( double out[ 4 ], const silk_float *const x[ 4 ], const opus_int n )
{
    __m256d r = _mm256_setzero_pd();
    opus_int i;
    for( i = 0; i < n - 3; i += 4 ) {
        const __m256 a = _mm256_loadu2_m128( &x[ 2 ][ i ], &x[ 0 ][ i ] ), b = _mm256_loadu2_m128( &x[ 3 ][ i ], &x[ 1 ][ i ] );
        /* x0 x1 of samples 0, 1 | x2 x3 of samples 0, 1; the same of samples 2, 3 */
        const __m256i order = _mm256_setr_epi32( 0, 1, 4, 5, 2, 3, 6, 7 );
        const __m256 l = _mm256_permutevar8x32_ps( _mm256_unpacklo_ps( a, b ), order ), h = _mm256_permutevar8x32_ps( _mm256_unpackhi_ps( a, b ), order );
        const __m256d d0 = _mm256_cvtps_pd( _mm256_castps256_ps128( l ) ), d1 = _mm256_cvtps_pd( _mm256_extractf128_ps( l, 1 ) );
        const __m256d d2 = _mm256_cvtps_pd( _mm256_castps256_ps128( h ) ), d3 = _mm256_cvtps_pd( _mm256_extractf128_ps( h, 1 ) );
        r = _mm256_add_pd( r, _mm256_fmadd_pd( d3, d3, _mm256_fmadd_pd( d2, d2, _mm256_fmadd_pd( d1, d1, _mm256_mul_pd( d0, d0 ) ) ) ) );
    }
    for( ; i < n; i++ ) {
        const __m256d d = _mm256_cvtps_pd( _mm_setr_ps( x[ 0 ][ i ], x[ 1 ][ i ], x[ 2 ][ i ], x[ 3 ][ i ] ) );
        r = _mm256_fmadd_pd( d, d, r );
    }
    _mm256_storeu_pd( out, r );
}
#undef IP_FMA

#endif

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

/* the pair of first-order allpass filters of silk_resampler_down2() and silk_ana_filt_bank_1(), one filter for the even input samples
 * and one for the odd ones, whose outputs are added and subtracted.
 *
 * With 32-bit integers a step waits for a subtraction, a multiplication, a shift and an addition. Here what goes from step to step is
 * v[n] = in[n] - S[n]:
 *     v[n+1] = in[n+1] - in[n] - ( v[n] * c >> 16 )
 * is one fused multiply-add of doubles, for both filters at once. It is integer arithmetic and exact, as NSQ4_CHAIN in NSQ_del_dec_avx2.h: v goes
 * along as C + v, which is a double from 2^52 to 2^53, so an integer, and MXCSR rounds up, which is what minus a product rounded down needs:
 *     C + v[n+1] = E + in[n+1] - in[n] - ( C + v[n] ) * c / 2^16,    E = C + C * c / 2^16.
 * The low half of C's bits is 0, so v can be read there. The output is S[n] + ( v[n] * c >> 16 ) = in[n+1] - v[n] - v[n+1].
 *
 * Range: the input is in Q10, below 2^25, and the filters' states with it below 2^28 for c < 0.65: nothing wraps in the C either.
 */
#ifndef ALLPASS_AVX2_H
#define ALLPASS_AVX2_H

#include <immintrin.h>

#define ALLPASS_C    ( (opus_uint64)9 << 49 )
#define ALLPASS_BITS ( (opus_uint64)0x432 << 52 )      /* the bits of the double n are n + this */

typedef struct {
    __m256i x, v;       /* the input and v of four steps, the last four */
    __m128d r;
} allpass_state;

typedef struct {
    __m256d c;          /* c1 : c0 */
    __m256i E;
    opus_int32 c0, c1;
} allpass_coef;

#define ALLPASS_INLINE static inline __attribute__(( always_inline, target( "fma" ) ))

/* Even and odd coefficients c0 and c1 (Q16) */
ALLPASS_INLINE allpass_coef allpass_coefs( opus_int32 c0, opus_int32 c1 )
{
    allpass_coef c;
    c.c = _mm256_broadcast_pd( &(const __m128d){ c0 / 65536.0, c1 / 65536.0 } );
    c.E = _mm256_add_epi64( _mm256_set1_epi64x( ALLPASS_C + ALLPASS_BITS ),
        _mm256_setr_epi64x( ( ALLPASS_C >> 16 ) * c0, ( ALLPASS_C >> 16 ) * c1, ( ALLPASS_C >> 16 ) * c0, ( ALLPASS_C >> 16 ) * c1 ) );
    c.c0 = c0; c.c1 = c1;
    return c;
}

ALLPASS_INLINE void allpass_start( allpass_state *s, const opus_int16 *in, const opus_int32 S[ 2 ] )
{
    s->x = _mm256_slli_epi32( _mm256_cvtepi16_epi32( _mm_loadu_si128( (const __m128i *)in ) ), 10 );
    s->r = _mm_castsi128_pd( _mm_add_epi64( _mm_set1_epi64x( ALLPASS_C + ALLPASS_BITS ),
        _mm_cvtepi32_epi64( _mm_sub_epi32( _mm256_castsi256_si128( s->x ), _mm_loadl_epi64( (const __m128i *)S ) ) ) ) );
    s->v = _mm256_broadcastq_epi64( _mm_shuffle_epi32( _mm_castpd_si128( s->r ), 0x88 ) );
}

/* Four steps: reads in[ 0 .. 9 ]; sum and, unless NULL, diff get odd + even and odd - even */
ALLPASS_INLINE void allpass_four( allpass_state *s, const allpass_coef *k, const opus_int16 *in, opus_int16 *sum, opus_int16 *diff )
{
    const __m128d c  = _mm256_castpd256_pd128( k->c );
    const __m256i x1 = _mm256_slli_epi32( _mm256_cvtepi16_epi32( _mm_loadu_si128( (const __m128i *)&in[ 2 ] ) ), 10 );
    const __m256i d  = _mm256_sub_epi32( x1, _mm256_slli_epi32( _mm256_cvtepi16_epi32( _mm_loadu_si128( (const __m128i *)in ) ), 10 ) );
    const __m256i a0 = _mm256_add_epi64( k->E, _mm256_cvtepi32_epi64( _mm256_castsi256_si128( d ) ) );
    const __m256i a1 = _mm256_add_epi64( k->E, _mm256_cvtepi32_epi64( _mm256_extracti128_si256( d, 1 ) ) );
    const __m128d r1 = _mm_fnmadd_pd( s->r, c, _mm_castsi128_pd( _mm256_castsi256_si128( a0 ) ) );
    const __m128d r2 = _mm_fnmadd_pd( r1, c, _mm_castsi128_pd( _mm256_extracti128_si256( a0, 1 ) ) );
    const __m128d r3 = _mm_fnmadd_pd( r2, c, _mm_castsi128_pd( _mm256_castsi256_si128( a1 ) ) );
    const __m128d r4 = _mm_fnmadd_pd( r3, c, _mm_castsi128_pd( _mm256_extracti128_si256( a1, 1 ) ) );
    const __m256i v  = _mm256_castps_si256( _mm256_shuffle_ps( _mm256_insertf128_ps( _mm256_castps128_ps256( _mm_castpd_ps( r1 ) ), _mm_castpd_ps( r3 ), 1 ),
                                                               _mm256_insertf128_ps( _mm256_castps128_ps256( _mm_castpd_ps( r2 ) ), _mm_castpd_ps( r4 ), 1 ), 0x88 ) );
    __m256i t, u;
    __m128i o;
    t = _mm256_sub_epi32( _mm256_sub_epi32( x1, v ), _mm256_alignr_epi8( v, _mm256_permute2x128_si256( s->v, v, 0x21 ), 8 ) );
    u = _mm256_shuffle_epi32( t, 0xF5 );                                                    /* the odd filter's outputs in both places */
    t = _mm256_blend_epi32( _mm256_add_epi32( u, t ), _mm256_sub_epi32( u, _mm256_shuffle_epi32( t, 0xA0 ) ), 0xAA );
    t = _mm256_srai_epi32( _mm256_add_epi32( t, _mm256_set1_epi32( 1 << 10 ) ), 11 );
    t = _mm256_permute4x64_epi64( _mm256_packs_epi32( t, t ), 0x08 );
    o = _mm_shuffle_epi8( _mm256_castsi256_si128( t ), _mm_setr_epi8( 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15 ) );
    _mm_storel_epi64( (__m128i *)sum, o );
    if( diff != NULL ) _mm_storeh_pd( (double *)diff, _mm_castsi128_pd( o ) );
    s->x = x1; s->v = v; s->r = r4;
}

/* S = in - v, and the steps from k to n one at a time, as the C */
ALLPASS_INLINE void allpass_end( const allpass_state *s, const allpass_coef *c, opus_int32 S[ 2 ], const opus_int16 *in, opus_int16 *sum, opus_int16 *diff, opus_int k, opus_int n )
{
    _mm_storel_epi64( (__m128i *)S, _mm_sub_epi32( _mm_unpackhi_epi64( _mm256_extracti128_si256( s->x, 1 ), _mm_setzero_si128( ) ),
                                                   _mm_shuffle_epi32( _mm_castpd_si128( s->r ), 0x88 ) ) );
    for( ; k < n; k++ ) {
        const opus_int32 i0 = silk_LSHIFT( (opus_int32)in[ 2 * k ], 10 ), i1 = silk_LSHIFT( (opus_int32)in[ 2 * k + 1 ], 10 );
        const opus_int32 X0 = (opus_int32)( (opus_int64)( i0 - S[ 0 ] ) * c->c0 >> 16 ), X1 = (opus_int32)( (opus_int64)( i1 - S[ 1 ] ) * c->c1 >> 16 );
        const opus_int32 o0 = S[ 0 ] + X0, o1 = S[ 1 ] + X1;
        S[ 0 ] = i0 + X0; S[ 1 ] = i1 + X1;
        sum[ k ] = (opus_int16)silk_SAT16( silk_RSHIFT_ROUND( o1 + o0, 11 ) );
        if( diff != NULL ) diff[ k ] = (opus_int16)silk_SAT16( silk_RSHIFT_ROUND( o1 - o0, 11 ) );
    }
}

/* Returns how many of the n steps were done: the last ones are left. in and sum may be the same. */
static __attribute__(( noinline, unused, target( "fma" ) )) opus_int silk_allpass_pair(
    const opus_int16 *in, opus_int32 S[ 2 ], opus_int16 *sum, opus_int16 *diff, opus_int n, opus_int32 c0, opus_int32 c1 )
{
    const allpass_coef c = allpass_coefs( c0, c1 );
    const unsigned csr = _mm_getcsr( );
    allpass_state s;
    opus_int k;
    if( n < 5 ) return 0;
    _mm_setcsr( ( csr & ~_MM_ROUND_MASK ) | _MM_ROUND_UP );
    allpass_start( &s, in, S );
    if( diff != NULL ) for( k = 0; k < n - 4; k += 4 ) allpass_four( &s, &c, &in[ 2 * k ], &sum[ k ], &diff[ k ] );
    else               for( k = 0; k < n - 4; k += 4 ) allpass_four( &s, &c, &in[ 2 * k ], &sum[ k ], NULL );
    allpass_end( &s, &c, S, in, sum, diff, k, k );
    _mm_setcsr( csr );
    return k;
}

/* Two or three filters in a row, each on the sums of the one before, n steps in the first and half as many in each next, all of them (n >= 24 and
 * a multiple of 2 or 4). A step waits for the one before it only, so the filters run at the same time, each some steps behind the one that feeds it:
 * far enough that its input has mostly left the store buffer. lo may all be the same array, and the same as in. */
ALLPASS_INLINE void allpass_cascade( const opus_int levels, const opus_int high,
    const opus_int16 *in, opus_int32 *const S[ 3 ], opus_int16 *const lo[ 3 ], opus_int16 *const hi[ 3 ], opus_int n, opus_int32 c0, opus_int32 c1 )
{
    const allpass_coef c = allpass_coefs( c0, c1 );
    const unsigned csr = _mm_getcsr( );
    const opus_int n1 = n >> 1, n2 = n >> 2;
    allpass_state s0, s1, s2;
    opus_int k0, k1 = 0, k2 = 0;
#define ALLPASS_FOUR( s, k, from, l ) ( allpass_four( &s, &c, &( from )[ 2 * k ], &lo[ l ][ k ], high ? &hi[ l ][ k ] : NULL ), k += 4 )
    _mm_setcsr( ( csr & ~_MM_ROUND_MASK ) | _MM_ROUND_UP );
    allpass_start( &s0, in, S[ 0 ] );
    for( k0 = 0; k0 < 16; ) ALLPASS_FOUR( s0, k0, in, 0 );
    allpass_start( &s1, lo[ 0 ], S[ 1 ] );
    if( levels > 2 ) {
        /* 16 steps of the second filter first, the third reads 10 samples */
        while( k1 < 16 && k0 < n - 8 ) {
            ALLPASS_FOUR( s0, k0, in, 0 ); ALLPASS_FOUR( s0, k0, in, 0 );
            ALLPASS_FOUR( s1, k1, lo[ 0 ], 1 );
        }
        if( k1 == 16 ) {
            allpass_start( &s2, lo[ 1 ], S[ 2 ] );
            while( k0 < n - 16 ) {
                ALLPASS_FOUR( s0, k0, in, 0 ); ALLPASS_FOUR( s0, k0, in, 0 );
                ALLPASS_FOUR( s1, k1, lo[ 0 ], 1 );
                ALLPASS_FOUR( s0, k0, in, 0 ); ALLPASS_FOUR( s0, k0, in, 0 );
                ALLPASS_FOUR( s1, k1, lo[ 0 ], 1 );
                ALLPASS_FOUR( s2, k2, lo[ 1 ], 2 );
            }
        }
    } else while( k0 < n - 8 ) {
        ALLPASS_FOUR( s0, k0, in, 0 ); ALLPASS_FOUR( s0, k0, in, 0 );
        ALLPASS_FOUR( s1, k1, lo[ 0 ], 1 );
    }
    while( k0 < n - 4 ) ALLPASS_FOUR( s0, k0, in, 0 );
    allpass_end( &s0, &c, S[ 0 ], in, lo[ 0 ], high ? hi[ 0 ] : NULL, k0, n );
    while( k1 < n1 - 4 ) ALLPASS_FOUR( s1, k1, lo[ 0 ], 1 );
    allpass_end( &s1, &c, S[ 1 ], lo[ 0 ], lo[ 1 ], high ? hi[ 1 ] : NULL, k1, n1 );
    if( levels > 2 ) {
        if( k2 == 0 ) allpass_start( &s2, lo[ 1 ], S[ 2 ] );
        while( k2 < n2 - 4 ) ALLPASS_FOUR( s2, k2, lo[ 1 ], 2 );
        allpass_end( &s2, &c, S[ 2 ], lo[ 1 ], lo[ 2 ], high ? hi[ 2 ] : NULL, k2, n2 );
    }
#undef ALLPASS_FOUR
    _mm_setcsr( csr );
}

/* The filter bank of the voice activity detector: X[ 0 ] gets the lowest band, the others are the bands above it, from low to high */
static __attribute__(( noinline, unused, target( "fma" ) )) void silk_allpass_bank3(
    const opus_int16 *in, opus_int32 *S0, opus_int32 *S1, opus_int32 *S2, opus_int16 *const X[ 4 ], opus_int n, opus_int32 c0, opus_int32 c1 )
{
    opus_int16 last[ 512 >> 3 ];      /* n is at most 256. X[ 1 ] is where the second filter still reads the first one's output */
    allpass_cascade( 3, 1, in, (opus_int32 *const[ 3 ]){ S0, S1, S2 }, (opus_int16 *const[ 3 ]){ X[ 0 ], X[ 0 ], X[ 0 ] },
        (opus_int16 *const[ 3 ]){ X[ 3 ], X[ 2 ], last }, n, c0, c1 );
    silk_memcpy( X[ 1 ], last, ( n >> 2 ) * sizeof( opus_int16 ) );
}

/* Down by two into half, and by two again into quarter, from state 0 */
static __attribute__(( noinline, unused, target( "fma" ) )) void silk_allpass_down4(
    const opus_int16 *in, opus_int16 *half, opus_int16 *quarter, opus_int n, opus_int32 c0, opus_int32 c1 )
{
    opus_int32 S[ 2 ][ 2 ] = { { 0 } };
    allpass_cascade( 2, 0, in, (opus_int32 *const[ 3 ]){ S[ 0 ], S[ 1 ], NULL }, (opus_int16 *const[ 3 ]){ half, quarter, NULL },
        (opus_int16 *const[ 3 ]){ NULL, NULL, NULL }, n, c0, c1 );
}

#endif

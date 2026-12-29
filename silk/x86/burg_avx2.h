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

/* silk_burg_modified_FLP(), and for silk_find_LPC_FLP(), which calls it on the whole frame and then on its second half.
 *
 * - The correlations are per subframe: those of the second half are kept from the first call. They are summed for all lags together
 *   (inner_products_avx2.h).
 * - Everything the recursion does forwards from the start of a subframe it does backwards from its end: even lanes hold the forward half,
 *   odd lanes the backward one. The subframes' predictions do not wait for each other.
 *
 * Every sum has the C's terms in the C's order, every product is rounded before it is added. The correlation rows subtract float products
 * as in the C. Loops run past an odd end: what they read there is 0 or what they write there is never read.
 */
#ifndef SILK_BURG_AVX2_H
#define SILK_BURG_AVX2_H

#include <immintrin.h>
#include "x86/inner_products_avx2.h"
#include "tuning_parameters.h"

#define BURG_MAX_LEN 384 /* subfr_length * nb_subfr = ( 0.005 * 16000 + 16 ) * 4 */

typedef struct {
    double      x[ BURG_MAX_LEN + IP_PAD ];
    double      corr[ MAX_NB_SUBFR ][ SILK_MAX_ORDER_LPC + IP_PAD ];        /* by subframe: at lag n + 1 */
    /* by subframe: samples D-1-j from the start and from the end; zeros after the last */
    silk_float  edge[ MAX_NB_SUBFR ][ SILK_MAX_ORDER_LPC + 2 ][ 2 ];
    opus_int    subfr_length, D;
} burg_input;

static void burg_prepare( burg_input *b, const silk_float x[], const opus_int subfr_length, const opus_int nb_subfr, const opus_int D )
{
    opus_int j, s;
    celt_assert( subfr_length * nb_subfr <= BURG_MAX_LEN && D <= SILK_MAX_ORDER_LPC );
    b->subfr_length = subfr_length;
    b->D = D;
    ip_to_double( b->x, x, nb_subfr * subfr_length );
    for( s = 0; s < nb_subfr; s++ ) {
        const silk_float *p = x + s * subfr_length;
        /* reads a little of the next subframe, for results nobody uses */
        ip_autocorr( b->corr[ s ], &b->x[ s * subfr_length ], subfr_length, 1, D );
        for( j = 0; j < D; j++ ) {
            b->edge[ s ][ j ][ 0 ] = p[ D - 1 - j ];
            b->edge[ s ][ j ][ 1 ] = p[ subfr_length - D + j ];
        }
        for( ; j < D + 2; j++ ) b->edge[ s ][ j ][ 0 ] = b->edge[ s ][ j ][ 1 ] = 0;
    }
}

/* silk_energy_FLP() of doubles */
static OPUS_INLINE double burg_energy( const double x[], const opus_int n )
{
    double r = 0;
    opus_int i;
    for( i = 0; i < n - 3; i += 4 ) r += x[ i ] * x[ i ] + x[ i + 1 ] * x[ i + 1 ] + x[ i + 2 ] * x[ i + 2 ] + x[ i + 3 ] * x[ i + 3 ];
    for( ; i < n; i++ ) r += x[ i ] * x[ i ];
    return r;
}

/* Subframes first .. first + nb_subfr - 1. floor is added to the energy */
static silk_float burg_modified_avx2_kernel( silk_float A[], const burg_input *b, const silk_float minInvGain, const opus_int first, const opus_int nb_subfr, const double floor )
{
    const opus_int D = b->D, subfr_length = b->subfr_length, pairs = ( nb_subfr + 1 ) >> 1;
    const double *x = b->x + first * subfr_length;
    opus_int    k, n, s, reached_max_gain;
    double      C0, invGain, num, nrg_f, nrg_b, rc, Atmp, tmp1;
    /* [ 0 ]: C_first_row and CAf, [ 1 ]: C_last_row and CAb. One pair before the first may be read */
    double      C_row[ SILK_MAX_ORDER_LPC + 2 ][ 2 ], CA_[ 2 ][ SILK_MAX_ORDER_LPC + 6 ][ 2 ], ( *CA )[ 2 ] = CA_[ 0 ] + 2, ( *CA_next )[ 2 ] = CA_[ 1 ] + 2;
    double      Af_[ 2 ][ SILK_MAX_ORDER_LPC + 8 ], *Af = Af_[ 0 ] + 4, *Af_next = Af_[ 1 ] + 4;
    /* the edges as doubles, by subframe and by sample */
    double      w[ MAX_NB_SUBFR ][ SILK_MAX_ORDER_LPC + 2 ][ 2 ], ws[ SILK_MAX_ORDER_LPC + 2 ][ MAX_NB_SUBFR ][ 2 ];

    C0 = burg_energy( x, nb_subfr * subfr_length );
    for( n = 0; n < D; n++ ) {
        double c = 0;
        for( s = 0; s < nb_subfr; s++ ) c += b->corr[ first + s ][ n ];
        C_row[ n ][ 0 ] = C_row[ n ][ 1 ] = c;
    }
    C_row[ D ][ 0 ] = C_row[ D ][ 1 ] = 0;
    for( s = 0; s < nb_subfr; s++ ) {
        for( n = 0; n < D + 1; n += 2 ) {
            const __m256d v = _mm256_cvtps_pd( _mm_loadu_ps( b->edge[ first + s ][ n ] ) );
            _mm256_storeu_pd( w[ s ][ n ], v );
            _mm_storeu_pd( ws[ n     ][ s ], _mm256_castpd256_pd128( v ) );
            _mm_storeu_pd( ws[ n + 1 ][ s ], _mm256_extractf128_pd( v, 1 ) );
        }
    }
    if( nb_subfr & 1 ) for( n = 0; n < D; n++ ) ws[ n ][ nb_subfr ][ 0 ] = ws[ n ][ nb_subfr ][ 1 ] = 0;
    silk_memset( CA_, 0, sizeof( CA_ ) );
    silk_memset( Af_, 0, sizeof( Af_ ) );

    CA[ 0 ][ 0 ] = CA[ 0 ][ 1 ] = C0 + FIND_LPC_COND_FAC * C0 + floor;
    invGain = 1.0f;
    reached_max_gain = 0;
    for( n = 0; n < D; n++ ) {
        double  T[ MAX_NB_SUBFR ][ 2 ];
        __m256d t0 = _mm256_loadu_pd( ws[ D - n - 1 ][ 0 ] ), t1 = _mm256_setzero_pd(), v, vrc;
        __m128d q;
        /* First and last row of the correlation matrix */
        for( k = 0; k < n; k += 2 ) {
            v = _mm256_loadu_pd( C_row[ k ] );
            for( s = 0; s < nb_subfr; s++ ) {
                const silk_float ( *f )[ 2 ] = &b->edge[ first + s ][ D - n ];
                const __m128 e = _mm_loadu_ps( f[ -1 ] ), f_n = _mm_movelh_ps( e, e );
                v = _mm256_sub_pd( v, _mm256_cvtps_pd( _mm_mul_ps( f_n, _mm_loadu_ps( f[ k ] ) ) ) );
            }
            _mm256_storeu_pd( C_row[ k ], v );
        }
        /* C * Af and C * flipud(Af) */
        if( pairs > 1 ) {
            t1 = _mm256_loadu_pd( ws[ D - n - 1 ][ 2 ] );
            for( k = 0; k < n; k++ ) {
                const __m256d a = _mm256_broadcast_sd( &Af[ k ] );
                t0 = _mm256_add_pd( t0, _mm256_mul_pd( _mm256_loadu_pd( ws[ D - n + k ][ 0 ] ), a ) );
                t1 = _mm256_add_pd( t1, _mm256_mul_pd( _mm256_loadu_pd( ws[ D - n + k ][ 2 ] ), a ) );
            }
        } else {
            for( k = 0; k < n; k++ ) {
                t0 = _mm256_add_pd( t0, _mm256_mul_pd( _mm256_loadu_pd( ws[ D - n + k ][ 0 ] ), _mm256_broadcast_sd( &Af[ k ] ) ) );
            }
        }
        _mm256_storeu_pd( T[ 0 ], t0 );
        _mm256_storeu_pd( T[ 2 ], t1 );
        for( k = 0; k <= n; k += 2 ) {
            v = _mm256_loadu_pd( CA[ k ] );
            for( s = 0; s < nb_subfr; s++ ) {
                v = _mm256_sub_pd( v, _mm256_mul_pd( _mm256_broadcast_pd( (const __m128d *)T[ s ] ), _mm256_loadu_pd( w[ s ][ D - 1 - n + k ] ) ) );
            }
            _mm256_storeu_pd( CA[ k ], v );
        }
        /* CAf[ n + 1 ], CAb[ n + 1 ], and the denominators of the next reflection coefficient */
        v = _mm256_insertf128_pd( _mm256_castpd128_pd256( _mm_loadu_pd( C_row[ n ] ) ), _mm_loadu_pd( CA[ 0 ] ), 1 );
        for( k = 0; k < n; k++ ) {
            const __m128d c = _mm_loadu_pd( C_row[ n - k - 1 ] );
            const __m256d e = _mm256_insertf128_pd( _mm256_castpd128_pd256( _mm_shuffle_pd( c, c, 1 ) ), _mm_loadu_pd( CA[ k + 1 ] ), 1 );
            v = _mm256_add_pd( v, _mm256_mul_pd( e, _mm256_broadcast_sd( &Af[ k ] ) ) );
        }
        q = _mm256_castpd256_pd128( v );
        _mm_storeu_pd( CA[ n + 1 ], q );
        /* Numerator */
        num = _mm_cvtsd_f64( _mm_unpackhi_pd( q, q ) );
        for( k = 0; k < n; k++ ) {
            num += CA[ n - k ][ 1 ] * Af[ k ];
        }
        q = _mm256_extractf128_pd( v, 1 );
        nrg_f = _mm_cvtsd_f64( q );
        nrg_b = _mm_cvtsd_f64( _mm_unpackhi_pd( q, q ) );
        silk_assert( nrg_f > 0.0 );
        silk_assert( nrg_b > 0.0 );

        rc = -2.0 * num / ( nrg_f + nrg_b );
        silk_assert( rc > -1.0 && rc < 1.0 );

        /* Update inverse prediction gain */
        tmp1 = invGain * ( 1.0 - rc * rc );
        if( tmp1 <= minInvGain ) {
            /* Max prediction gain exceeded; set reflection coefficient such that max prediction gain is exactly hit */
            rc = sqrt( 1.0 - minInvGain / invGain );
            if( num > 0 ) {
                /* Ensure adjusted reflection coefficients has the original sign */
                rc = -rc;
            }
            invGain = minInvGain;
            reached_max_gain = 1;
        } else {
            invGain = tmp1;
        }

        /* Update the AR coefficients */
        vrc = _mm256_set1_pd( rc );
        for( k = 0; k < n; k += 4 ) {
            const __m256d r = _mm256_permute4x64_pd( _mm256_loadu_pd( &Af[ n - k - 4 ] ), 0x1B );
            _mm256_storeu_pd( &Af_next[ k ], _mm256_add_pd( _mm256_loadu_pd( &Af[ k ] ), _mm256_mul_pd( vrc, r ) ) );
        }
        Af_next[ n ] = rc;
        { double *swap = Af; Af = Af_next; Af_next = swap; }

        if( reached_max_gain ) {
            /* Reached max prediction gain; set remaining coefficients to zero and exit loop */
            for( k = n + 1; k < D; k++ ) {
                Af[ k ] = 0.0;
            }
            break;
        }

        /* Update C * Af and C * Ab */
        for( k = 0; k <= n + 1; k += 2 ) {
            const __m256d r = _mm256_permute4x64_pd( _mm256_loadu_pd( CA[ n - k ] ), 0x1B );
            _mm256_storeu_pd( CA_next[ k ], _mm256_add_pd( _mm256_loadu_pd( CA[ k ] ), _mm256_mul_pd( vrc, r ) ) );
        }
        { double ( *swap )[ 2 ] = CA; CA = CA_next; CA_next = swap; }
    }

    if( reached_max_gain ) {
        /* Convert to silk_float */
        for( k = 0; k < D; k++ ) {
            A[ k ] = (silk_float)( -Af[ k ] );
        }
        /* Subtract energy of preceding samples from C0 */
        for( s = 0; s < nb_subfr; s++ ) {
            C0 -= burg_energy( x + s * subfr_length, D );
        }
        /* Approximate residual energy */
        nrg_f = C0 * invGain;
    } else {
        /* Compute residual energy and store coefficients as silk_float */
        nrg_f = CA[ 0 ][ 0 ];
        tmp1 = 1.0;
        for( k = 0; k < D; k++ ) {
            Atmp = Af[ k ];
            nrg_f += CA[ k + 1 ][ 0 ] * Atmp;
            tmp1  += Atmp * Atmp;
            A[ k ] = (silk_float)(-Atmp);
        }
        nrg_f -= FIND_LPC_COND_FAC * C0 * tmp1;
    }

    /* Return residual energy */
    return (silk_float)nrg_f;
}

/* burg_modified_avx2_kernel() on all four subframes and on the last two, for silk_find_LPC_FLP(). A step of the recursion is three chains of
 * sums, each waiting for the one before, and leaves the ports idle: the two runs fill each other's gaps. [ 0 ]: all four, [ 1 ]: the last two. */
static void burg_modified_avx2_pair( silk_float *const A[ 2 ], silk_float nrg[ 2 ], const burg_input *b, const silk_float minInvGain, const double floor )
{
    const opus_int D = b->D, subfr_length = b->subfr_length, half = 2 * subfr_length;
    const double *x = b->x;
    opus_int    k, n, s, p, done = 0;
    double      C0[ 2 ] = { 0, 0 }, invGain[ 2 ] = { 1.0f, 1.0f };
    /* as in burg_modified_avx2_kernel(), for each run */
    double      C_row[ 2 ][ SILK_MAX_ORDER_LPC + 2 ][ 2 ], CA_[ 2 ][ 2 ][ SILK_MAX_ORDER_LPC + 6 ][ 2 ], ( *CA[ 2 ] )[ 2 ], ( *CA_next[ 2 ] )[ 2 ];
    double      Af_[ 2 ][ 2 ][ SILK_MAX_ORDER_LPC + 8 ], *Af[ 2 ], *Af_next[ 2 ];
    double      w[ MAX_NB_SUBFR ][ SILK_MAX_ORDER_LPC + 2 ][ 2 ], ws[ SILK_MAX_ORDER_LPC + 2 ][ MAX_NB_SUBFR ][ 2 ];

    celt_assert( ( half & 3 ) == 0 );
#define BURG_4( p ) ( ( p )[ 0 ] * ( p )[ 0 ] + ( p )[ 1 ] * ( p )[ 1 ] + ( p )[ 2 ] * ( p )[ 2 ] + ( p )[ 3 ] * ( p )[ 3 ] )
    for( k = 0; k < half; k += 4 ) {
        C0[ 0 ] += BURG_4( x + k );
        C0[ 1 ] += BURG_4( x + half + k );
    }
    for( ; k < 2 * half; k += 4 ) C0[ 0 ] += BURG_4( x + k );
#undef BURG_4
    for( n = 0; n < D; n++ ) {
        C_row[ 1 ][ n ][ 0 ] = C_row[ 1 ][ n ][ 1 ] = 0 + b->corr[ 2 ][ n ] + b->corr[ 3 ][ n ];
        C_row[ 0 ][ n ][ 0 ] = C_row[ 0 ][ n ][ 1 ] = 0 + b->corr[ 0 ][ n ] + b->corr[ 1 ][ n ] + b->corr[ 2 ][ n ] + b->corr[ 3 ][ n ];
    }
    for( s = 0; s < MAX_NB_SUBFR; s++ ) {
        for( n = 0; n < D + 1; n += 2 ) {
            const __m256d v = _mm256_cvtps_pd( _mm_loadu_ps( b->edge[ s ][ n ] ) );
            _mm256_storeu_pd( w[ s ][ n ], v );
            _mm_storeu_pd( ws[ n     ][ s ], _mm256_castpd256_pd128( v ) );
            _mm_storeu_pd( ws[ n + 1 ][ s ], _mm256_extractf128_pd( v, 1 ) );
        }
    }
    silk_memset( CA_, 0, sizeof( CA_ ) );
    silk_memset( Af_, 0, sizeof( Af_ ) );
    for( p = 0; p < 2; p++ ) {
        CA[ p ] = CA_[ p ][ 0 ] + 2; CA_next[ p ] = CA_[ p ][ 1 ] + 2;
        Af[ p ] = Af_[ p ][ 0 ] + 4; Af_next[ p ] = Af_[ p ][ 1 ] + 4;
        C_row[ p ][ D ][ 0 ] = C_row[ p ][ D ][ 1 ] = 0;
        CA[ p ][ 0 ][ 0 ] = CA[ p ][ 0 ][ 1 ] = C0[ p ] + FIND_LPC_COND_FAC * C0[ p ] + floor;
    }

    for( n = 0; n < D; n++ ) {
        double  T[ 3 ][ 2 ][ 2 ], num[ 2 ], rc[ 2 ];
        /* t0, t1: the four subframes of run 0, t2: the two of run 1 */
        __m256d t0 = _mm256_loadu_pd( ws[ D - n - 1 ][ 0 ] ), t1 = _mm256_loadu_pd( ws[ D - n - 1 ][ 2 ] ), t2 = t1, v0, v1;
        opus_int hit = 0;
        /* First and last row of the correlation matrix */
        for( k = 0; k < n; k += 2 ) {
            v0 = _mm256_loadu_pd( C_row[ 0 ][ k ] );
            v1 = _mm256_loadu_pd( C_row[ 1 ][ k ] );
            for( s = 0; s < MAX_NB_SUBFR; s++ ) {
                const silk_float ( *f )[ 2 ] = &b->edge[ s ][ D - n ];
                const __m128 e = _mm_loadu_ps( f[ -1 ] ), f_n = _mm_movelh_ps( e, e );
                const __m256d q = _mm256_cvtps_pd( _mm_mul_ps( f_n, _mm_loadu_ps( f[ k ] ) ) );
                v0 = _mm256_sub_pd( v0, q );
                if( s >= 2 ) v1 = _mm256_sub_pd( v1, q );
            }
            _mm256_storeu_pd( C_row[ 0 ][ k ], v0 );
            _mm256_storeu_pd( C_row[ 1 ][ k ], v1 );
        }
        /* C * Af and C * flipud(Af) */
        for( k = 0; k < n; k++ ) {
            const __m256d a0 = _mm256_broadcast_sd( &Af[ 0 ][ k ] ), a1 = _mm256_broadcast_sd( &Af[ 1 ][ k ] ), w2 = _mm256_loadu_pd( ws[ D - n + k ][ 2 ] );
            t0 = _mm256_add_pd( t0, _mm256_mul_pd( _mm256_loadu_pd( ws[ D - n + k ][ 0 ] ), a0 ) );
            t1 = _mm256_add_pd( t1, _mm256_mul_pd( w2, a0 ) );
            t2 = _mm256_add_pd( t2, _mm256_mul_pd( w2, a1 ) );
        }
        _mm256_storeu_pd( T[ 0 ][ 0 ], t0 );
        _mm256_storeu_pd( T[ 1 ][ 0 ], t1 );
        _mm256_storeu_pd( T[ 2 ][ 0 ], t2 );
        for( k = 0; k <= n; k += 2 ) {
            v0 = _mm256_loadu_pd( CA[ 0 ][ k ] );
            v1 = _mm256_loadu_pd( CA[ 1 ][ k ] );
            for( s = 0; s < MAX_NB_SUBFR; s++ ) {
                const __m256d e = _mm256_loadu_pd( w[ s ][ D - 1 - n + k ] );
                v0 = _mm256_sub_pd( v0, _mm256_mul_pd( _mm256_broadcast_pd( (const __m128d *)T[ s >> 1 ][ s & 1 ] ), e ) );
                if( s >= 2 ) v1 = _mm256_sub_pd( v1, _mm256_mul_pd( _mm256_broadcast_pd( (const __m128d *)T[ 2 ][ s & 1 ] ), e ) );
            }
            _mm256_storeu_pd( CA[ 0 ][ k ], v0 );
            _mm256_storeu_pd( CA[ 1 ][ k ], v1 );
        }
        /* CAf[ n + 1 ], CAb[ n + 1 ], and the denominators of the next reflection coefficient */
        v0 = _mm256_insertf128_pd( _mm256_castpd128_pd256( _mm_loadu_pd( C_row[ 0 ][ n ] ) ), _mm_loadu_pd( CA[ 0 ][ 0 ] ), 1 );
        v1 = _mm256_insertf128_pd( _mm256_castpd128_pd256( _mm_loadu_pd( C_row[ 1 ][ n ] ) ), _mm_loadu_pd( CA[ 1 ][ 0 ] ), 1 );
        for( k = 0; k < n; k++ ) {
            /* the row with its two values swapped */
            const __m128d c0 = _mm_loadu_pd( C_row[ 0 ][ n - k - 1 ] ), c1 = _mm_loadu_pd( C_row[ 1 ][ n - k - 1 ] );
            const __m256d e0 = _mm256_insertf128_pd( _mm256_castpd128_pd256( _mm_shuffle_pd( c0, c0, 1 ) ), _mm_loadu_pd( CA[ 0 ][ k + 1 ] ), 1 );
            const __m256d e1 = _mm256_insertf128_pd( _mm256_castpd128_pd256( _mm_shuffle_pd( c1, c1, 1 ) ), _mm_loadu_pd( CA[ 1 ][ k + 1 ] ), 1 );
            v0 = _mm256_add_pd( v0, _mm256_mul_pd( e0, _mm256_broadcast_sd( &Af[ 0 ][ k ] ) ) );
            v1 = _mm256_add_pd( v1, _mm256_mul_pd( e1, _mm256_broadcast_sd( &Af[ 1 ][ k ] ) ) );
        }
        _mm_storeu_pd( CA[ 0 ][ n + 1 ], _mm256_castpd256_pd128( v0 ) );
        _mm_storeu_pd( CA[ 1 ][ n + 1 ], _mm256_castpd256_pd128( v1 ) );
        /* Numerators */
        num[ 0 ] = CA[ 0 ][ n + 1 ][ 1 ];
        num[ 1 ] = CA[ 1 ][ n + 1 ][ 1 ];
        for( k = 0; k < n; k++ ) {
            num[ 0 ] += CA[ 0 ][ n - k ][ 1 ] * Af[ 0 ][ k ];
            num[ 1 ] += CA[ 1 ][ n - k ][ 1 ] * Af[ 1 ][ k ];
        }
        for( p = 0; p < 2; p++ ) {
            const __m128d q = _mm256_extractf128_pd( p ? v1 : v0, 1 );
            double tmp1;
            rc[ p ] = -2.0 * num[ p ] / ( _mm_cvtsd_f64( q ) + _mm_cvtsd_f64( _mm_unpackhi_pd( q, q ) ) );
            /* Update inverse prediction gain */
            tmp1 = invGain[ p ] * ( 1.0 - rc[ p ] * rc[ p ] );
            if( tmp1 <= minInvGain && !( done >> p & 1 ) ) {
                /* Max prediction gain exceeded; set reflection coefficient such that max prediction gain is exactly hit */
                rc[ p ] = sqrt( 1.0 - minInvGain / invGain[ p ] );
                if( num[ p ] > 0 ) {
                    /* Ensure adjusted reflection coefficients has the original sign */
                    rc[ p ] = -rc[ p ];
                }
                invGain[ p ] = minInvGain;
                hit |= 1 << p;
            } else {
                invGain[ p ] = tmp1;
            }
        }

        for( p = 0; p < 2; p++ ) {
            const __m256d vrc = _mm256_set1_pd( rc[ p ] );
            /* Update the AR coefficients */
            for( k = 0; k < n; k += 4 ) {
                const __m256d r = _mm256_permute4x64_pd( _mm256_loadu_pd( &Af[ p ][ n - k - 4 ] ), 0x1B );
                _mm256_storeu_pd( &Af_next[ p ][ k ], _mm256_add_pd( _mm256_loadu_pd( &Af[ p ][ k ] ), _mm256_mul_pd( vrc, r ) ) );
            }
            Af_next[ p ][ n ] = rc[ p ];
            { double *swap = Af[ p ]; Af[ p ] = Af_next[ p ]; Af_next[ p ] = swap; }
            /* Update C * Af and C * Ab */
            for( k = 0; k <= n + 1; k += 2 ) {
                const __m256d r = _mm256_permute4x64_pd( _mm256_loadu_pd( CA[ p ][ n - k ] ), 0x1B );
                _mm256_storeu_pd( CA_next[ p ][ k ], _mm256_add_pd( _mm256_loadu_pd( CA[ p ][ k ] ), _mm256_mul_pd( vrc, r ) ) );
            }
            { double ( *swap )[ 2 ] = CA[ p ]; CA[ p ] = CA_next[ p ]; CA_next[ p ] = swap; }
        }
        if( hit ) {
            /* Reached max prediction gain: this run ends here, with the remaining coefficients zero. The other goes on, and what is still
               computed for this one is not used. */
            for( p = 0; p < 2; p++ ) if( hit >> p & 1 ) {
                for( k = 0; k < D; k++ ) {
                    A[ p ][ k ] = (silk_float)( -( k <= n ? Af[ p ][ k ] : 0.0 ) );
                }
                /* Subtract energy of preceding samples from C0 */
                for( s = 2 * p; s < MAX_NB_SUBFR; s++ ) {
                    C0[ p ] -= burg_energy( x + s * subfr_length, D );
                }
                /* Approximate residual energy */
                nrg[ p ] = (silk_float)( C0[ p ] * minInvGain );
            }
            done |= hit;
            if( done == 3 ) return;
        }
    }

    for( p = 0; p < 2; p++ ) if( !( done >> p & 1 ) ) {
        /* Compute residual energy and store coefficients as silk_float */
        double nrg_f = CA[ p ][ 0 ][ 0 ], tmp1 = 1.0;
        for( k = 0; k < D; k++ ) {
            const double Atmp = Af[ p ][ k ];
            nrg_f += CA[ p ][ k + 1 ][ 0 ] * Atmp;
            tmp1  += Atmp * Atmp;
            A[ p ][ k ] = (silk_float)(-Atmp);
        }
        nrg_f -= FIND_LPC_COND_FAC * C0[ p ] * tmp1;
        nrg[ p ] = (silk_float)nrg_f;
    }
}

#endif

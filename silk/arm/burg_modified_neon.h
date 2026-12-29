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

/* silk_burg_modified_FLP() for silk_find_LPC_FLP(), which calls it on
 * the whole frame and then on its second half.
 *
 * - The correlations are per subframe: those of the second half are kept from
 *   the first call. They are summed for all lags together (inner_products_neon.h).
 * - Everything the recursion does forwards from the start of a subframe it does
 *   backwards from its end: lane 0 is the forward half, lane 1 the backward one.
 *   The subframes' predictions do not wait for each other.
 * - The two calls take turns, step by step.
 *
 * Every sum has the C's terms in the C's order, fused where the compiled C
 * fuses. The correlation rows subtract float products, rounded before they are
 * subtracted, as in the C.
 */
#ifndef SILK_BURG_NEON_H
#define SILK_BURG_NEON_H

#include <arm_neon.h>
#include "arm/inner_products_neon.h"
#include "tuning_parameters.h"

#if defined(__OPTIMIZE__) || defined(__clang__)
#define BURG_MADD( s, a, b ) vfmaq_f64( s, a, b )
#define BURG_MSUB( s, a, b ) vfmsq_f64( s, a, b )
#else
#define BURG_MADD( s, a, b ) vaddq_f64( s, vmulq_f64( a, b ) )
#define BURG_MSUB( s, a, b ) vsubq_f64( s, vmulq_f64( a, b ) )
#endif

#define BURG_MAX_LEN ( MAX_FRAME_LENGTH + MAX_NB_SUBFR * MAX_LPC_ORDER )

typedef struct {
    double      x[ BURG_MAX_LEN + 2 ];
    /* by subframe: correlation at lag n + 1 */
    double      corr[ MAX_NB_SUBFR ][ MAX_LPC_ORDER + 2 ];
    /* by subframe: samples D-1-j from the start (lane 0) and from the end (lane 1) */
    float32x2_t edge[ MAX_NB_SUBFR ][ MAX_LPC_ORDER ];
    float64x2_t w[ MAX_NB_SUBFR ][ MAX_LPC_ORDER ];     /* the same in double */
    opus_int    subfr_length, D;
} burg_input;

/* silk_energy_FLP() of doubles: two groups of four at a time, added in order */
static OPUS_INLINE double burg_energy( const double x[], const opus_int n )
{
    double r = 0;
    opus_int i;
    for( i = 0; i < n - 7; i += 8 ) {
        const float64x2_t a = vld1q_f64( &x[ i ] ), b = vld1q_f64( &x[ i + 2 ] ), c = vld1q_f64( &x[ i + 4 ] ), d = vld1q_f64( &x[ i + 6 ] );
        const float64x2_t v0 = vtrn1q_f64( a, c ), v1 = vtrn2q_f64( a, c ), v2 = vtrn1q_f64( b, d ), v3 = vtrn2q_f64( b, d );
        const float64x2_t s = BURG_MADD( BURG_MADD( BURG_MADD( vmulq_f64( v1, v1 ), v0, v0 ), v2, v2 ), v3, v3 );
        r += vgetq_lane_f64( s, 0 );
        r += vgetq_lane_f64( s, 1 );
    }
    for( ; i < n - 3; i += 4 ) {
        double s = x[ i + 1 ] * x[ i + 1 ];
        s = IP_MADD1( s, x[ i ], x[ i ] );
        s = IP_MADD1( s, x[ i + 2 ], x[ i + 2 ] );
        s = IP_MADD1( s, x[ i + 3 ], x[ i + 3 ] );
        r += s;
    }
    for( ; i < n; i++ ) r = IP_MADD1( r, x[ i ], x[ i ] );
    return r;
}

static void burg_prepare( burg_input *b, const silk_float x[], const opus_int subfr_length, const opus_int nb_subfr, const opus_int D )
{
    opus_int j, s;
    celt_assert( subfr_length * nb_subfr <= BURG_MAX_LEN && D <= MAX_LPC_ORDER );
    b->subfr_length = subfr_length;
    b->D = D;
    ip_to_double( b->x, x, nb_subfr * subfr_length );
    b->x[ nb_subfr * subfr_length ] = 0;
    for( s = 0; s < nb_subfr; s++ ) {
        const silk_float *p = x + s * subfr_length;
        /* reads one double of the next subframe, for a result nobody uses */
        ip_autocorr( b->corr[ s ], &b->x[ s * subfr_length ], subfr_length, 1, D );
        for( j = 0; j < D; j++ ) {
            b->edge[ s ][ j ] = vset_lane_f32( p[ subfr_length - D + j ], vdup_n_f32( p[ D - 1 - j ] ), 1 );
            b->w[ s ][ j ] = vcvt_f64_f32( b->edge[ s ][ j ] );
        }
    }
}

/* The recursion over subframes first .. first + nb_subfr - 1 */
typedef struct {
    /* lane 0: C_first_row and CAf, lane 1: C_last_row and CAb */
    float64x2_t C_row[ MAX_LPC_ORDER ], CA_[ 2 ][ MAX_LPC_ORDER + 1 ], *CA, *CA_next;
    double      Af_[ 2 ][ MAX_LPC_ORDER + 2 ], *Af, *Af_next;
    double      C0, invGain;
    opus_int    first, nb_subfr, reached_max_gain;
} burg_state;

static OPUS_INLINE void burg_open( burg_state *st, const burg_input *b, const opus_int first, const opus_int nb_subfr )
{
    opus_int n, s;
    st->first = first;
    st->nb_subfr = nb_subfr;
    st->CA = st->CA_[ 0 ]; st->CA_next = st->CA_[ 1 ];
    st->Af = st->Af_[ 0 ]; st->Af_next = st->Af_[ 1 ];
    st->C0 = burg_energy( b->x + first * b->subfr_length, nb_subfr * b->subfr_length );
    for( n = 0; n < b->D; n++ ) {
        double c = 0;
        for( s = 0; s < nb_subfr; s++ ) c += b->corr[ first + s ][ n ];
        st->C_row[ n ] = vdupq_n_f64( c );
    }
    /* Initialize. Make sure the noise corresponds to at least a unit pulse. */
    st->CA[ 0 ] = vdupq_n_f64( st->C0 + FIND_LPC_COND_FAC * st->C0 + 1e-1 );
    st->invGain = 1.0f;
    st->reached_max_gain = 0;
}

/* The update with reflection coefficient rc of order n + 1 */
static inline __attribute__((always_inline)) void burg_finish( burg_state *st, const silk_float minInvGain, const opus_int D, const opus_int n, double rc, const double num )
{
    float64x2_t *CA = st->CA, *CA_next = st->CA_next;
    double      *Af = st->Af, *Af_next = st->Af_next;
    double      tmp1;
    opus_int    k;

    /* Update inverse prediction gain */
    tmp1 = st->invGain * ( 1.0 - rc * rc );
    if( tmp1 <= minInvGain ) {
        /* Max prediction gain exceeded; set reflection coefficient such that max prediction gain is exactly hit */
        rc = sqrt( 1.0 - minInvGain / st->invGain );
        if( num > 0 ) {
            /* Ensure adjusted reflection coefficients has the original sign */
            rc = -rc;
        }
        st->invGain = minInvGain;
        st->reached_max_gain = 1;
    } else {
        st->invGain = tmp1;
    }

    /* Update the AR coefficients */
    for( k = 0; k < n - 1; k += 2 ) {
        const float64x2_t a = vld1q_f64( &Af[ n - k - 2 ] );
        vst1q_f64( &Af_next[ k ], BURG_MADD( vld1q_f64( &Af[ k ] ), vdupq_n_f64( rc ), vextq_f64( a, a, 1 ) ) );
    }
    if( k < n ) Af_next[ k ] = IP_MADD1( Af[ k ], rc, Af[ n - k - 1 ] );
    Af_next[ n ] = rc;
    st->Af = Af_next; st->Af_next = Af;

    if( st->reached_max_gain ) {
        /* Reached max prediction gain; set remaining coefficients to zero and exit loop */
        for( k = n + 1; k < D; k++ ) {
            Af_next[ k ] = 0.0;
        }
        return;
    }

    /* Update C * Af and C * Ab */
    for( k = 0; k <= n + 1; k++ ) {
        const float64x2_t c = CA[ n + 1 - k ];
        CA_next[ k ] = BURG_MADD( CA[ k ], vdupq_n_f64( rc ), vextq_f64( c, c, 1 ) );
    }
    st->CA = CA_next; st->CA_next = CA;
}

/* The reflection coefficient of order n + 1 and the update with it */
static inline __attribute__((always_inline)) void burg_step( burg_state *st, const burg_input *b, const silk_float minInvGain, const opus_int n, const opus_int nb_subfr )
{
    const opus_int D = b->D;
    float64x2_t *C_row = st->C_row, *CA = st->CA;
    const double *Af = st->Af;
    float64x2_t T[ MAX_NB_SUBFR ], t, e;
    double      num, nrg_f, nrg_b, rc;
    opus_int    k, s;

    /* First and last row of the correlation matrix, C * Af and C * flipud(Af) */
    for( s = 0; s < nb_subfr; s++ ) {
        const float32x2_t *f = &b->edge[ st->first + s ][ D - n ];
        const float64x2_t *d = &b->w[ st->first + s ][ D - n ];
        const float32x2_t f_n = f[ -1 ];
        t = d[ -1 ];
        for( k = 0; k < n; k++ ) {
            C_row[ k ] = vsubq_f64( C_row[ k ], vcvt_f64_f32( vmul_f32( f_n, f[ k ] ) ) );
            t = BURG_MADD( t, d[ k ], vld1q_dup_f64( &Af[ k ] ) );
        }
        T[ s ] = t;
    }
    for( k = 0; k <= n; k++ ) {
        t = CA[ k ];
        for( s = 0; s < nb_subfr; s++ ) {
            t = BURG_MSUB( t, T[ s ], b->w[ st->first + s ][ D - 1 - n + k ] );
        }
        CA[ k ] = t;
    }
    t = C_row[ n ];
    for( k = 0; k < n; k++ ) {
        const float64x2_t c = C_row[ n - k - 1 ];
        t = BURG_MADD( t, vextq_f64( c, c, 1 ), vld1q_dup_f64( &Af[ k ] ) );
    }
    CA[ n + 1 ] = t;

    /* Numerator and denominator of the next reflection coefficient */
    num = vgetq_lane_f64( t, 1 );
    e = CA[ 0 ];
    for( k = 0; k < n; k++ ) {
        num = IP_MADD1( num, vgetq_lane_f64( CA[ n - k ], 1 ), Af[ k ] );
        e = BURG_MADD( e, CA[ k + 1 ], vld1q_dup_f64( &Af[ k ] ) );
    }
    nrg_f = vgetq_lane_f64( e, 0 );
    nrg_b = vgetq_lane_f64( e, 1 );
    silk_assert( nrg_f > 0.0 );
    silk_assert( nrg_b > 0.0 );

    rc = -2.0 * num / ( nrg_f + nrg_b );
    silk_assert( rc > -1.0 && rc < 1.0 );

    burg_finish( st, minInvGain, D, n, rc, num );
}

/* The same step for two recursions at once: st0 over all four subframes, st1
 * over the last two. A whole step of one is about as long as what the core can
 * look ahead, so taking turns by step hardly lets the waits of the two overlap.
 * Here they go phase by phase, and wait for their sums and divisions together.
 * Every sum has the terms and the order of burg_step(). */
static inline __attribute__((always_inline)) void burg_step_two( burg_state *st0, burg_state *st1, const burg_input *b, const silk_float minInvGain, const opus_int n )
{
    const opus_int D = b->D;
    burg_state  *st[ 2 ] = { st0, st1 };
    float64x2_t *CA0 = st0->CA, *CA1 = st1->CA;
    const double *Af0 = st0->Af, *Af1 = st1->Af;
    float64x2_t t0, t1, e0, e1;
    float64x2_t T0, T1, T2, T3, U2, U3;
    float64x2_t num, rc_;
    double      num0, num1;
    opus_int    k, h;

    /* First and last row of the correlation matrix. The products of the last two subframes are the same for both. */
    {
        const float32x2_t *f0 = &b->edge[ 0 ][ D - n ], *f1 = &b->edge[ 1 ][ D - n ], *f2 = &b->edge[ 2 ][ D - n ], *f3 = &b->edge[ 3 ][ D - n ];
        const float32x4_t g0 = vcombine_f32( f0[ -1 ], f0[ -1 ] ), g1 = vcombine_f32( f1[ -1 ], f1[ -1 ] );
        const float32x4_t g2 = vcombine_f32( f2[ -1 ], f2[ -1 ] ), g3 = vcombine_f32( f3[ -1 ], f3[ -1 ] );
        float64x2_t *C0 = st0->C_row, *C1 = st1->C_row;
        for( k = 0; k < n - 1; k += 2 ) {
            const float32x4_t p0 = vmulq_f32( g0, vld1q_f32( (const float *)&f0[ k ] ) );
            const float32x4_t p1 = vmulq_f32( g1, vld1q_f32( (const float *)&f1[ k ] ) );
            const float32x4_t p2 = vmulq_f32( g2, vld1q_f32( (const float *)&f2[ k ] ) );
            const float32x4_t p3 = vmulq_f32( g3, vld1q_f32( (const float *)&f3[ k ] ) );
            const float64x2_t p2l = vcvt_f64_f32( vget_low_f32( p2 ) ), p2h = vcvt_high_f64_f32( p2 );
            const float64x2_t p3l = vcvt_f64_f32( vget_low_f32( p3 ) ), p3h = vcvt_high_f64_f32( p3 );
            C0[ k ]     = vsubq_f64( vsubq_f64( vsubq_f64( vsubq_f64( C0[ k ],     vcvt_f64_f32( vget_low_f32( p0 ) ) ), vcvt_f64_f32( vget_low_f32( p1 ) ) ), p2l ), p3l );
            C0[ k + 1 ] = vsubq_f64( vsubq_f64( vsubq_f64( vsubq_f64( C0[ k + 1 ], vcvt_high_f64_f32( p0 ) ), vcvt_high_f64_f32( p1 ) ), p2h ), p3h );
            C1[ k ]     = vsubq_f64( vsubq_f64( C1[ k ],     p2l ), p3l );
            C1[ k + 1 ] = vsubq_f64( vsubq_f64( C1[ k + 1 ], p2h ), p3h );
        }
        if( k < n ) {
            const float64x2_t p2 = vcvt_f64_f32( vmul_f32( f2[ -1 ], f2[ k ] ) ), p3 = vcvt_f64_f32( vmul_f32( f3[ -1 ], f3[ k ] ) );
            C0[ k ] = vsubq_f64( vsubq_f64( C0[ k ], vcvt_f64_f32( vmul_f32( f0[ -1 ], f0[ k ] ) ) ), vcvt_f64_f32( vmul_f32( f1[ -1 ], f1[ k ] ) ) );
            C0[ k ] = vsubq_f64( vsubq_f64( C0[ k ], p2 ), p3 );
            C1[ k ] = vsubq_f64( vsubq_f64( C1[ k ], p2 ), p3 );
        }
    }

    /* C * Af and C * flipud(Af) */
    {
        const float64x2_t *d0 = &b->w[ 0 ][ D - n ], *d1 = &b->w[ 1 ][ D - n ], *d2 = &b->w[ 2 ][ D - n ], *d3 = &b->w[ 3 ][ D - n ];
        T0 = d0[ -1 ]; T1 = d1[ -1 ]; T2 = U2 = d2[ -1 ]; T3 = U3 = d3[ -1 ];
        t0 = st0->C_row[ n ]; t1 = st1->C_row[ n ];
        for( k = 0; k < n; k++ ) {
            const float64x2_t a0 = vld1q_dup_f64( &Af0[ k ] ), a1 = vld1q_dup_f64( &Af1[ k ] );
            const float64x2_t c0 = st0->C_row[ n - k - 1 ], c1 = st1->C_row[ n - k - 1 ];
            T0 = BURG_MADD( T0, d0[ k ], a0 );
            T1 = BURG_MADD( T1, d1[ k ], a0 );
            T2 = BURG_MADD( T2, d2[ k ], a0 );
            T3 = BURG_MADD( T3, d3[ k ], a0 );
            U2 = BURG_MADD( U2, d2[ k ], a1 );
            U3 = BURG_MADD( U3, d3[ k ], a1 );
            t0 = BURG_MADD( t0, vextq_f64( c0, c0, 1 ), a0 );
            t1 = BURG_MADD( t1, vextq_f64( c1, c1, 1 ), a1 );
        }
        for( k = 0; k <= n; k++ ) {
            CA0[ k ] = BURG_MSUB( BURG_MSUB( BURG_MSUB( BURG_MSUB( CA0[ k ], T0, d0[ k - 1 ] ), T1, d1[ k - 1 ] ), T2, d2[ k - 1 ] ), T3, d3[ k - 1 ] );
            CA1[ k ] = BURG_MSUB( BURG_MSUB( CA1[ k ], U2, d2[ k - 1 ] ), U3, d3[ k - 1 ] );
        }
        CA0[ n + 1 ] = t0;
        CA1[ n + 1 ] = t1;
    }

    /* Numerators and denominators of the next reflection coefficients */
    num0 = vgetq_lane_f64( t0, 1 ); num1 = vgetq_lane_f64( t1, 1 );
    e0 = CA0[ 0 ]; e1 = CA1[ 0 ];
    for( k = 0; k < n; k++ ) {
        num0 = IP_MADD1( num0, vgetq_lane_f64( CA0[ n - k ], 1 ), Af0[ k ] );
        num1 = IP_MADD1( num1, vgetq_lane_f64( CA1[ n - k ], 1 ), Af1[ k ] );
        e0 = BURG_MADD( e0, CA0[ k + 1 ], vld1q_dup_f64( &Af0[ k ] ) );
        e1 = BURG_MADD( e1, CA1[ k + 1 ], vld1q_dup_f64( &Af1[ k ] ) );
    }
    num = vsetq_lane_f64( num1, vdupq_n_f64( num0 ), 1 );
    rc_ = vdivq_f64( vmulq_f64( vdupq_n_f64( -2.0 ), num ), vpaddq_f64( e0, e1 ) );

    for( h = 0; h < 2; h++ ) {
        double rc = h ? vgetq_lane_f64( rc_, 1 ) : vgetq_lane_f64( rc_, 0 );
        burg_finish( st[ h ], minInvGain, D, n, rc, h ? num1 : num0 );
    }
}

/* Returns the residual energy */
static OPUS_INLINE silk_float burg_close( silk_float A[], const burg_state *st, const burg_input *b )
{
    const double *x = b->x + st->first * b->subfr_length, *Af = st->Af;
    double   C0 = st->C0, nrg_f, tmp1, Atmp;
    opus_int k, s;

    if( st->reached_max_gain ) {
        /* Convert to silk_float */
        for( k = 0; k < b->D; k++ ) {
            A[ k ] = (silk_float)( -Af[ k ] );
        }
        /* Subtract energy of preceding samples from C0 */
        for( s = 0; s < st->nb_subfr; s++ ) {
            C0 -= burg_energy( x + s * b->subfr_length, b->D );
        }
        /* Approximate residual energy */
        nrg_f = C0 * st->invGain;
    } else {
        /* Compute residual energy and store coefficients as silk_float */
        nrg_f = vgetq_lane_f64( st->CA[ 0 ], 0 );
        tmp1 = 1.0;
        for( k = 0; k < b->D; k++ ) {
            Atmp = Af[ k ];
            nrg_f = IP_MADD1( nrg_f, vgetq_lane_f64( st->CA[ k + 1 ], 0 ), Atmp );
            tmp1  = IP_MADD1( tmp1, Atmp, Atmp );
            A[ k ] = (silk_float)(-Atmp);
        }
        nrg_f -= FIND_LPC_COND_FAC * C0 * tmp1;
    }
    return (silk_float)nrg_f;
}

/* The whole frame */
static silk_float burg_modified_neon( silk_float A[], const burg_input *b, const silk_float minInvGain, const opus_int nb_subfr )
{
    burg_state st;
    opus_int n;
    burg_open( &st, b, 0, nb_subfr );
    for( n = 0; n < b->D && !st.reached_max_gain; n++ ) burg_step( &st, b, minInvGain, n, nb_subfr );
    return burg_close( A, &st, b );
}

/* The whole frame of four subframes, and its second half: both recursions
 * together until one of them reaches its limit. */
static void burg_modified_two_neon( silk_float nrg[ 2 ], silk_float A[], silk_float A_half[], const burg_input *b, const silk_float minInvGain )
{
    burg_state st[ 2 ];
    opus_int n;
    burg_open( &st[ 0 ], b, 0, MAX_NB_SUBFR );
    burg_open( &st[ 1 ], b, MAX_NB_SUBFR / 2, MAX_NB_SUBFR / 2 );
    for( n = 0; n < b->D && !st[ 0 ].reached_max_gain && !st[ 1 ].reached_max_gain; n++ ) burg_step_two( &st[ 0 ], &st[ 1 ], b, minInvGain, n );
    for( ; n < b->D; n++ ) {
        if( !st[ 0 ].reached_max_gain ) burg_step( &st[ 0 ], b, minInvGain, n, MAX_NB_SUBFR );
        if( !st[ 1 ].reached_max_gain ) burg_step( &st[ 1 ], b, minInvGain, n, MAX_NB_SUBFR / 2 );
    }
    nrg[ 0 ] = burg_close( A, &st[ 0 ], b );
    nrg[ 1 ] = burg_close( A_half, &st[ 1 ], b );
}

#endif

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

/* silk_NSQ_del_dec_c() in AVX2 for four states and a shaping filter of order 24 (complexity 8 and up).
 *
 * Each state's value sits in the low half of a 64-bit lane. The multiplications read nothing else and every other operation is 32 bits
 * wide or shifts the high half away, so what the high halves hold never matters and nothing is ever widened or narrowed.
 *
 * What takes the time in the C is waiting: 24 allpass sections, each a subtract, a multiply and an add on the result of the one before,
 * and then a branch nobody can predict (half the samples replace a state, which copies its whole history). Here
 * - with s the sections before a sample and x after it, x[j] = s[j-1] + ( ( s[j] - x[j-1] ) * w >> 16 ). What goes along the chain is
 *   v[j] = s[j] - x[j-1], so that
 *       v[j+1] = s[j+1] - s[j-1] - ( v[j] * w >> 16 )    and    x[j] = s[j+1] - v[j+1]:
 *   one operation a section, a fused multiply-add of doubles. See NSQ4_CHAIN;
 * - 16-bit factors stand in the upper half of their word, so that a product >> 16 is the upper half of its lane: the sums of the shaping
 *   filter and of the predictor add up there and are moved down once;
 * - the search decides without a branch which four of the eight levels survive. The decision is then a permutation of whatever a state holds;
 * - the search comes first and only the survivors go through the sections. Taking all eight through while it decides is half the waiting but
 *   twice the work, and with 16 registers the work takes longer;
 * - the history rings are written once and never moved. Two 64-bit shift registers per state say whose column holds its past;
 * - the short-term predictor is transposed: a sample's products are added to the sums they belong to as soon as it is known.
 *
 * The AVX-512 copy has its own, NSQ_del_dec_avx512.h, and takes only the small functions from here.
 *
 * The bits are the C's as long as nothing the C adds with saturation reaches 2^29 and the sections stay below 2^30. That is collected in a
 * flag. If it is ever set the function returns 0 and the C does the frame again; the state it started from is put back.
 */
#ifndef NSQ_DEL_DEC_AVX2_H
#define NSQ_DEL_DEC_AVX2_H

#include <immintrin.h>
#include <stddef.h>
#include <string.h>

#define NSQ4_ORDER 24
#define NSQ4_BIAS  ( 1 << 30 )

/* The chain in doubles, exactly. A double from 2^52 to 2^53 is an integer. v goes along as C + v, and
 *     C + v[j+1] = E + ( s[j+1] - s[j-1] ) - ( C + v[j] ) * w / 2^16,    E = C + C * w / 2^16,
 * which the processor makes without error and then rounds to an integer: upwards, as MXCSR says during a subframe (nsq4_round_up), and up is what
 * minus a product rounded down is. With C = 5 * 2^50 the low halves of C and E are 0.
 *
 * The bits of the double n are n + 0x432 << 52, so that integer additions work on them. A section stands in its 64-bit lane as
 * s[j] + NSQ4_BIAS + b[j], where b[j+2] - b[j] is E's bits: then S[j+1] - S[j-1] is the double E + s[j+1] - s[j-1] as it stands. And with C + v's
 * bits, S[j+1] - R[j+1] is x[j] with b'[j] = b[j+1] - C's bits, which again are E's apart. So the b move on every sample, but only in the high
 * halves, where nobody looks. No other floating point is near: this is integer arithmetic, not a multiply-add of the codec's that was fused. */
#define NSQ4_FMA           __attribute__(( target( "fma" ) ))
#define NSQ4_EXPONENT      ( (opus_uint64)0x432 << 52 )
#define NSQ4_CHAIN_C       ( (opus_uint64)5 << 50 )
#define NSQ4_CHAIN( r, k ) _mm256_castpd_si256( _mm256_fnmadd_pd( _mm256_castsi256_pd( r ), w, _mm256_castsi256_pd( k ) ) )
static OPUS_INLINE unsigned nsq4_round_up( void )
{
    const unsigned csr = _mm_getcsr( );
    _mm_setcsr( _MM_MASK_MASK | _MM_ROUND_UP );     /* and nothing taken for zero: NSQ4_KEY */
    return csr;
}

/* single values out of the vectors: without the attribute gcc may move the read before the vector's store */
typedef opus_int32 __attribute__(( may_alias )) nsq4_i32;
typedef opus_uint64 __attribute__(( may_alias )) nsq4_u64;

typedef struct {
    __m256i Xq_Q14[ DECISION_DELAY ], Q_Q10[ DECISION_DELAY ], Pred_Q15[ DECISION_DELAY ], Shape_Q14[ DECISION_DELAY ], Rand[ DECISION_DELAY ];
    __m256i sLPC_Q14[ MAX_LPC_ORDER ];  /* the newest first */
    __m256i sAR2[ NSQ4_ORDER ];         /* with the bias */
    __m256i LF_AR_Q14, Diff_Q14, Seed, SeedInit, RD_Q10;
    __m256i own0, own1;                 /* bit a: the column that holds the state's value of a samples ago, bits 0 and 1 of its number */
    __m256i over;                       /* bit 31 or 30 set in a low half: out of range */
} nsq4_state;

#define NSQ4_V( x )        _mm256_set1_epi32( x )
#define NSQ4_V64( x )      _mm256_set1_epi64x( (opus_int64)( x ) )
#define NSQ4_ADD( a, b )   _mm256_add_epi32( a, b )
#define NSQ4_SUB( a, b )   _mm256_sub_epi32( a, b )
#define NSQ4_ADD64( a, b ) _mm256_add_epi64( a, b )
#define NSQ4_SUB64( a, b ) _mm256_sub_epi64( a, b )
#define NSQ4_SLL( a, n )   _mm256_slli_epi32( a, n )
#define NSQ4_PICK( v, i )  _mm256_permutevar8x32_epi32( v, i )
#define NSQ4_MULW( a, b )  _mm256_srli_epi64( _mm256_mul_epi32( a, b ), 16 )                /* silk_SMULWB, silk_SMULWW */
#define NSQ4_HIGH( a )     _mm256_shuffle_epi32( a, 0xF5 )                                  /* the high halves in both halves */
#define NSQ4_PAIR( a, b )  _mm256_blend_epi32( a, _mm256_slli_epi64( b, 32 ), 0xAA )        /* level 1 in dword 2k, level 2 in 2k + 1 */

/* Store v. The empty asm keeps gcc from holding on to the value as well, which has no register to stay in and would be stored twice */
#define NSQ4_PUT( x, v )   do { x = v; __asm__( "" : "+m"( x ) ); } while( 0 )

/* Have x now. gcc regroups long sums, and keeps all the terms on the stack until the end */
#define NSQ4_HERE( x )     __asm__( "" : "+x"( x ) )

/* out[ i ] = silk_SMULWW( in[ i ], b ) for 32-bit and for 16-bit input; the latter is silk_SMULWB( b, in[ i ] ) too */
static OPUS_INLINE void nsq4_smulww( opus_int32 *x, opus_int n, opus_int32 b )
{
    opus_int i;
    const __m256i vb = _mm256_set1_epi32( b );
    for( i = 0; i < n - 7; i += 8 ) {
        const __m256i v = _mm256_loadu_si256( (const __m256i *)&x[ i ] );
        const __m256i e = NSQ4_MULW( v, vb ), o = _mm256_slli_epi64( _mm256_mul_epi32( _mm256_srli_epi64( v, 32 ), vb ), 16 );
        _mm256_storeu_si256( (__m256i *)&x[ i ], _mm256_blend_epi32( e, o, 0xAA ) );
    }
    for( ; i < n; i++ ) x[ i ] = silk_SMULWW( x[ i ], b );
}
static OPUS_INLINE void nsq4_smulww16( opus_int32 *out, const opus_int16 *in, opus_int n, opus_int32 b )
{
    opus_int i;
    const __m256i vb = _mm256_set1_epi32( b );
    for( i = 0; i < n - 7; i += 8 ) {
        const __m256i v = _mm256_cvtepi16_epi32( _mm_loadu_si128( (const __m128i *)&in[ i ] ) );
        const __m256i e = NSQ4_MULW( v, vb ), o = _mm256_slli_epi64( _mm256_mul_epi32( _mm256_srli_epi64( v, 32 ), vb ), 16 );
        _mm256_storeu_si256( (__m256i *)&out[ i ], _mm256_blend_epi32( e, o, 0xAA ) );
    }
    for( ; i < n; i++ ) out[ i ] = silk_SMULWW( in[ i ], b );
}

/* Number of the state with the lowest cost, the first of equals */
static OPUS_INLINE opus_int nsq4_winner( __m256i RD )
{
    __m256i m = _mm256_min_epi32( RD, _mm256_permute2x128_si256( RD, RD, 1 ) );
    m = _mm256_min_epi32( m, _mm256_shuffle_epi32( m, 0x4E ) );
    return _tzcnt_u32( _mm256_movemask_ps( _mm256_castsi256_ps( _mm256_cmpeq_epi32( RD, m ) ) ) & 0x55 ) >> 1;
}

/* Index for NSQ4_PICK into a ring's row of a samples ago */
static OPUS_INLINE __m256i nsq4_owner( const nsq4_state *s, opus_int a )
{
    const __m128i n = _mm_cvtsi32_si128( a );
    return _mm256_or_si256( _mm256_slli_epi32( _mm256_and_si256( _mm256_srl_epi64( s->own0, n ), NSQ4_V( 1 ) ), 1 ),
                            _mm256_slli_epi32( _mm256_and_si256( _mm256_srl_epi64( s->own1, n ), NSQ4_V( 1 ) ), 2 ) );
}

static OPUS_INLINE opus_int32 nsq4_get( const __m256i *v, opus_int k ) { return ( (const nsq4_i32 *)v )[ 2 * k ]; }

/* The long-term prediction, and that less the harmonic shaping, of eight samples: see NSQ4_COMMON for one. In both sums a term's upper
 * half counts, in its 64-bit lane: even samples and odd ones apart. */
static OPUS_INLINE void nsq4_common8( opus_int32 ltp[ 8 ], opus_int32 n_ltp[ 8 ], const opus_int32 *pred, const opus_int32 *shp, const opus_int16 *b_Q14,
    const opus_int voiced, const opus_int32 HarmShapeFIRPacked_Q14 )
{
    __m256i p = _mm256_setzero_si256( );
#define NSQ4_MULADD( e, o, v, c ) do { \
        const __m256i v_ = v, c_ = NSQ4_V( (opus_int32)( (opus_uint32)( c ) << 16 ) ); \
        e = NSQ4_ADD( e, _mm256_mul_epi32( v_, c_ ) ); \
        o = NSQ4_ADD( o, _mm256_mul_epi32( _mm256_srli_epi64( v_, 32 ), c_ ) ); } while( 0 )
#define NSQ4_JOIN( e, o )  _mm256_blend_epi32( _mm256_srli_epi64( e, 32 ), o, 0xAA )
#define NSQ4_LOAD( q )     _mm256_loadu_si256( (const __m256i *)( q ) )
    if( voiced ) {
        __m256i e = p, o = p;
        opus_int t;
        for( t = 0; t < LTP_ORDER; t++ ) NSQ4_MULADD( e, o, NSQ4_LOAD( pred - t ), b_Q14[ t ] );
        p = NSQ4_SLL( NSQ4_ADD( NSQ4_JOIN( e, o ), NSQ4_V( 2 ) ), 1 );
    }
    _mm256_storeu_si256( (__m256i *)ltp, p );
    {
        /* silk_ADD_SAT32: where both have the sign the sum has not, the limit of their sign */
        const __m256i x = NSQ4_LOAD( shp ), y = NSQ4_LOAD( shp - 2 ), z = NSQ4_ADD( x, y );
        const __m256i lim = _mm256_xor_si256( _mm256_srai_epi32( x, 31 ), NSQ4_V( silk_int32_MAX ) );
        const __m256i sat = _mm256_castps_si256( _mm256_blendv_ps( _mm256_castsi256_ps( z ), _mm256_castsi256_ps( lim ),
            _mm256_castsi256_ps( _mm256_and_si256( _mm256_xor_si256( x, z ), _mm256_xor_si256( y, z ) ) ) ) );
        __m256i e = _mm256_setzero_si256( ), o = e;
        NSQ4_MULADD( e, o, sat, HarmShapeFIRPacked_Q14 );
        NSQ4_MULADD( e, o, NSQ4_LOAD( shp - 1 ), HarmShapeFIRPacked_Q14 >> 16 );
        _mm256_storeu_si256( (__m256i *)n_ltp, NSQ4_SUB( p, NSQ4_SLL( NSQ4_JOIN( e, o ), 2 ) ) );
    }
#undef NSQ4_LOAD
#undef NSQ4_JOIN
#undef NSQ4_MULADD
}

static __attribute__(( noinline )) void nsq4_copy_winner( const nsq4_state *s, opus_int decisionDelay, opus_int idx, opus_int k,
    opus_int32 gain, opus_int shift, opus_int8 *pulses, opus_int16 *pxq, opus_int32 *shp )
{
    opus_int a;
    for( a = 0; a < decisionDelay; a++ ) {
        const opus_int slot = idx + a < DECISION_DELAY ? idx + a : idx + a - DECISION_DELAY;
        const opus_int col  = (opus_int)( ( (const nsq4_u64 *)&s->own0 )[ k ] >> a & 1 ) + 2 * (opus_int)( ( (const nsq4_u64 *)&s->own1 )[ k ] >> a & 1 );
        pulses[ -1 - a ] = (opus_int8)silk_RSHIFT_ROUND( nsq4_get( &s->Q_Q10[ slot ], col ), 10 );
        pxq[    -1 - a ] = (opus_int16)silk_SAT16( silk_RSHIFT_ROUND( silk_SMULWW( nsq4_get( &s->Xq_Q14[ slot ], col ), gain ), shift ) );
        shp[    -1 - a ] = nsq4_get( &s->Shape_Q14[ slot ], col );
    }
}

static inline NSQ4_FMA __attribute__(( always_inline )) void nsq4_subframe(
    silk_nsq_state      *NSQ,
    nsq4_state          *s,
    opus_int            signalType,
    const opus_int32    x_Q10[],
    opus_int8           pulses[],
    opus_int16          xq[],
    opus_int32          sLTP_Q15[],
    opus_int32          delayedGain_Q10[],
    const opus_int16    a_Q12[],
    const opus_int16    b_Q14[],
    const opus_int16    AR_shp_Q13[],
    opus_int            lag,
    opus_int32          HarmShapeFIRPacked_Q14,
    opus_int            Tilt_Q14,
    opus_int32          LF_shp_Q14,
    opus_int32          Gain_Q10,
    opus_int            Lambda_Q10,
    opus_int            offset_Q10,
    opus_int            length,
    opus_int            subfr,
    const opus_int      order,                  /* of the short-term predictor: 10 or 16 */
    opus_int            warping_Q16,
    opus_int            *smpl_buf_idx,
    opus_int            decisionDelay
)
{
    /* S[ j ]: s[ j ] + NSQ4_BIAS + b[ j ], see NSQ4_CHAIN. Sa, Sb, Sc: S[ j - 1 ] to S[ j + 1 ] of the survivors; c0, c1: what b[ 0 ], b[ 1 ] ask for */
    __m256i     S[ NSQ4_ORDER ], AR[ NSQ4_ORDER ], X, Sa, Sb, Sc, R, c0, c1, from_, xq_;
    __m256i     a[ MAX_LPC_ORDER ], A[ MAX_LPC_ORDER + 1 ], cols;
    __m256i     P, sel, from, Diff, LF_AR, Shape, RD, Seed, SeedInit, own0, own1, over, over2;
    __m256i     LPC_pred, sign, n_LF, AT, K, x4, D1, D2, L1, L2, rd1, rd2, RD2, lvl, n_AR, xq_v;
    opus_int32  LTP_pred_Q14[ 8 ] = { 0 }, n_LTP_Q14[ 8 ] = { 0 }, AR_sum = 0;
    opus_int    n = 0;                          /* the sample NSQ4_COMMON comes to next */
    const opus_int ahead = lag - decisionDelay >= 8 + 2;   /* the last sample needed for eight has been written */
    opus_int    i, j, k, idx = *smpl_buf_idx, last, win;
    const opus_int32 *pred_lag_ptr = &sLTP_Q15[ NSQ->sLTP_buf_idx - lag + LTP_ORDER / 2 ];
    const opus_int32 *shp_lag_ptr  = &NSQ->sLTP_shp_Q14[ NSQ->sLTP_shp_buf_idx - lag + HARM_SHAPE_FIR_TAPS / 2 ];
    opus_int32       *shp_out      = &NSQ->sLTP_shp_Q14[ NSQ->sLTP_shp_buf_idx - decisionDelay ];
    opus_int32       *pred_out     = &sLTP_Q15[ NSQ->sLTP_buf_idx - decisionDelay ];
    const opus_uint64 C_ = NSQ4_CHAIN_C + NSQ4_EXPONENT, E_ = C_ + ( NSQ4_CHAIN_C >> 16 ) * warping_Q16;
    const __m256d w      = _mm256_set1_pd( warping_Q16 / 65536.0 );
    const __m256i Eb     = NSQ4_V64( E_ ), c0_d = NSQ4_V64( 2 * C_ - E_ - ( (opus_uint64)1 << 31 ) ), c1_d = NSQ4_V64( (opus_uint64)1 << 31 );
    const __m256i tilt   = NSQ4_V( (opus_int16)Tilt_Q14 ), LF_lo = NSQ4_V( (opus_int16)LF_shp_Q14 ), LF_hi = NSQ4_V( LF_shp_Q14 >> 16 );
    const __m256i lambda = NSQ4_V( Lambda_Q10 ), offset = NSQ4_V( offset_Q10 );
    const __m256i lo     = NSQ4_V( -( 31 << 10 ) - offset_Q10 ), hi = NSQ4_V( ( 30 << 10 ) - offset_Q10 );
    const __m256i one    = NSQ4_V( 1 ), adjust = NSQ4_V( -( QUANT_LEVEL_ADJUST_Q10 << 4 ) );
    const __m256i id     = _mm256_setr_epi32( 0, 1, 2, 3, 4, 5, 6, 7 ), odd = _mm256_setr_epi32( 0, 1, 0, 1, 0, 1, 0, 1 );
    const __m256i down   = _mm256_setr_epi32( 6, 6, 4, 4, 2, 2, 0, 0 );
    const __m256i id0    = _mm256_setr_epi64x( 0, 1, 0, 1 ), id1 = _mm256_setr_epi64x( 0, 0, 1, 1 );
    const __m128i age    = _mm_cvtsi32_si128( decisionDelay - 1 );
    __m256i     K_add;

    /* Long-term prediction and shaping, the same for all states: of sample n, in slot n & 7 */
#define NSQ4_COMMON( ) do { \
        if( lag > 0 ) { \
            if( !ahead ) { \
                opus_int32 p_ = 0, h_; \
                if( signalType == TYPE_VOICED ) { \
                    p_ = 2; \
                    p_ = silk_SMLAWB( p_, pred_lag_ptr[ n     ], b_Q14[ 0 ] ); \
                    p_ = silk_SMLAWB( p_, pred_lag_ptr[ n - 1 ], b_Q14[ 1 ] ); \
                    p_ = silk_SMLAWB( p_, pred_lag_ptr[ n - 2 ], b_Q14[ 2 ] ); \
                    p_ = silk_SMLAWB( p_, pred_lag_ptr[ n - 3 ], b_Q14[ 3 ] ); \
                    p_ = silk_SMLAWB( p_, pred_lag_ptr[ n - 4 ], b_Q14[ 4 ] ); \
                    p_ = silk_LSHIFT( p_, 1 ); \
                } \
                h_ = silk_SMULWB( silk_ADD_SAT32( shp_lag_ptr[ n ], shp_lag_ptr[ n - 2 ] ), HarmShapeFIRPacked_Q14 ); \
                h_ = silk_SMLAWT( h_, shp_lag_ptr[ n - 1 ], HarmShapeFIRPacked_Q14 ); \
                LTP_pred_Q14[ n & 7 ] = p_; \
                n_LTP_Q14[ n & 7 ] = silk_SUB_LSHIFT32( p_, h_, 2 ); \
            } else if( ( n & 7 ) == 0 ) { \
                nsq4_common8( LTP_pred_Q14, n_LTP_Q14, &pred_lag_ptr[ n ], &shp_lag_ptr[ n ], b_Q14, signalType == TYPE_VOICED, HarmShapeFIRPacked_Q14 ); \
            } \
        } \
        n++; } while( 0 )
    /* What the next sample's quantisation needs apart from the shaping filter's sum P: x - ( K - 8 * P >> 4 ) is the residual */
#define NSQ4_BASE( ) do { \
        __m256i base_; \
        LPC_pred = NSQ4_SLL( NSQ4_HIGH( A[ 0 ] ), 4 ); \
        base_ = NSQ4_ADD( NSQ4_V( n_LTP_Q14[ ( n - 1 ) & 7 ] ), LPC_pred ); \
        Seed  = NSQ4_ADD( _mm256_mul_epu32( Seed, NSQ4_V( RAND_MULTIPLIER ) ), NSQ4_V( RAND_INCREMENT ) ); \
        sign  = _mm256_srai_epi32( Seed, 31 ); \
        n_LF  = NSQ4_SLL( NSQ4_ADD( NSQ4_MULW( Shape, LF_lo ), NSQ4_MULW( LF_AR, LF_hi ) ), 2 ); \
        AT    = NSQ4_ADD( NSQ4_SLL( NSQ4_MULW( LF_AR, tilt ), 2 ), K_add ); \
        K     = NSQ4_ADD( NSQ4_SUB( base_, NSQ4_ADD( n_LF, AT ) ), NSQ4_V( 8 ) ); \
        over2 = _mm256_or_si256( over2, NSQ4_ADD( base_, NSQ4_V( 1 << 29 ) ) ); \
        over2 = _mm256_or_si256( over2, NSQ4_ADD( n_LF, NSQ4_V( 1 << 29 ) ) ); \
        over2 = _mm256_or_si256( over2, NSQ4_ADD( LF_AR, NSQ4_V( 1 << 29 ) ) ); } while( 0 )
    /* Of the survivors' section j: its product with the shaping coefficient, and its place for the sample after */
#define NSQ4_TAP( j ) do { \
        over = _mm256_or_si256( over, X ); \
        P = NSQ4_ADD( P, _mm256_mul_epi32( X, AR[ j ] ) ); \
        NSQ4_HERE( over ); NSQ4_HERE( P ); \
        NSQ4_PUT( S[ j ], X ); } while( 0 )
    /* Section 0 of the next sample: v[ 1 ] = s[ 1 ] - Diff - ( s[ 0 ] * w >> 16 ), which is a step of the chain from s[ 0 ]. D1, D2: with 2^31 */
#define NSQ4_FIRST( ) do { \
        const __m256i D_ = _mm256_blend_epi32( NSQ4_PICK2( D1, D2 ), _mm256_setzero_si256( ), 0xAA ), t_ = c0; \
        Sa = NSQ4_PICK( S[ 0 ], from ); \
        Sb = NSQ4_PICK( S[ 1 ], from ); \
        R  = NSQ4_CHAIN( NSQ4_ADD64( Sa, c0 ), NSQ4_SUB64( NSQ4_ADD64( Sb, c1 ), D_ ) ); \
        X  = NSQ4_SUB64( Sb, R ); \
        P  = _mm256_setzero_si256( ); \
        NSQ4_TAP( 0 ); \
        c0 = NSQ4_ADD64( c1, c0_d ); \
        c1 = NSQ4_ADD64( t_, c1_d ); } while( 0 )
    /* Section j. The last one: S[ 24 ] would be S[ 22 ] + E, with s[ 24 ] = 0 */
#define NSQ4_SEC( j ) do { \
        if( (j) < NSQ4_ORDER - 1 ) { \
            Sc = NSQ4_PICK( S[ (j) + 1 < NSQ4_ORDER ? (j) + 1 : 0 ], from ); \
            R  = NSQ4_CHAIN( R, NSQ4_SUB64( Sc, Sa ) ); \
        } else { \
            Sc = NSQ4_ADD64( Sa, Eb ); \
            R  = NSQ4_CHAIN( R, Eb ); \
        } \
        X  = NSQ4_SUB64( Sc, R ); \
        Sa = Sb; Sb = Sc; \
        NSQ4_TAP( j ); } while( 0 )
    /* Residual and the two levels around it: level q is 1024 * q + offset, 80 nearer to zero unless q is 0 */
#define NSQ4_QUANT( ) do { \
        const __m256i x_ = NSQ4_V( x_Q10[ i ] ); \
        __m256i t_, u_, q_, q1_, l1_, l2_, d1_, d2_, b_; \
        P  = NSQ4_SLL( P, 3 ); \
        t_ = _mm256_srai_epi32( NSQ4_SUB( K, P ), 4 ); \
        /* -t = ~t + 1 */ \
        u_ = NSQ4_ADD( _mm256_xor_si256( t_, _mm256_xor_si256( sign, NSQ4_V( -1 ) ) ), \
                       NSQ4_SUB( NSQ4_ADD( NSQ4_SUB( _mm256_xor_si256( x_, sign ), sign ), NSQ4_ADD( one, sign ) ), offset ) ); \
        u_ = _mm256_min_epi32( _mm256_max_epi32( u_, lo ), hi ); \
        q_  = _mm256_srai_epi32( u_, 10 ); \
        q1_ = NSQ4_ADD( q_, one ); \
        l1_ = NSQ4_ADD( NSQ4_SLL( q_,  14 ), _mm256_sign_epi32( adjust, q_ ) );    /* Q14, without the offset */ \
        l2_ = NSQ4_ADD( NSQ4_SLL( q1_, 14 ), _mm256_sign_epi32( adjust, q1_ ) ); \
        /* D = Diff_Q14 + 2^31 = +-level + predictions - x + 2^31 */ \
        x4  = NSQ4_SUB( NSQ4_SLL( x_, 4 ), NSQ4_V( silk_int32_MIN ) ); \
        b_  = NSQ4_ADD( NSQ4_SUB( NSQ4_ADD( NSQ4_V( LTP_pred_Q14[ i & 7 ] ), LPC_pred ), x4 ), \
                        NSQ4_SUB( _mm256_xor_si256( NSQ4_SLL( offset, 4 ), sign ), NSQ4_ADD( sign, sign ) ) ); \
        D1  = NSQ4_ADD( _mm256_xor_si256( l1_, sign ), b_ ); \
        D2  = NSQ4_ADD( _mm256_xor_si256( l2_, sign ), b_ ); \
        /* Costs */ \
        l1_ = _mm256_srai_epi32( l1_, 4 ); \
        l2_ = _mm256_srai_epi32( l2_, 4 ); \
        d1_ = NSQ4_SUB( u_, l1_ ); \
        d2_ = NSQ4_SUB( u_, l2_ ); \
        L1  = NSQ4_ADD( l1_, offset ); \
        L2  = NSQ4_ADD( l2_, offset ); \
        rd1 = _mm256_srai_epi32( NSQ4_ADD( _mm256_mul_epi32( d1_, d1_ ), _mm256_mul_epi32( _mm256_abs_epi32( L1 ), lambda ) ), 10 ); \
        rd2 = _mm256_srai_epi32( NSQ4_ADD( _mm256_mul_epi32( d2_, d2_ ), _mm256_mul_epi32( _mm256_abs_epi32( L2 ), lambda ) ), 10 ); \
        n_AR  = NSQ4_ADD( P, AT ); \
        over2 = _mm256_or_si256( over2, NSQ4_ADD( n_AR, NSQ4_V( 1 << 29 ) ) ); } while( 0 )

    /* The survivors' values from the first level's and the second's */
#define NSQ4_PICK2( a, b ) NSQ4_PICK( NSQ4_PAIR( a, b ), sel )
    /* Best and second level of each state, and the winner */
#define NSQ4_COST( ) do { \
        lvl = NSQ4_ADD( _mm256_cmpgt_epi32( rd2, rd1 ), one );              /* 0: the first is better */ \
        RD2 = NSQ4_ADD( RD, _mm256_max_epi32( rd1, rd2 ) ); \
        RD  = NSQ4_ADD( RD, _mm256_min_epi32( rd1, rd2 ) ); \
        idx  = idx ? idx - 1 : DECISION_DELAY - 1; \
        last = idx + decisionDelay; \
        if( last >= DECISION_DELAY ) last -= DECISION_DELAY; } while( 0 )
    /* Costs in the high halves and numbers in the low ones, as doubles: these compare like integers as long as they are positive and no NaN, which
     * a cost under 2^30 is not. The lowest or highest of the four in all lanes; the numbers decide between equal costs */
#define NSQ4_KEY( cost, number ) _mm256_castsi256_pd( _mm256_blend_epi32( number, _mm256_slli_epi64( cost, 32 ), 0xAA ) )
#define NSQ4_BEST( out, op, key ) do { \
        __m256d k_ = key; \
        k_  = op( k_, _mm256_permute2f128_pd( k_, k_, 1 ) ); \
        out = _mm256_castpd_si256( op( k_, _mm256_permute_pd( k_, 5 ) ) ); } while( 0 )
    /* Increase the cost of expired states: those whose sample of decisionDelay ago is not the winner's */
#define NSQ4_EXPIRE( ) do { \
        const __m256i o0_ = _mm256_and_si256( _mm256_srl_epi64( own0, age ), one ), o1_ = _mm256_and_si256( _mm256_srl_epi64( own1, age ), one ); \
        __m256i r_, k_w; \
        NSQ4_BEST( k_w, _mm256_min_pd, NSQ4_KEY( RD, id ) ); \
        over2 = _mm256_or_si256( over2, RD ); \
        win  = _mm_cvtsi128_si32( _mm256_castsi256_si128( k_w ) ) >> 1; \
        cols = NSQ4_ADD( NSQ4_ADD( o0_, o0_ ), NSQ4_SLL( o1_, 2 ) ); \
        r_   = NSQ4_PICK( s->Rand[ last ], cols ); \
        /* Mostly all states have the same sample there. That is known early, and then the costs need not wait for the winner */ \
        if( ( _mm256_movemask_epi8( _mm256_cmpeq_epi32( r_, _mm256_broadcastd_epi32( _mm256_castsi256_si128( r_ ) ) ) ) & 0x0F0F0F0F ) != 0x0F0F0F0F ) { \
            r_   = _mm256_cmpeq_epi32( r_, NSQ4_PICK( r_, k_w ) ); \
            r_   = _mm256_andnot_si256( r_, NSQ4_V( silk_int32_MAX >> 4 ) ); \
            RD   = NSQ4_ADD( RD, r_ ); \
            RD2  = NSQ4_ADD( RD2, r_ ); \
        } } while( 0 )
    /* Find the worst of the first set and the best of the second, and replace the one if the other is better: the first of equals, both times */
#define NSQ4_SELECT( ) do { \
        __m256i max_, min_, t_; \
        NSQ4_BEST( max_, _mm256_max_pd, NSQ4_KEY( RD, down ) ); \
        NSQ4_BEST( min_, _mm256_min_pd, NSQ4_KEY( RD2, id ) ); \
        t_   = NSQ4_HIGH( _mm256_cmpgt_epi32( max_, min_ ) );                                       /* is it better? */ \
        t_   = _mm256_and_si256( t_, _mm256_cmpeq_epi32( _mm256_shuffle_epi32( max_, 0xA0 ), down ) );  /* and in which state's lane */ \
        from = _mm256_blendv_epi8( id, _mm256_or_si256( _mm256_shuffle_epi32( min_, 0xA0 ), odd ), t_ ); \
        sel  = _mm256_xor_si256( _mm256_or_si256( from, NSQ4_PICK( lvl, from ) ), _mm256_andnot_si256( odd, _mm256_and_si256( t_, one ) ) ); \
        RD   = _mm256_blendv_epi8( RD, NSQ4_HIGH( min_ ), t_ ); } while( 0 )
    /* Write samples from winner to output and long-term filter states */
#define NSQ4_OUT( ) do { \
        if( subfr > 0 || i >= decisionDelay ) { \
            const opus_int c_ = nsq4_get( &cols, win ); \
            pulses[  i - decisionDelay ] = (opus_int8)silk_RSHIFT_ROUND( ( (const nsq4_i32 *)&s->Q_Q10[ last ] )[ c_ ], 10 ); \
            xq[ i - decisionDelay ] = (opus_int16)silk_SAT16( silk_RSHIFT_ROUND( \
                silk_SMULWW( ( (const nsq4_i32 *)&s->Xq_Q14[ last ] )[ c_ ], delayedGain_Q10[ last ] ), 8 ) ); \
            shp_out[  i ] = ( (const nsq4_i32 *)&s->Shape_Q14[ last ] )[ c_ ]; \
            pred_out[ i ] = ( (const nsq4_i32 *)&s->Pred_Q15[  last ] )[ c_ ]; \
        } } while( 0 )
#define NSQ4_UPDATE( ) do { \
        const __m256i q_ = NSQ4_PICK2( L1, L2 ); \
        const __m256i D_ = NSQ4_PICK2( D1, D2 ); \
        xq_v  = NSQ4_ADD( D_, x4 ); \
        Diff  = _mm256_xor_si256( D_, NSQ4_V( silk_int32_MIN ) ); \
        LF_AR = NSQ4_SUB( Diff, NSQ4_PICK( n_AR, from ) ); \
        Shape = NSQ4_SUB( LF_AR, NSQ4_PICK( n_LF, from ) ); \
        Seed  = NSQ4_ADD( NSQ4_PICK( Seed, from ), _mm256_srai_epi32( NSQ4_ADD( q_, NSQ4_V( 512 ) ), 10 ) ); \
        SeedInit = NSQ4_PICK( SeedInit, from ); \
        own0  = NSQ4_PICK( own0, from ); \
        own1  = NSQ4_PICK( own1, from ); \
        own0  = _mm256_or_si256( _mm256_add_epi64( own0, own0 ), id0 ); \
        own1  = _mm256_or_si256( _mm256_add_epi64( own1, own1 ), id1 ); \
        s->Xq_Q14[    idx ] = xq_v; \
        s->Q_Q10[     idx ] = q_; \
        s->Pred_Q15[  idx ] = NSQ4_SLL( NSQ4_SUB( xq_v, NSQ4_PICK( LPC_pred, from ) ), 1 ); \
        s->Shape_Q14[ idx ] = Shape; \
        s->Rand[      idx ] = Seed; \
        delayedGain_Q10[ idx ] = Gain_Q10; } while( 0 )
    /* Short-term prediction: this sample's part in the prediction m + 1 samples on, in the high halves */
#define NSQ4_LPC( m ) do { if( (m) < order ) NSQ4_PUT( A[ m ], NSQ4_ADD( NSQ4_PICK( A[ (m) + 1 ], from ), _mm256_mul_epi32( xq_v, a[ m ] ) ) ); } while( 0 )
#define NSQ4_LATE( m ) do { if( (m) < order ) NSQ4_PUT( A[ m ], NSQ4_ADD( NSQ4_PICK( A[ (m) + 1 ], from_ ), _mm256_mul_epi32( xq_, a[ m ] ) ) ); } while( 0 )

    for( j = 0; j < NSQ4_ORDER; j++ ) {
        AR[ j ] = NSQ4_V( (opus_int32)( (opus_uint32)AR_shp_Q13[ j ] << 16 ) );
        AR_sum += AR_shp_Q13[ j ];
    }
    /* 4 * 2 * ( half the order, against the rounding down, less the bias's part of the products, B * AR_shp_Q13 >> 16 exactly ) */
    K_add = NSQ4_V( (opus_int32)( 8 * ( NSQ4_ORDER / 2 - (opus_uint32)AR_sum * ( NSQ4_BIAS >> 16 ) ) ) );
    for( j = 0; j < order; j++ ) {
        a[ j ] = NSQ4_V( (opus_int32)( (opus_uint32)a_Q12[ j ] << 16 ) );
    }
    for( j = 0; j < order; j++ ) {
        /* what the last samples add to the prediction of sample j */
        __m256i t = NSQ4_V( order >> 1 );
        for( k = j; k < order; k++ ) {
            t = NSQ4_ADD( t, _mm256_mul_epi32( s->sLPC_Q14[ k - j ], a[ k ] ) );
        }
        A[ j ] = t;
    }
    A[ order ] = NSQ4_V( order >> 1 );

    Diff = s->Diff_Q14; LF_AR = s->LF_AR_Q14; Shape = s->Shape_Q14[ idx ]; RD = s->RD_Q10; Seed = s->Seed; SeedInit = s->SeedInit;
    own0 = s->own0; own1 = s->own1; over = s->over; over2 = _mm256_setzero_si256( );
    for( j = 0; j < NSQ4_ORDER; j++ ) {
        over = _mm256_or_si256( over, s->sAR2[ j ] );
        S[ j ] = NSQ4_ADD64( _mm256_blend_epi32( s->sAR2[ j ], _mm256_setzero_si256( ), 0xAA ), NSQ4_V64( ( j >> 1 ) * E_ ) );
    }
    c0 = NSQ4_V64( C_ - NSQ4_BIAS );
    c1 = NSQ4_V64( E_ - NSQ4_BIAS + ( (opus_uint64)1 << 31 ) );
    sel = from = id;
    D1 = D2 = _mm256_xor_si256( Diff, NSQ4_V( silk_int32_MIN ) );
    NSQ4_COMMON( );
    NSQ4_BASE( );
    from_ = xq_ = from;
    NSQ4_FIRST( );
    for( j = 1; j < NSQ4_ORDER; j++ ) NSQ4_SEC( j );
    P = NSQ4_HIGH( P );

    for( i = 0; ; i++ ) {
        NSQ4_QUANT( );
        if( i == length - 1 ) break;
        /* The search's decision on this sample, then the next one through the filter: one waits for the other. While the search decides, there is
           time for what the sample before has left over: its part in later predictions. */
        NSQ4_COST( );
        if( i > 0 ) { NSQ4_LATE( 1 ); NSQ4_LATE( 2 ); NSQ4_LATE( 3 ); NSQ4_LATE( 4 ); NSQ4_LATE( 5 ); NSQ4_LATE( 6 ); NSQ4_LATE( 7 ); NSQ4_LATE( 8 ); }
        NSQ4_EXPIRE( );
        if( i > 0 ) { NSQ4_LATE( 9 ); NSQ4_LATE( 10 ); NSQ4_LATE( 11 ); NSQ4_LATE( 12 ); NSQ4_LATE( 13 ); NSQ4_LATE( 14 ); NSQ4_LATE( 15 ); }
        NSQ4_OUT( ); NSQ4_SELECT( );
        NSQ4_FIRST( );
        NSQ4_SEC( 1 ); NSQ4_SEC( 2 ); NSQ4_UPDATE( );
        NSQ4_SEC( 3 ); NSQ4_SEC( 4 ); NSQ4_SEC( 5 ); NSQ4_LPC( 0 ); NSQ4_COMMON( );
        NSQ4_SEC( 6 ); NSQ4_SEC( 7 ); NSQ4_SEC( 8 ); NSQ4_BASE( );
        NSQ4_SEC( 9 );  NSQ4_SEC( 10 ); NSQ4_SEC( 11 ); NSQ4_SEC( 12 ); NSQ4_SEC( 13 ); NSQ4_SEC( 14 ); NSQ4_SEC( 15 );
        NSQ4_SEC( 16 ); NSQ4_SEC( 17 ); NSQ4_SEC( 18 ); NSQ4_SEC( 19 ); NSQ4_SEC( 20 ); NSQ4_SEC( 21 ); NSQ4_SEC( 22 ); NSQ4_SEC( 23 );
        from_ = from; xq_ = xq_v;
        P = NSQ4_HIGH( P );
    }
    /* The last sample: its decision, and the filter states with it */
    NSQ4_COST( ); NSQ4_EXPIRE( ); NSQ4_OUT( ); NSQ4_SELECT( );
    NSQ4_UPDATE( );
    for( j = 0; j < NSQ4_ORDER; j++ ) s->sAR2[ j ] = NSQ4_PICK( S[ j ], from );
    s->Diff_Q14 = Diff; s->LF_AR_Q14 = LF_AR; s->RD_Q10 = RD; s->Seed = Seed; s->SeedInit = SeedInit; s->own0 = own0; s->own1 = own1;
    over2   = _mm256_or_si256( over2, NSQ4_ADD( LF_AR, NSQ4_V( 1 << 29 ) ) );
    over2   = _mm256_or_si256( over2, _mm256_slli_epi32( over2, 1 ) );
    s->over = _mm256_or_si256( over, over2 );
    for( j = 0; j < order; j++ ) {
        const opus_int slot = idx + j < DECISION_DELAY ? idx + j : idx + j - DECISION_DELAY;
        s->sLPC_Q14[ j ] = NSQ4_PICK( s->Xq_Q14[ slot ], nsq4_owner( s, j ) );
    }
    NSQ->sLTP_shp_buf_idx += length;
    NSQ->sLTP_buf_idx     += length;
    *smpl_buf_idx = idx;
}

/* The two predictor orders apart, for their constants */
#define NSQ4_ARGS NSQ, s, signalType, x_Q10, pulses, xq, sLTP_Q15, delayedGain_Q10, a_Q12, b_Q14, AR_shp_Q13, lag, HarmShapeFIRPacked_Q14, \
    Tilt_Q14, LF_shp_Q14, Gain_Q10, Lambda_Q10, offset_Q10, length, subfr
#define NSQ4_ORDER_FN( name, n ) \
static NSQ4_FMA __attribute__(( noinline )) void name( silk_nsq_state *NSQ, nsq4_state *s, opus_int signalType, const opus_int32 x_Q10[], \
    opus_int8 pulses[], opus_int16 xq[], opus_int32 sLTP_Q15[], opus_int32 delayedGain_Q10[], const opus_int16 a_Q12[], const opus_int16 b_Q14[], \
    const opus_int16 AR_shp_Q13[], opus_int lag, opus_int32 HarmShapeFIRPacked_Q14, opus_int Tilt_Q14, opus_int32 LF_shp_Q14, opus_int32 Gain_Q10, \
    opus_int Lambda_Q10, opus_int offset_Q10, opus_int length, opus_int subfr, opus_int warping_Q16, opus_int *smpl_buf_idx, opus_int decisionDelay ) \
{ nsq4_subframe( NSQ4_ARGS, n, warping_Q16, smpl_buf_idx, decisionDelay ); }
NSQ4_ORDER_FN( nsq4_subframe_16, 16 )
NSQ4_ORDER_FN( nsq4_subframe_10, 10 )

/* Returns 1 if it did the frame, 0 if the C has to; then nothing has changed but pulses[] */
static __attribute__(( noinline )) opus_int silk_NSQ_del_dec_avx2(
    const silk_encoder_state    *psEncC,
    silk_nsq_state              *NSQ,
    SideInfoIndices             *psIndices,
    const opus_int16            x16[],
    opus_int8                   pulses[],
    const opus_int16            *PredCoef_Q12,
    const opus_int16            LTPCoef_Q14[ LTP_ORDER * MAX_NB_SUBFR ],
    const opus_int16            AR_Q13[ MAX_NB_SUBFR * MAX_SHAPE_LPC_ORDER ],
    const opus_int              HarmShapeGain_Q14[ MAX_NB_SUBFR ],
    const opus_int              Tilt_Q14[ MAX_NB_SUBFR ],
    const opus_int32            LF_shp_Q14[ MAX_NB_SUBFR ],
    const opus_int32            Gains_Q16[ MAX_NB_SUBFR ],
    const opus_int              pitchL[ MAX_NB_SUBFR ],
    const opus_int              Lambda_Q10,
    const opus_int              LTP_scale_Q14
)
{
    nsq4_state      st, *s = &st;
    silk_nsq_state  before;
    opus_int32      sLTP_Q15[ LTP_MEM_LENGTH_MS * MAX_FS_KHZ + MAX_FRAME_LENGTH ], x_sc_Q10[ MAX_SUB_FRAME_LENGTH ], delayedGain_Q10[ DECISION_DELAY ];
    opus_int16      sLTP[ LTP_MEM_LENGTH_MS * MAX_FS_KHZ + MAX_FRAME_LENGTH ], *pxq;
    opus_int        i, k, lag, start_idx, LSF_interpolation_flag, Winner_ind, subfr, smpl_buf_idx, decisionDelay, offset_Q10;
    const opus_int  mem = psEncC->ltp_mem_length, len = psEncC->subfr_length;
    unsigned        csr;

    if( psEncC->nStatesDelayedDecision != 4 || psEncC->shapingLPCOrder != NSQ4_ORDER || Lambda_Q10 < 0 || Lambda_Q10 > 2048 ||
        psEncC->warping_Q16 <= 0 || psEncC->warping_Q16 > 32767 ||
        ( psEncC->predictLPCOrder != 16 && psEncC->predictLPCOrder != 10 ) ) return 0;

    lag           = NSQ->lagPrev;
    decisionDelay = silk_min_int( DECISION_DELAY, len );
    if( psIndices->signalType == TYPE_VOICED ) {
        for( k = 0; k < psEncC->nb_subfr; k++ ) decisionDelay = silk_min_int( decisionDelay, pitchL[ k ] - LTP_ORDER / 2 - 1 );
    } else if( lag > 0 ) {
        decisionDelay = silk_min_int( decisionDelay, lag - LTP_ORDER / 2 - 1 );
    }
    if( decisionDelay < 1 ) return 0;
    OPUS_COPY( &before, NSQ, 1 );

    /* The rows of the four histories before Rand are written before anyone uses them: scaling some that are not does no harm */
    OPUS_CLEAR( (opus_uint8 *)s->Rand, sizeof( *s ) - offsetof( nsq4_state, Rand ) );
    s->Seed      = _mm256_and_si256( NSQ4_ADD( _mm256_setr_epi32( 0, 0, 1, 0, 2, 0, 3, 0 ), NSQ4_V( psIndices->Seed ) ), NSQ4_V( 3 ) );
    s->SeedInit  = s->Seed;
    s->LF_AR_Q14 = NSQ4_V( NSQ->sLF_AR_shp_Q14 );
    s->Diff_Q14  = NSQ4_V( NSQ->sDiff_shp_Q14 );
    s->Shape_Q14[ 0 ] = NSQ4_V( NSQ->sLTP_shp_Q14[ mem - 1 ] );
    s->own0      = _mm256_setr_epi64x( 0, -1, 0, -1 );
    s->own1      = _mm256_setr_epi64x( 0, 0, -1, -1 );
    for( i = 0; i < MAX_LPC_ORDER; i++ ) s->sLPC_Q14[ i ] = NSQ4_V( NSQ->sLPC_Q14[ NSQ_LPC_BUF_LENGTH - 1 - i ] );
    for( i = 0; i < NSQ4_ORDER; i++ )    s->sAR2[ i ] = NSQ4_V( silk_ADD32_ovflw( NSQ->sAR2_Q14[ i ], NSQ4_BIAS ) );

    offset_Q10             = silk_Quantization_Offsets_Q10[ psIndices->signalType >> 1 ][ psIndices->quantOffsetType ];
    smpl_buf_idx           = 0;
    LSF_interpolation_flag = psIndices->NLSFInterpCoef_Q2 == 4 ? 0 : 1;
    pxq                    = &NSQ->xq[ mem ];
    NSQ->sLTP_shp_buf_idx  = mem;
    NSQ->sLTP_buf_idx      = mem;
    subfr = 0;
    for( k = 0; k < psEncC->nb_subfr; k++ ) {
        const opus_int16 *A_Q12 = &PredCoef_Q12[ ( ( k >> 1 ) | ( 1 - LSF_interpolation_flag ) ) * MAX_LPC_ORDER ];
        opus_int32 HarmShapeFIRPacked_Q14, inv_gain_Q31;

        HarmShapeFIRPacked_Q14  = silk_RSHIFT( HarmShapeGain_Q14[ k ], 2 );
        HarmShapeFIRPacked_Q14 |= silk_LSHIFT( (opus_int32)silk_RSHIFT( HarmShapeGain_Q14[ k ], 1 ), 16 );
        NSQ->rewhite_flag = 0;
        if( psIndices->signalType == TYPE_VOICED ) {
            lag = pitchL[ k ];
            /* Re-whitening */
            if( ( k & ( 3 - silk_LSHIFT( LSF_interpolation_flag, 1 ) ) ) == 0 ) {
                if( k == 2 ) {
                    /* Reset delayed decisions */
                    Winner_ind = nsq4_winner( s->RD_Q10 );
                    s->RD_Q10  = NSQ4_ADD( s->RD_Q10, NSQ4_V( silk_int32_MAX >> 4 ) );
                    ( (nsq4_i32 *)&s->RD_Q10 )[ 2 * Winner_ind ] -= silk_int32_MAX >> 4;
                    nsq4_copy_winner( s, decisionDelay, smpl_buf_idx, Winner_ind, Gains_Q16[ 1 ], 14, pulses, pxq, &NSQ->sLTP_shp_Q14[ NSQ->sLTP_shp_buf_idx ] );
                    subfr = 0;
                }
                start_idx = mem - lag - psEncC->predictLPCOrder - LTP_ORDER / 2;
                celt_assert( start_idx > 0 );
                silk_LPC_analysis_filter( &sLTP[ start_idx ], &NSQ->xq[ start_idx + k * len ], A_Q12, mem - start_idx, psEncC->predictLPCOrder, psEncC->arch );
                NSQ->sLTP_buf_idx = mem;
                NSQ->rewhite_flag = 1;
            }
        }

        /* silk_nsq_del_dec_scale_states() */
        inv_gain_Q31 = silk_INVERSE32_varQ( silk_max( Gains_Q16[ k ], 1 ), 47 );
        nsq4_smulww16( x_sc_Q10, x16, len, silk_RSHIFT_ROUND( inv_gain_Q31, 5 ) );
        if( NSQ->rewhite_flag ) {
            if( k == 0 ) inv_gain_Q31 = silk_LSHIFT( silk_SMULWB( inv_gain_Q31, LTP_scale_Q14 ), 2 );
            i = NSQ->sLTP_buf_idx - pitchL[ k ] - LTP_ORDER / 2;
            nsq4_smulww16( &sLTP_Q15[ i ], &sLTP[ i ], NSQ->sLTP_buf_idx - i, inv_gain_Q31 );
        }
        if( Gains_Q16[ k ] != NSQ->prev_gain_Q16 ) {
            const opus_int32 gain_adj_Q16 = silk_DIV32_varQ( NSQ->prev_gain_Q16, Gains_Q16[ k ], 16 );
            const __m256i    g = NSQ4_V( gain_adj_Q16 );
            nsq4_smulww( &NSQ->sLTP_shp_Q14[ NSQ->sLTP_shp_buf_idx - mem ], mem, gain_adj_Q16 );
            if( psIndices->signalType == TYPE_VOICED && NSQ->rewhite_flag == 0 ) {
                i = NSQ->sLTP_buf_idx - pitchL[ k ] - LTP_ORDER / 2;
                nsq4_smulww( &sLTP_Q15[ i ], NSQ->sLTP_buf_idx - decisionDelay - i, gain_adj_Q16 );
            }
            s->LF_AR_Q14 = NSQ4_MULW( s->LF_AR_Q14, g );
            s->Diff_Q14  = NSQ4_MULW( s->Diff_Q14, g );
            for( i = 0; i < MAX_LPC_ORDER; i++ ) s->sLPC_Q14[ i ] = NSQ4_MULW( s->sLPC_Q14[ i ], g );
            for( i = 0; i < NSQ4_ORDER; i++ ) {
                s->sAR2[ i ] = NSQ4_ADD( NSQ4_MULW( NSQ4_SUB( s->sAR2[ i ], NSQ4_V( NSQ4_BIAS ) ), g ), NSQ4_V( NSQ4_BIAS ) );
            }
            for( i = 0; i < DECISION_DELAY; i++ ) {
                s->Pred_Q15[  i ] = NSQ4_MULW( s->Pred_Q15[  i ], g );
                s->Shape_Q14[ i ] = NSQ4_MULW( s->Shape_Q14[ i ], g );
            }
            NSQ->prev_gain_Q16 = Gains_Q16[ k ];
        }

        csr = nsq4_round_up( );
        ( psEncC->predictLPCOrder == 16 ? nsq4_subframe_16 : nsq4_subframe_10 )( NSQ, s, psIndices->signalType, x_sc_Q10, pulses, pxq, sLTP_Q15,
            delayedGain_Q10, A_Q12, &LTPCoef_Q14[ k * LTP_ORDER ], &AR_Q13[ k * MAX_SHAPE_LPC_ORDER ], lag, HarmShapeFIRPacked_Q14, Tilt_Q14[ k ],
            LF_shp_Q14[ k ], silk_RSHIFT( Gains_Q16[ k ], 6 ), Lambda_Q10, offset_Q10, len, subfr++, psEncC->warping_Q16, &smpl_buf_idx, decisionDelay );
        _mm_setcsr( csr );
        if( _mm256_movemask_ps( _mm256_castsi256_ps( s->over ) ) & 0x55 ) {
            *NSQ = before;
            return 0;
        }
        x16    += len;
        pulses += len;
        pxq    += len;
    }

    /* Copy final part of signals from winner state to output and long-term filter states */
    Winner_ind = nsq4_winner( s->RD_Q10 );
    psIndices->Seed = (opus_int8)nsq4_get( &s->SeedInit, Winner_ind );
    nsq4_copy_winner( s, decisionDelay, smpl_buf_idx, Winner_ind, silk_RSHIFT32( Gains_Q16[ psEncC->nb_subfr - 1 ], 6 ), 8, pulses, pxq, &NSQ->sLTP_shp_Q14[ NSQ->sLTP_shp_buf_idx ] );
    for( i = 0; i < psEncC->predictLPCOrder; i++ ) NSQ->sLPC_Q14[ NSQ_LPC_BUF_LENGTH - 1 - i ] = nsq4_get( &s->sLPC_Q14[ i ], Winner_ind );
    for( ; i < NSQ_LPC_BUF_LENGTH; i++ ) {
        /* the C keeps 16 samples for a predictor of order 10 too */
        const opus_int slot = smpl_buf_idx + i < DECISION_DELAY ? smpl_buf_idx + i : smpl_buf_idx + i - DECISION_DELAY;
        const __m256i v = NSQ4_PICK( s->Xq_Q14[ slot ], nsq4_owner( s, i ) );
        NSQ->sLPC_Q14[ NSQ_LPC_BUF_LENGTH - 1 - i ] = nsq4_get( &v, Winner_ind );
    }
    for( i = 0; i < NSQ4_ORDER; i++ ) NSQ->sAR2_Q14[ i ] = silk_SUB32_ovflw( nsq4_get( &s->sAR2[ i ], Winner_ind ), NSQ4_BIAS );
    NSQ->sLF_AR_shp_Q14 = nsq4_get( &s->LF_AR_Q14, Winner_ind );
    NSQ->sDiff_shp_Q14  = nsq4_get( &s->Diff_Q14, Winner_ind );
    NSQ->lagPrev        = pitchL[ psEncC->nb_subfr - 1 ];
    silk_memmove( NSQ->xq,           &NSQ->xq[           psEncC->frame_length ], mem * sizeof( opus_int16 ) );
    silk_memmove( NSQ->sLTP_shp_Q14, &NSQ->sLTP_shp_Q14[ psEncC->frame_length ], mem * sizeof( opus_int32 ) );
    return 1;
}

#endif

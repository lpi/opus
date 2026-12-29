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

/* silk_NSQ_del_dec_c() in the AVX-512 copy, for one run (NSQ8_RUNS 1, 256-bit registers) or two (2, 512-bit).
 *
 * The method is that of NSQ_del_dec_avx2.h, where it is explained; the names are the same with an 8. New are
 * - the sections of the shaping filter (IFMA): one is a = a + ( b * c >> 52 ), four states in 64-bit lanes to a run. See NSQ_CHAIN_W;
 * - while the search decides, both levels go through the first sections. They start from the same s, and one two-register permutation picks the
 *   survivors' sections from them;
 * - the search stays in the vector registers: see nsq8_lowest();
 * - by section NSQ8_BOTH it is over: from there on the survivors alone go on, and a section is multiplied and stored as soon as it is known.
 *
 * Two runs: with in-band redundancy (LBRR) the encoder quantises a frame twice, one after the other. Both runs start from the same state and have
 * the same filters, pitch lags and signal type; only the gains differ, and neither reads what the other writes. One run is a chain, each section
 * waiting for the one before and the next sample for the last of them, so that vector ports stand idle whatever the code does. Two runs side by
 * side fill them: states 0 to 3 of a 512-bit register belong to the redundant copy, 4 to 7 to the frame. All permutations go by 64-bit lanes and
 * never leave a run's half. One run has 256-bit registers because the core has three ports for those and two for the wide ones.
 *
 * If the overflow flag of a run is set, nothing has happened: two runs are then done one by one, and one by the C.
 */
#ifndef NSQ_DEL_DEC_AVX512_H
#define NSQ_DEL_DEC_AVX512_H

#include "x86/NSQ_del_dec_avx2.h"

#ifndef NSQ8_RUNS
#define NSQ8_RUNS 1
#endif
#if NSQ8_RUNS == 2
typedef __m512i   nsq8_v;
typedef __mmask16 nsq8_k;
#else
typedef __m256i   nsq8_v;
typedef __mmask8  nsq8_k;
#endif

typedef struct {
    nsq8_v  Xq_Q14[ DECISION_DELAY ], Q_Q10[ DECISION_DELAY ], Pred_Q15[ DECISION_DELAY ], Shape_Q14[ DECISION_DELAY ], Rand[ DECISION_DELAY ];
    nsq8_v sLPC_Q14[ MAX_LPC_ORDER ], sAR2[ NSQ4_ORDER ];
    nsq8_v LF_AR_Q14, Diff_Q14, Seed, SeedInit, RD_Q10, own0, own1, over;
} nsq8_state;

/* What each of the runs has for itself */
typedef struct {
    silk_nsq_state      *NSQ;
    const opus_int32    *Gains_Q16;
    opus_int8           *pulses;
    opus_int16          *pxq;
    opus_int32          LTP_pred_Q14[ 8 ], n_LTP_Q14[ 8 ];     /* of sample n, in slot n & 7 */
    opus_int32          delayedGain_Q10[ DECISION_DELAY ];
    opus_int32          x_sc_Q10[ MAX_SUB_FRAME_LENGTH ];
    opus_int32          sLTP_Q15[ LTP_MEM_LENGTH_MS * MAX_FS_KHZ + MAX_FRAME_LENGTH ];
    opus_int16          sLTP[ LTP_MEM_LENGTH_MS * MAX_FS_KHZ + MAX_FRAME_LENGTH ];
} nsq8_run;

/* The chain, for the warping at 16 kHz (NSQ_CHAIN_W). A subtraction before every multiply-add costs more than its cycle: on Sapphire Rapids the two
 * take 6.4 to 7.7 together, where a multiply-add after a multiply-add takes 4. So with s the sections before and y after a sample, it is
 *     v[j] = s[j+1] - y[j]  that goes along,  v[j+1] = s[j+2] - s[j] - ( v[j] * w >> 16 ),  and  y[j+1] = s[j+2] - v[j+1]
 * hangs off it. The multiply-add only adds, so v changes its sign from section to section: from v it is -v that comes next, and from -v
 *     v[j+1] = s[j+2] - s[j] + ceil( -v[j] * w / 2^16 ),
 * the product rounded up because w52 has 1 more in its last place (w52c) and -v a bias B = 2^52 - 200 * 2^28, which adds 65535 and a fraction
 * to the product as long as |v| < 2^32. v itself has the bias A = 2^43. As y takes its bias over from s and v, a section's bias is another every
 * sample, in the low half too (by D * 2^16, and by 2^31 in every other section and sample, which only turns its sign); section and sample change
 * signs together, so that after two samples all is as it was but for D. X0_c and K_c follow that. */
#define NSQ_CHAIN_W ( 16 * 983 )
#define NSQ_CHAIN_A ( (opus_int64)1 << 43 )
#define NSQ_CHAIN_B ( ( (opus_int64)1 << 52 ) - ( (opus_int64)200 << 28 ) )
#define NSQ_CHAIN_D ( -8 )

#if NSQ8_RUNS == 2
#define NSQ8_BOTH          12
#define NSQ8_M( op )       _mm512_ ## op
#define NSQ8_B( op )       _mm512_ ## op ## _si512
#define NSQ8_ZERO          _mm512_setzero_si512( )
#define NSQ8_V64( x )      _mm512_set1_epi64( x )
#define NSQ8_SETR( a, b, c, d, e, f, g, h ) _mm512_setr_epi64( a, b, c, d, e, f, g, h )
#define NSQ8_LOW128( v )   _mm512_castsi512_si128( v )
#define NSQ8_EACH( x, y )  _mm512_inserti64x4( _mm512_castsi256_si512( _mm256_set1_epi32( x[ 0 ] y ) ), _mm256_set1_epi32( x[ 1 ] y ), 1 )
#define NSQ8_LOW           0x5555      /* the low halves of the lanes */
#define NSQ8_UPPER         0xAAAA
#define NSQ8_OTHER         8           /* what takes a two-register permutation to its second register */
#else
#define NSQ8_BOTH          12
#define NSQ8_M( op )       _mm256_ ## op
#define NSQ8_B( op )       _mm256_ ## op ## _si256
#define NSQ8_ZERO          _mm256_setzero_si256( )
#define NSQ8_V64( x )      _mm256_set1_epi64x( x )
#define NSQ8_SETR( a, b, c, d, e, f, g, h ) _mm256_setr_epi64x( a, b, c, d )
#define NSQ8_LOW128( v )   _mm256_castsi256_si128( v )
#define NSQ8_EACH( x, y )  _mm256_set1_epi32( x[ 0 ] y )
#define NSQ8_LOW           0x55
#define NSQ8_UPPER         0xAA
#define NSQ8_OTHER         4
#endif
#define NSQ8_V( x )        NSQ8_M( set1_epi32 )( x )
#define NSQ8_ADD( a, b )   NSQ8_M( add_epi32 )( a, b )
#define NSQ8_SUB( a, b )   NSQ8_M( sub_epi32 )( a, b )
#define NSQ8_SLL( a, n )   NSQ8_M( slli_epi32 )( a, n )
#define NSQ8_TAKE( v, i )  NSQ8_M( permutexvar_epi64 )( i, v )
#define NSQ8_MULW( a, b )  NSQ8_M( srli_epi64 )( NSQ8_M( mul_epi32 )( a, b ), 16 )
#define NSQ8_HIGH( a )     NSQ8_M( shuffle_epi32 )( a, 0xF5 )
#define NSQ8_XOR( a, b )   NSQ8_B( xor )( a, b )
#define NSQ8_PUT           NSQ4_PUT
#define NSQ8_HERE( x )     __asm__( "" : "+v"( x ) )

/* Lanes of a run hold a cost in the high half and the state's number, 0 to 7, in the low half. The lowest of the run in all its lanes: as a
 * permutation of 64-bit lanes it is the state with the lowest cost, the first if there are several. */
static OPUS_INLINE nsq8_v nsq8_lowest( nsq8_v v )
{
    v = NSQ8_M( min_epi64 )( v, NSQ8_M( permutex_epi64 )( v, 0x4E ) );
    return NSQ8_M( min_epi64 )( v, NSQ8_M( shuffle_epi32 )( v, 0x4E ) );
}

/* One of each run's lanes in v, all of which hold the same */
static OPUS_INLINE void nsq8_ints( nsq8_v v, opus_int out[ NSQ8_RUNS ] )
{
    out[ 0 ] = _mm_cvtsi128_si32( NSQ8_LOW128( v ) ) & 3;      /* nsq8_owner() leaves rubbish above */
#if NSQ8_RUNS == 2
    out[ 1 ] = _mm_cvtsi128_si32( _mm512_extracti32x4_epi32( v, 2 ) );
#endif
}

/* The lanes with the lowest costs */
static OPUS_INLINE void nsq8_winners( nsq8_v RD, opus_int win[ NSQ8_RUNS ] )
{
    nsq8_ints( nsq8_lowest( NSQ8_B( or )( NSQ8_M( slli_epi64 )( RD, 32 ), NSQ8_SETR( 0, 1, 2, 3, 4, 5, 6, 7 ) ) ), win );
}

/* Lanes of a ring's row of a samples ago that hold the states' values: bit a of own0, and of own1 bit a + 1, which it keeps a place higher
   so that both land where they belong */
static OPUS_INLINE nsq8_v nsq8_owner( nsq8_v own0, nsq8_v own1, nsq8_v a )
{
    const nsq8_v v = NSQ8_M( ternarylogic_epi64 )( NSQ8_V64( 1 ), NSQ8_M( srlv_epi64 )( own0, a ), NSQ8_M( srlv_epi64 )( own1, a ), 0xCA );
#if NSQ8_RUNS == 2
    return _mm512_ternarylogic_epi64( v, NSQ8_V64( 3 ), NSQ8_SETR( 0, 0, 0, 0, 4, 4, 4, 4 ), 0xEA );       /* ( v & 3 ) | 4 in the second */
#else
    return v;       /* a permutation of four lanes reads bits 0 and 1 */
#endif
}

static OPUS_INLINE opus_int32 nsq8_get( const nsq8_v *v, opus_int lane ) { return ( (const nsq4_i32 *)v )[ 2 * lane ]; }

/* The last decisionDelay samples of the winners */
static __attribute__(( noinline )) void nsq8_copy_winners( const nsq8_state *s, opus_int decisionDelay, opus_int idx, const opus_int win[ NSQ8_RUNS ],
    nsq8_run run[ NSQ8_RUNS ], opus_int subfr, opus_int gain_shift, opus_int shift )
{
    opus_int a, r;
    for( r = 0; r < NSQ8_RUNS; r++ ) {
        const opus_int   lane = win[ r ];
        const opus_int32 gain = silk_RSHIFT32( run[ r ].Gains_Q16[ subfr ], gain_shift );
        const opus_uint64 own0 = ( (const nsq4_u64 *)&s->own0 )[ lane ], own1 = ( (const nsq4_u64 *)&s->own1 )[ lane ];
        opus_int32 *shp = &run[ r ].NSQ->sLTP_shp_Q14[ run[ r ].NSQ->sLTP_shp_buf_idx ];
        for( a = 0; a < decisionDelay; a++ ) {
            const opus_int slot = idx + a < DECISION_DELAY ? idx + a : idx + a - DECISION_DELAY;
            const opus_int col  = 4 * r + (opus_int)( own0 >> a & 1 ) + 2 * (opus_int)( own1 >> ( a + 1 ) & 1 );
            run[ r ].pulses[ -1 - a ] = (opus_int8)silk_RSHIFT_ROUND( nsq8_get( &s->Q_Q10[ slot ], col ), 10 );
            run[ r ].pxq[    -1 - a ] = (opus_int16)silk_SAT16( silk_RSHIFT_ROUND( silk_SMULWW( nsq8_get( &s->Xq_Q14[ slot ], col ), gain ), shift ) );
            shp[ -1 - a ] = nsq8_get( &s->Shape_Q14[ slot ], col );
        }
    }
}

/* nsq4_common8() for one sample, when the pitch lag is too short for eight */
static OPUS_INLINE void nsq8_common1( opus_int32 *ltp, opus_int32 *n_ltp, const opus_int32 *pred, const opus_int32 *shp, const opus_int16 *b_Q14,
    const opus_int voiced, const opus_int32 HarmShapeFIRPacked_Q14 )
{
    opus_int32 p = 0, h;
    if( voiced ) {
        p = 2;
        p = silk_SMLAWB( p, pred[  0 ], b_Q14[ 0 ] );
        p = silk_SMLAWB( p, pred[ -1 ], b_Q14[ 1 ] );
        p = silk_SMLAWB( p, pred[ -2 ], b_Q14[ 2 ] );
        p = silk_SMLAWB( p, pred[ -3 ], b_Q14[ 3 ] );
        p = silk_SMLAWB( p, pred[ -4 ], b_Q14[ 4 ] );
        p = silk_LSHIFT( p, 1 );
    }
    h = silk_SMULWB( silk_ADD_SAT32( shp[ 0 ], shp[ -2 ] ), HarmShapeFIRPacked_Q14 );
    h = silk_SMLAWT( h, shp[ -1 ], HarmShapeFIRPacked_Q14 );
    *ltp   = p;
    *n_ltp = silk_SUB_LSHIFT32( p, h, 2 );
}

static inline __attribute__(( always_inline )) void nsq8_subframe(
    nsq8_state          *s,
    nsq8_run            run[ NSQ8_RUNS ],
    opus_int            voiced,
    const opus_int16    a_Q12[],
    const opus_int16    b_Q14[],
    const opus_int16    AR_shp_Q13[],
    opus_int            lag,
    opus_int32          HarmShapeFIRPacked_Q14,
    opus_int            Tilt_Q14,
    opus_int32          LF_shp_Q14,
    opus_int            k_subfr,                /* of the frame, for the gains */
    opus_int            Lambda_Q10,
    opus_int            offset_Q10,
    opus_int            length,
    opus_int            subfr,
    const opus_int      order,                  /* of the short-term predictor: 10 or 16 */
    const opus_int      chain,                  /* the shaping filter as a chain of multiply-adds */
    opus_int            warping_Q16,
    opus_int            *smpl_buf_idx,
    opus_int            decisionDelay
)
{
    nsq8_v     S[ NSQ4_ORDER ], M[ NSQ4_ORDER / 2 ][ 2 ], AR[ NSQ4_ORDER ], a[ MAX_LPC_ORDER ], A[ MAX_LPC_ORDER + 1 ], cols;
    nsq8_v     S_, Sa, Sb, X1, X2, T0, P, sel8, from, Diff, LF_AR, Shape, RD, Seed, SeedInit, own0, own1, over, over2;
    nsq8_v     LPC_pred, sign, n_LF, AT, K, x4, D1, D2, L1, L2, rd1, rd2, RD2, lvl8, n_AR, xq_v;
    nsq8_v     R1 = NSQ8_ZERO, R2 = R1, X0_c[ 2 ], X0_d[ 2 ], K_c[ 2 ], K_d[ 2 ];
    opus_int32  AR_sum = 0, AR_2[ 2 ] = { 0, 0 }, AR_m[ 2 ] = { 0, 0 };
    opus_int    i, j, k, r, n = 0, idx = *smpl_buf_idx, last, win[ NSQ8_RUNS ];
    const opus_int   ahead     = lag - decisionDelay >= 8 + 2;
    const opus_int   ltp_start = run[ 0 ].NSQ->sLTP_buf_idx, shp_start = run[ 0 ].NSQ->sLTP_shp_buf_idx;    /* the same in both */
    const nsq8_v w52    = NSQ8_V64( (opus_int64)warping_Q16 << 36 ), w52c = NSQ8_V64( ( (opus_int64)warping_Q16 << 36 ) + 1 );
    const opus_int32 high_j = ( warping_Q16 + 65536 ) >> 1, high_t = ( warping_Q16 - 65536 ) >> 1;     /* the high halves' steps */
    nsq8_v     high = NSQ8_ZERO;
    const nsq8_v w      = NSQ8_V( warping_Q16 << 16 );
    const nsq8_v tilt   = NSQ8_V( (opus_int16)Tilt_Q14 ), LF_lo = NSQ8_V( (opus_int16)LF_shp_Q14 ), LF_hi = NSQ8_V( LF_shp_Q14 >> 16 );
    const nsq8_v lambda = NSQ8_V( Lambda_Q10 ), offset = NSQ8_V( offset_Q10 );
    const nsq8_v lo     = NSQ8_V( -( 31 << 10 ) - offset_Q10 ), hi = NSQ8_V( ( 30 << 10 ) - offset_Q10 );
    const nsq8_v adjust = NSQ8_V( QUANT_LEVEL_ADJUST_Q10 << 4 ), adjust_n = NSQ8_V( -( QUANT_LEVEL_ADJUST_Q10 << 4 ) );
    const nsq8_v less_offset = NSQ8_V( 1 - offset_Q10 ), offset_Q14 = NSQ8_V( offset_Q10 << 4 );
    const nsq8_v X0_add = NSQ8_V( NSQ4_BIAS - ( warping_Q16 << 14 ) );
    const nsq8_v id     = NSQ8_SETR( 0, 1, 2, 3, 4, 5, 6, 7 ), not_id = NSQ8_XOR( id, NSQ8_V64( (opus_int64)0xFFFFFFFF00000000 ) );
    const nsq8_v id0    = NSQ8_SETR( 0, 1, 0, 1, 0, 1, 0, 1 ), id1 = NSQ8_SETR( 0, 0, 2, 2, 0, 0, 2, 2 );
    const nsq8_v age    = NSQ8_V64( decisionDelay - 1 );
    nsq8_v     K_add, win_v, second, P2;
    opus_int64  base_j[ NSQ4_ORDER ];           /* the chain's biases, but for NSQ4_BIAS */

    /* Long-term prediction and shaping */
#define NSQ8_COMMON( ) do { \
        if( lag > 0 && ( !ahead || ( n & 7 ) == 0 ) ) { \
            for( r = 0; r < NSQ8_RUNS; r++ ) { \
                const opus_int32 *p_ = &run[ r ].sLTP_Q15[ ltp_start - lag + LTP_ORDER / 2 + n ]; \
                const opus_int32 *h_ = &run[ r ].NSQ->sLTP_shp_Q14[ shp_start - lag + HARM_SHAPE_FIR_TAPS / 2 + n ]; \
                if( ahead ) nsq4_common8( run[ r ].LTP_pred_Q14, run[ r ].n_LTP_Q14, p_, h_, b_Q14, voiced, HarmShapeFIRPacked_Q14 ); \
                else nsq8_common1( &run[ r ].LTP_pred_Q14[ n & 7 ], &run[ r ].n_LTP_Q14[ n & 7 ], p_, h_, b_Q14, voiced, HarmShapeFIRPacked_Q14 ); \
            } \
        } \
        n++; } while( 0 )
#define NSQ8_WIDE( v, c )  v = NSQ8_M( ternarylogic_epi32 )( v, NSQ8_ADD( c, NSQ8_V( 1 << 29 ) ), v, 0xFC )      /* v |= c + 2^29 */
    /* What the next sample's quantisation needs apart from the shaping filter's sum P */
#define NSQ8_BASE( odd ) do { \
        nsq8_v base_; \
        if( chain ) { \
            K_add      = K_c[ odd ]; \
            K_c[ odd ] = NSQ8_ADD( K_add, K_d[ odd ] ); \
        } \
        LPC_pred = NSQ8_SLL( NSQ8_HIGH( A[ 0 ] ), 4 ); \
        base_ = NSQ8_ADD( NSQ8_EACH( run, .n_LTP_Q14[ ( n - 1 ) & 7 ] ), LPC_pred ); \
        Seed  = NSQ8_ADD( NSQ8_M( mul_epu32 )( Seed, NSQ8_V( RAND_MULTIPLIER ) ), NSQ8_V( RAND_INCREMENT ) ); \
        sign  = NSQ8_M( srai_epi32 )( Seed, 31 ); \
        n_LF  = NSQ8_SLL( NSQ8_ADD( NSQ8_MULW( Shape, LF_lo ), NSQ8_MULW( LF_AR, LF_hi ) ), 2 ); \
        AT    = NSQ8_ADD( NSQ8_SLL( NSQ8_MULW( LF_AR, tilt ), 2 ), K_add ); \
        K     = NSQ8_ADD( NSQ8_SUB( base_, NSQ8_ADD( n_LF, AT ) ), NSQ8_V( 8 ) ); \
        NSQ8_WIDE( over2, base_ ); \
        NSQ8_WIDE( over2, n_LF ); \
        NSQ8_WIDE( over2, LF_AR ); } while( 0 )
    /* Section j of the next sample from the one before, for both levels. S_: the survivors' section j - 1, then j. odd: every other sample */
#define NSQ8_SECTION( odd, y1, y2, x1, x2, j ) do { \
        const nsq8_v s_ = S[ j ]; \
        if( !chain ) { \
            y1 = NSQ8_M( madd52hi_epu64 )( S_, NSQ8_M( sub_epi64 )( s_, x1 ), w52 ); \
            y2 = NSQ8_M( madd52hi_epu64 )( S_, NSQ8_M( sub_epi64 )( s_, x2 ), w52 ); \
        } else if( (j) == NSQ4_ORDER - 1 ) { \
            const nsq8_v a_ = odd ? NSQ8_ZERO : S_; \
            y1 = NSQ8_M( madd52hi_epu64 )( a_, R1, odd ? w52c : w52 ); \
            y2 = NSQ8_M( madd52hi_epu64 )( a_, R2, odd ? w52c : w52 ); \
            if( odd ) { y1 = NSQ8_M( sub_epi64 )( S_, y1 ); y2 = NSQ8_M( sub_epi64 )( S_, y2 ); } \
        } else { \
            const nsq8_v t_ = S[ (j) + 1 < NSQ4_ORDER ? (j) + 1 : 0 ]; \
            const int     plus_ = ( ( (j) - 1 + odd ) & 1 ) == 0; \
            const nsq8_v a_ = plus_ ? NSQ8_M( sub_epi64 )( S_, t_ ) : NSQ8_M( sub_epi64 )( t_, S_ ); \
            R1 = NSQ8_M( madd52hi_epu64 )( a_, R1, plus_ ? w52 : w52c ); \
            R2 = NSQ8_M( madd52hi_epu64 )( a_, R2, plus_ ? w52 : w52c ); \
            y1 = plus_ ? NSQ8_M( add_epi64 )( t_, R1 ) : NSQ8_M( sub_epi64 )( t_, R1 ); \
            y2 = plus_ ? NSQ8_M( add_epi64 )( t_, R2 ) : NSQ8_M( sub_epi64 )( t_, R2 ); \
        } \
        S_ = s_; } while( 0 )
#define NSQ8_SEC( odd, j ) do { if( (j) < NSQ8_BOTH ) { \
        NSQ8_SECTION( odd, X1, X2, X1, X2, j ); \
        NSQ8_PUT( M[ j ][ 0 ], X1 ); \
        NSQ8_PUT( M[ j ][ 1 ], X2 ); } } while( 0 )
#define NSQ8_SEC0( odd ) do { \
        S_ = S[ 0 ]; \
        if( chain ) { \
            X1 = NSQ8_M( mask_add_epi32 )( T0, NSQ8_LOW, D1, T0 ); \
            X2 = NSQ8_M( mask_add_epi32 )( T0, NSQ8_LOW, D2, T0 ); \
            R1 = odd ? NSQ8_M( sub_epi64 )( X1, S[ 1 ] ) : NSQ8_M( sub_epi64 )( S[ 1 ], X1 ); \
            R2 = odd ? NSQ8_M( sub_epi64 )( X2, S[ 1 ] ) : NSQ8_M( sub_epi64 )( S[ 1 ], X2 ); \
        } else { \
            high = NSQ8_ADD( high, NSQ8_V( high_t ) ); \
            X1 = NSQ8_M( mask_mov_epi32 )( NSQ8_ADD( D1, T0 ), NSQ8_UPPER, high ); \
            X2 = NSQ8_M( mask_mov_epi32 )( NSQ8_ADD( D2, T0 ), NSQ8_UPPER, high ); \
        } \
        NSQ8_PUT( M[ 0 ][ 0 ], X1 ); \
        NSQ8_PUT( M[ 0 ][ 1 ], X2 ); } while( 0 )
    /* The survivors' values from the first level's and the second's */
#define NSQ8_PICK2( a, b ) NSQ8_M( permutex2var_epi64 )( a, sel8, b )
#define NSQ8_TAPS( odd, j, a, b ) do { \
        over = chain && !(odd) ? NSQ8_M( ternarylogic_epi64 )( over, a, b, 0xFD )                  /* b's sign is always set */ \
                               : NSQ8_M( ternarylogic_epi64 )( over, a, b, 0xFE ); \
        P = NSQ8_ADD( P, NSQ8_M( mul_epi32 )( a, AR[ j ] ) ); \
        NSQ8_HERE( P ); \
        P2 = NSQ8_ADD( P2, NSQ8_M( mul_epi32 )( b, AR[ (j) + 1 ] ) ); \
        NSQ8_HERE( over ); NSQ8_HERE( P2 ); \
        NSQ8_PUT( S[ j ], a ); \
        NSQ8_PUT( S[ (j) + 1 ], b ); } while( 0 )
#define NSQ8_TAP2( odd, j ) do { if( (j) < NSQ8_BOTH ) { \
        const nsq8_v a_ = NSQ8_PICK2( M[ j ][ 0 ], M[ j ][ 1 ] ), b_ = NSQ8_PICK2( M[ (j) + 1 ][ 0 ], M[ (j) + 1 ][ 1 ] ); \
        NSQ8_TAPS( odd, j, a_, b_ ); } } while( 0 )
    /* The search is over: from section NSQ8_BOTH on the survivors alone. Sa, Sb: their sections j - 1 and j of the sample before */
#define NSQ8_JOIN( ) do { \
        if( chain ) R1 = NSQ8_PICK2( R1, R2 ); \
        else        X1 = NSQ8_PICK2( X1, X2 ); \
        Sa = NSQ8_TAKE( S_, from ); \
        Sb = NSQ8_TAKE( S[ NSQ8_BOTH < NSQ4_ORDER ? NSQ8_BOTH : 0 ], from ); } while( 0 )
#define NSQ8_SECTION1( odd, y, x, j ) do { \
        const nsq8_v t_ = (j) + 1 < NSQ4_ORDER ? NSQ8_TAKE( S[ (j) + 1 < NSQ4_ORDER ? (j) + 1 : 0 ], from ) : NSQ8_ZERO; \
        if( !chain ) { \
            y = NSQ8_M( madd52hi_epu64 )( Sa, NSQ8_M( sub_epi64 )( Sb, x ), w52 ); \
        } else if( (j) == NSQ4_ORDER - 1 ) { \
            y = NSQ8_M( madd52hi_epu64 )( odd ? NSQ8_ZERO : Sa, R1, odd ? w52c : w52 ); \
            if( odd ) y = NSQ8_M( sub_epi64 )( Sa, y ); \
        } else { \
            const int plus_ = ( ( (j) - 1 + odd ) & 1 ) == 0; \
            R1 = NSQ8_M( madd52hi_epu64 )( plus_ ? NSQ8_M( sub_epi64 )( Sa, t_ ) : NSQ8_M( sub_epi64 )( t_, Sa ), R1, plus_ ? w52 : w52c ); \
            y  = plus_ ? NSQ8_M( add_epi64 )( t_, R1 ) : NSQ8_M( sub_epi64 )( t_, R1 ); \
        } \
        Sa = Sb; Sb = t_; } while( 0 )
#define NSQ8_SEC2( odd, j ) do { \
        nsq8_v a_, b_; \
        if( (j) < NSQ8_BOTH ) { \
            nsq8_v a1_, a2_; \
            NSQ8_SECTION( odd, a1_, a2_, X1, X2, j ); \
            NSQ8_SECTION( odd, X1, X2, a1_, a2_, (j) + 1 ); \
            a_ = NSQ8_PICK2( a1_, a2_ ); \
            b_ = NSQ8_PICK2( X1, X2 ); \
        } else { \
            if( (j) == NSQ8_BOTH ) NSQ8_JOIN( ); \
            NSQ8_SECTION1( odd, a_, X1, j ); \
            NSQ8_SECTION1( odd, b_, a_, (j) + 1 ); \
            X1 = b_; \
        } \
        NSQ8_TAPS( odd, j, a_, b_ ); } while( 0 )
    /* What NSQ8_SEC left out */
#define NSQ8_MID( odd ) do { \
        if( NSQ8_BOTH <= 2 )  NSQ8_SEC2( odd, 2 ); \
        if( NSQ8_BOTH <= 4 )  NSQ8_SEC2( odd, 4 ); \
        if( NSQ8_BOTH <= 6 )  NSQ8_SEC2( odd, 6 ); \
        if( NSQ8_BOTH <= 8 )  NSQ8_SEC2( odd, 8 ); \
        if( NSQ8_BOTH <= 10 ) NSQ8_SEC2( odd, 10 ); } while( 0 )
    /* For the first section of the sample after: odd is that one's */
#define NSQ8_FIRST( odd ) do { \
        if( chain ) { \
            T0 = NSQ8_ADD( NSQ8_M( srli_epi64 )( NSQ8_M( mul_epu32 )( S[ 0 ], w ), 32 ), X0_c[ odd ] ); \
            X0_c[ odd ] = NSQ8_M( add_epi64 )( X0_c[ odd ], X0_d[ odd ] ); \
        } else T0 = NSQ8_ADD( NSQ8_HIGH( NSQ8_M( mul_epu32 )( S[ 0 ], w ) ), X0_add ); } while( 0 )
    /* Residual and the two levels q and q + 1 around it */
#define NSQ8_QUANT( ) do { \
        const nsq8_v x_ = NSQ8_EACH( run, .x_sc_Q10[ i ] ); \
        nsq8_v t_, u_, q1_, q2_, l1_, l2_, d1_, d2_, b_; \
        P  = NSQ8_SLL( P, 3 ); \
        t_ = NSQ8_M( srai_epi32 )( NSQ8_SUB( K, P ), 4 ); \
        /* u = +-( x - t ) - offset, -t being ~t + 1 */ \
        u_ = NSQ8_ADD( NSQ8_ADD( NSQ8_M( ternarylogic_epi32 )( t_, sign, sign, 0xC3 ), NSQ8_XOR( x_, sign ) ), less_offset ); \
        u_ = NSQ8_M( min_epi32 )( NSQ8_M( max_epi32 )( u_, lo ), hi ); \
        /* The levels in Q14 with the offset: q less sign( q ) * adjust, which is q cut to +-adjust, as q is 0 or at least 2^14 */ \
        q1_ = NSQ8_SLL( NSQ8_M( srai_epi32 )( u_, 10 ), 14 ); \
        q2_ = NSQ8_ADD( q1_, NSQ8_V( 1 << 14 ) ); \
        l1_ = NSQ8_ADD( NSQ8_SUB( q1_, NSQ8_M( min_epi32 )( NSQ8_M( max_epi32 )( q1_, adjust_n ), adjust ) ), offset_Q14 ); \
        l2_ = NSQ8_ADD( NSQ8_SUB( q2_, NSQ8_M( min_epi32 )( NSQ8_M( max_epi32 )( q2_, adjust_n ), adjust ) ), offset_Q14 ); \
        /* Diff_Q14 = +-level + predictions - x, and from it the next sample's first section; -l being ( l ^ sign ) - sign */ \
        x4  = NSQ8_SLL( x_, 4 ); \
        b_  = NSQ8_SUB( NSQ8_ADD( NSQ8_SUB( NSQ8_EACH( run, .LTP_pred_Q14[ i & 7 ] ), x4 ), LPC_pred ), sign ); \
        D1  = NSQ8_ADD( NSQ8_XOR( l1_, sign ), b_ ); \
        D2  = NSQ8_ADD( NSQ8_XOR( l2_, sign ), b_ ); \
        /* Costs, of which only the low halves count */ \
        L1  = NSQ8_M( srai_epi32 )( l1_, 4 ); \
        L2  = NSQ8_M( srai_epi32 )( l2_, 4 ); \
        u_  = NSQ8_ADD( u_, offset ); \
        d1_ = NSQ8_SUB( u_, L1 ); \
        d2_ = NSQ8_SUB( u_, L2 ); \
        rd1 = NSQ8_M( srai_epi32 )( NSQ8_M( madd52lo_epu64 )( NSQ8_M( mul_epi32 )( d1_, d1_ ), NSQ8_M( abs_epi32 )( L1 ), lambda ), 10 ); \
        rd2 = NSQ8_M( srai_epi32 )( NSQ8_M( madd52lo_epu64 )( NSQ8_M( mul_epi32 )( d2_, d2_ ), NSQ8_M( abs_epi32 )( L2 ), lambda ), 10 ); \
        n_AR  = NSQ8_ADD( P, AT ); \
        NSQ8_WIDE( over2, n_AR ); } while( 0 )
    /* Best and second level of each state, and the winners */
#define NSQ8_COST( ) do { \
        lvl8 = NSQ8_M( maskz_mov_epi32 )( NSQ8_M( cmple_epi32_mask )( rd2, rd1 ), NSQ8_V( NSQ8_OTHER ) );        /* the second is better */ \
        RD2 = NSQ8_ADD( RD, NSQ8_M( max_epi32 )( rd1, rd2 ) ); \
        RD  = NSQ8_ADD( RD, NSQ8_M( min_epi32 )( rd1, rd2 ) ); \
        idx  = idx ? idx - 1 : DECISION_DELAY - 1; \
        last = idx + decisionDelay; \
        if( last >= DECISION_DELAY ) last -= DECISION_DELAY; \
        win_v = nsq8_lowest( NSQ8_B( or )( NSQ8_M( slli_epi64 )( RD, 32 ), id ) ); } while( 0 )
    /* Increase the cost of expired states: those whose sample of decisionDelay ago is not the winner's */
#define NSQ8_EXPIRE( ) do { \
        nsq8_v r_; nsq8_k k_; \
        cols = nsq8_owner( own0, own1, age ); \
        r_   = NSQ8_TAKE( s->Rand[ last ], cols ); \
        /* Mostly all states have the same sample there. That is known early, and then the costs need not wait for the winner */ \
        if( NSQ8_M( cmpneq_epi32_mask )( r_, NSQ8_M( permutex_epi64 )( r_, 0 ) ) & 0x5555 ) { \
            k_   = NSQ8_M( cmpneq_epi32_mask )( r_, NSQ8_TAKE( r_, win_v ) ); \
            RD   = NSQ8_M( mask_add_epi32 )( RD,  k_, RD,  NSQ8_V( silk_int32_MAX >> 4 ) ); \
            RD2  = NSQ8_M( mask_add_epi32 )( RD2, k_, RD2, NSQ8_V( silk_int32_MAX >> 4 ) ); \
        } } while( 0 )
    /* Find the worst of the first set and the best of the second, and replace the one if the other is better */
#define NSQ8_REPLACE( ) do { \
        const nsq8_v worst_ = nsq8_lowest( NSQ8_XOR( NSQ8_M( slli_epi64 )( RD, 32 ), not_id ) );  /* ~cost, state */ \
        const nsq8_v best_  = nsq8_lowest( NSQ8_B( or )( NSQ8_M( slli_epi64 )( RD2, 32 ), id ) ); \
        const __mmask8 b_ = NSQ8_M( cmplt_epi64_mask )( best_, NSQ8_B( andnot )( worst_, NSQ8_V64( (opus_int64)0xFFFFFFFF00000000 ) ) ); \
        const __mmask8 t_ = NSQ8_M( mask_testn_epi64_mask )( b_, NSQ8_XOR( worst_, id ), NSQ8_V64( 7 ) ); \
        from   = NSQ8_M( mask_mov_epi64 )( id, t_, best_ ); \
        second = NSQ8_M( maskz_mov_epi64 )( t_, NSQ8_V64( NSQ8_OTHER ) ); } while( 0 )
#define NSQ8_SELECT( ) do { \
        sel8 = NSQ8_M( ternarylogic_epi64 )( from, NSQ8_TAKE( lvl8, from ), second, 0x56 );        /* ( from | level ) ^ second */ \
        RD   = NSQ8_M( permutex2var_epi64 )( RD, NSQ8_B( or )( from, second ), RD2 ); } while( 0 )
    /* Write samples from winners to output and long-term filter states */
#define NSQ8_OUT( ) do { \
        if( subfr > 0 || i >= decisionDelay ) { \
            nsq8_ints( NSQ8_TAKE( cols, win_v ), win ); \
            for( r = 0; r < NSQ8_RUNS; r++ ) { \
                const opus_int c_ = 2 * win[ r ]; \
                nsq8_run *const o_ = &run[ r ]; \
                o_->pulses[ i - decisionDelay ] = (opus_int8)silk_RSHIFT_ROUND( ( (const nsq4_i32 *)&s->Q_Q10[ last ] )[ c_ ], 10 ); \
                o_->pxq[ i - decisionDelay ] = (opus_int16)silk_SAT16( silk_RSHIFT_ROUND( \
                    silk_SMULWW( ( (const nsq4_i32 *)&s->Xq_Q14[ last ] )[ c_ ], o_->delayedGain_Q10[ last ] ), 8 ) ); \
                o_->NSQ->sLTP_shp_Q14[ shp_start - decisionDelay + i ] = ( (const nsq4_i32 *)&s->Shape_Q14[ last ] )[ c_ ]; \
                o_->sLTP_Q15[ ltp_start - decisionDelay + i ] = ( (const nsq4_i32 *)&s->Pred_Q15[ last ] )[ c_ ]; \
            } \
        } } while( 0 )
#define NSQ8_UPDATE( ) do { \
        const nsq8_v q_ = NSQ8_PICK2( L1, L2 ); \
        Diff  = NSQ8_PICK2( D1, D2 ); \
        xq_v  = NSQ8_ADD( Diff, x4 ); \
        LF_AR = NSQ8_SUB( Diff, NSQ8_TAKE( n_AR, from ) ); \
        Shape = NSQ8_SUB( LF_AR, NSQ8_TAKE( n_LF, from ) ); \
        Seed  = NSQ8_ADD( NSQ8_TAKE( Seed, from ), NSQ8_M( srai_epi32 )( NSQ8_ADD( q_, NSQ8_V( 512 ) ), 10 ) ); \
        SeedInit = NSQ8_TAKE( SeedInit, from ); \
        own0  = NSQ8_TAKE( own0, from ); \
        own1  = NSQ8_TAKE( own1, from ); \
        own0  = NSQ8_B( or )( NSQ8_M( add_epi64 )( own0, own0 ), id0 ); \
        own1  = NSQ8_B( or )( NSQ8_M( add_epi64 )( own1, own1 ), id1 ); \
        s->Xq_Q14[    idx ] = xq_v; \
        s->Q_Q10[     idx ] = q_; \
        s->Pred_Q15[  idx ] = NSQ8_SLL( NSQ8_SUB( xq_v, NSQ8_TAKE( LPC_pred, from ) ), 1 ); \
        s->Shape_Q14[ idx ] = Shape; \
        s->Rand[      idx ] = Seed; \
        for( r = 0; r < NSQ8_RUNS; r++ ) run[ r ].delayedGain_Q10[ idx ] = silk_RSHIFT( run[ r ].Gains_Q16[ k_subfr ], 6 ); } while( 0 )
    /* Short-term prediction: this sample's part in the prediction m + 1 samples on, in the high halves */
#define NSQ8_LPC( m ) do { if( (m) < order ) NSQ8_PUT( A[ m ], NSQ8_ADD( NSQ8_TAKE( A[ (m) + 1 ], from ), NSQ8_M( mul_epi32 )( xq_v, a[ m ] ) ) ); } while( 0 )

    for( j = 0; j < NSQ4_ORDER; j++ ) {
        AR[ j ] = NSQ8_V( (opus_int32)( (opus_uint32)AR_shp_Q13[ j ] << 16 ) );
        AR_sum += AR_shp_Q13[ j ];
        AR_2[ j & 1 ] += AR_shp_Q13[ j ];
        AR_m[ j & 1 ] += AR_shp_Q13[ j ] * ( j >> 1 );
    }
    if( chain ) {
        /* What the biases come to, see above */
        const opus_int64 a = NSQ_CHAIN_A, b = NSQ_CHAIN_B, wa = (opus_int64)warping_Q16 * ( a >> 16 ), wb = warping_Q16 * ( b >> 16 );
        const opus_int64 da = wa - b, db = a - wb, base[ 2 ] = { NSQ4_BIAS, NSQ4_BIAS };
        const opus_int   d = NSQ_CHAIN_D;
        for( j = 0; j < NSQ4_ORDER; j++ ) base_j[ j ] = base[ j & 1 ] + ( j >> 1 ) * ( j & 1 ? db : da ) - NSQ4_BIAS;
        X0_c[ 0 ] = NSQ8_V64( NSQ4_BIAS - a - ( warping_Q16 << 14 ) );
        X0_d[ 0 ] = NSQ8_V64( db - 2 * a );
        X0_c[ 1 ] = NSQ8_V64( NSQ4_BIAS + da + 2 * b - ( warping_Q16 << 14 ) );
        X0_d[ 1 ] = NSQ8_V64( da + 2 * b - d * warping_Q16 );
        K_c[ 0 ]  = NSQ8_V( 8 * ( NSQ4_ORDER / 2 - ( ( NSQ4_BIAS >> 16 ) * ( AR_2[ 0 ] - AR_2[ 1 ] ) + d * AR_m[ 0 ] ) ) );
        K_d[ 0 ]  = NSQ8_V( -8 * d * AR_2[ 0 ] );
        K_c[ 1 ]  = NSQ8_V( 8 * ( NSQ4_ORDER / 2 - ( ( NSQ4_BIAS >> 16 ) * ( AR_2[ 0 ] + AR_2[ 1 ] ) + d * ( AR_m[ 1 ] + AR_2[ 1 ] ) ) ) );
        K_d[ 1 ]  = NSQ8_V( -8 * d * AR_2[ 1 ] );
    }
    K_add = NSQ8_V( (opus_int32)( 8 * ( NSQ4_ORDER / 2 - (opus_uint32)AR_sum * ( NSQ4_BIAS >> 16 ) ) ) );
    for( j = 0; j < order; j++ ) {
        a[ j ] = NSQ8_V( (opus_int32)( (opus_uint32)a_Q12[ j ] << 16 ) );
    }
    for( j = 0; j < order; j++ ) {
        nsq8_v t = NSQ8_V( order >> 1 );
        for( k = j; k < order; k++ ) {
            t = NSQ8_ADD( t, NSQ8_M( mul_epi32 )( s->sLPC_Q14[ k - j ], a[ k ] ) );
        }
        A[ j ] = t;
    }
    A[ order ] = NSQ8_V( order >> 1 );
    for( r = 0; r < NSQ8_RUNS; r++ ) for( j = 0; j < 8; j++ ) run[ r ].LTP_pred_Q14[ j ] = run[ r ].n_LTP_Q14[ j ] = 0;

    Diff = s->Diff_Q14; LF_AR = s->LF_AR_Q14; Shape = s->Shape_Q14[ idx ]; RD = s->RD_Q10; Seed = s->Seed; SeedInit = s->SeedInit;
    own0 = s->own0; own1 = s->own1; over = s->over; over2 = NSQ8_ZERO;
    for( j = 0; j < NSQ4_ORDER; j++ ) {
        over = NSQ8_B( or )( over, s->sAR2[ j ] );
        if( chain ) S[ j ] = NSQ8_M( add_epi64 )( NSQ8_M( maskz_mov_epi32 )( NSQ8_LOW, s->sAR2[ j ] ), NSQ8_V64( base_j[ j ] ) );
        else        S[ j ] = NSQ8_M( mask_mov_epi32 )( s->sAR2[ j ], NSQ8_UPPER, NSQ8_V( j * high_j ) );
    }
    sel8 = from = id;
    D1 = D2 = Diff;
    NSQ8_FIRST( 0 );
    NSQ8_COMMON( );
    NSQ8_BASE( 0 );
    NSQ8_SEC0( 0 );
#define NSQ8_ALL_SEC( odd ) do { \
        NSQ8_SEC( odd, 1 ); NSQ8_SEC( odd, 2 ); NSQ8_SEC( odd, 3 ); NSQ8_SEC( odd, 4 ); NSQ8_SEC( odd, 5 ); NSQ8_SEC( odd, 6 ); \
        NSQ8_SEC( odd, 7 ); NSQ8_SEC( odd, 8 ); NSQ8_SEC( odd, 9 ); NSQ8_SEC( odd, 10 ); NSQ8_SEC( odd, 11 ); \
        P = P2 = NSQ8_ZERO; \
        NSQ8_MID( odd ); NSQ8_SEC2( odd, 12 ); NSQ8_SEC2( odd, 14 ); NSQ8_SEC2( odd, 16 ); NSQ8_SEC2( odd, 18 ); NSQ8_SEC2( odd, 20 ); NSQ8_SEC2( odd, 22 ); \
        NSQ8_TAP2( odd, 0 ); NSQ8_TAP2( odd, 2 ); NSQ8_TAP2( odd, 4 ); NSQ8_TAP2( odd, 6 ); NSQ8_TAP2( odd, 8 ); NSQ8_TAP2( odd, 10 ); } while( 0 )
    NSQ8_ALL_SEC( 0 );
    NSQ8_FIRST( 1 );
    P = NSQ8_HIGH( NSQ8_ADD( P, P2 ) );

    /* A sample after its quantisation: the decision on it, and the next one through the filter */
#define NSQ8_STEP( odd ) do { \
        NSQ8_SEC0( odd ); NSQ8_SEC( odd, 1 ); NSQ8_COST( ); NSQ8_EXPIRE( ); NSQ8_SEC( odd, 2 ); NSQ8_SEC( odd, 3 ); NSQ8_REPLACE( ); \
        NSQ8_SELECT( ); \
        NSQ8_SEC( odd, 4 ); NSQ8_SEC( odd, 5 ); NSQ8_SEC( odd, 6 ); NSQ8_SEC( odd, 7 ); NSQ8_SEC( odd, 8 ); \
        NSQ8_OUT( ); NSQ8_SEC( odd, 9 ); NSQ8_SEC( odd, 10 ); NSQ8_SEC( odd, 11 ); NSQ8_UPDATE( ); NSQ8_COMMON( ); NSQ8_LPC( 0 ); NSQ8_BASE( odd ); \
        P = P2 = NSQ8_ZERO; \
        NSQ8_MID( odd ); NSQ8_SEC2( odd, 12 ); NSQ8_TAP2( odd, 0 ); NSQ8_FIRST( !(odd) ); NSQ8_LPC( 1 ); NSQ8_LPC( 2 ); \
        NSQ8_SEC2( odd, 14 ); NSQ8_TAP2( odd, 2 ); NSQ8_LPC( 3 ); NSQ8_LPC( 4 ); \
        NSQ8_SEC2( odd, 16 ); NSQ8_TAP2( odd, 4 ); NSQ8_LPC( 5 ); NSQ8_LPC( 6 ); NSQ8_LPC( 7 ); \
        NSQ8_SEC2( odd, 18 ); NSQ8_TAP2( odd, 6 ); NSQ8_LPC( 8 ); NSQ8_LPC( 9 ); NSQ8_LPC( 10 ); \
        NSQ8_SEC2( odd, 20 ); NSQ8_TAP2( odd, 8 ); NSQ8_LPC( 11 ); NSQ8_LPC( 12 ); NSQ8_LPC( 13 ); \
        NSQ8_SEC2( odd, 22 ); NSQ8_TAP2( odd, 10 ); NSQ8_LPC( 14 ); NSQ8_LPC( 15 ); \
        P = NSQ8_HIGH( NSQ8_ADD( P, P2 ) ); } while( 0 )

    for( i = 0; ; i++ ) {
        NSQ8_QUANT( );
        NSQ8_STEP( 1 );
        i++;
        NSQ8_QUANT( );
        if( i == length - 1 ) break;                /* length is even */
        NSQ8_STEP( 0 );
    }
    /* The last sample: its decision, and the filter states with it */
    NSQ8_COST( ); NSQ8_EXPIRE( ); NSQ8_REPLACE( ); NSQ8_OUT( ); NSQ8_SELECT( );
    NSQ8_UPDATE( );
    for( j = 0; j < NSQ4_ORDER; j++ ) {
        s->sAR2[ j ] = NSQ8_TAKE( S[ j ], from );
        if( chain && ( j & 1 ) ) s->sAR2[ j ] = NSQ8_SUB( s->sAR2[ j ], NSQ8_V( ( ( j + length ) >> 1 ) * ( NSQ_CHAIN_D * 65536 ) ) );
    }
    s->Diff_Q14 = Diff; s->LF_AR_Q14 = LF_AR; s->RD_Q10 = RD; s->Seed = Seed; s->SeedInit = SeedInit; s->own0 = own0; s->own1 = own1;
    NSQ8_WIDE( over2, LF_AR );
    over2   = NSQ8_B( or )( over2, NSQ8_SLL( over2, 1 ) );
    s->over = NSQ8_B( or )( over, over2 );
    for( j = 0; j < order; j++ ) {
        const opus_int slot = idx + j < DECISION_DELAY ? idx + j : idx + j - DECISION_DELAY;
        s->sLPC_Q14[ j ] = NSQ8_TAKE( s->Xq_Q14[ slot ], nsq8_owner( own0, own1, NSQ8_V64( j ) ) );
    }
    for( r = 0; r < NSQ8_RUNS; r++ ) {
        run[ r ].NSQ->sLTP_shp_buf_idx += length;
        run[ r ].NSQ->sLTP_buf_idx     += length;
    }
    *smpl_buf_idx = idx;
}

#define NSQ8_ORDER_FN( name, n, chain ) \
static __attribute__(( noinline )) void name( nsq8_state *s, nsq8_run run[ NSQ8_RUNS ], opus_int voiced, const opus_int16 a_Q12[], const opus_int16 b_Q14[], \
    const opus_int16 AR_shp_Q13[], opus_int lag, opus_int32 HarmShapeFIRPacked_Q14, opus_int Tilt_Q14, opus_int32 LF_shp_Q14, opus_int k_subfr, \
    opus_int Lambda_Q10, opus_int offset_Q10, opus_int length, opus_int subfr, opus_int warping_Q16, opus_int *smpl_buf_idx, opus_int decisionDelay ) \
{ nsq8_subframe( s, run, voiced, a_Q12, b_Q14, AR_shp_Q13, lag, HarmShapeFIRPacked_Q14, Tilt_Q14, LF_shp_Q14, k_subfr, Lambda_Q10, offset_Q10, \
    length, subfr, n, chain, warping_Q16, smpl_buf_idx, decisionDelay ); }
NSQ8_ORDER_FN( nsq8_subframe_chain, 16, 1 )
NSQ8_ORDER_FN( nsq8_subframe_16, 16, 0 )
NSQ8_ORDER_FN( nsq8_subframe_10, 10, 0 )

/* silk_NSQ_del_dec_c() twice. run[ r ].NSQ, two copies of one state, .Gains_Q16 and .pulses are set. Returns 1 if it did the frame and
 * Seed[ r ] is run r's new seed; 0 if the C has to, and then the states are spoiled. */
static __attribute__(( noinline )) opus_int silk_NSQ_del_dec_runs(
    const silk_encoder_state    *psEncC,
    nsq8_run                    run[ NSQ8_RUNS ],
    opus_int8                   Seed[ NSQ8_RUNS ],
    const SideInfoIndices       *psIndices,
    const opus_int16            x16[],
    const opus_int16            *PredCoef_Q12,
    const opus_int16            LTPCoef_Q14[ LTP_ORDER * MAX_NB_SUBFR ],
    const opus_int16            AR_Q13[ MAX_NB_SUBFR * MAX_SHAPE_LPC_ORDER ],
    const opus_int              HarmShapeGain_Q14[ MAX_NB_SUBFR ],
    const opus_int              Tilt_Q14[ MAX_NB_SUBFR ],
    const opus_int32            LF_shp_Q14[ MAX_NB_SUBFR ],
    const opus_int              pitchL[ MAX_NB_SUBFR ],
    const opus_int              Lambda_Q10,
    const opus_int              LTP_scale_Q14
)
{
    nsq8_state      st, *s = &st;
    const silk_nsq_state *const from = run[ 0 ].NSQ;
    opus_int        i, k, r, lag, start_idx, LSF_interpolation_flag, win[ NSQ8_RUNS ], subfr, smpl_buf_idx, decisionDelay, offset_Q10, rewhite;
    const opus_int  mem = psEncC->ltp_mem_length, len = psEncC->subfr_length, voiced = psIndices->signalType == TYPE_VOICED;

    if( psEncC->nStatesDelayedDecision != 4 || psEncC->shapingLPCOrder != NSQ4_ORDER || Lambda_Q10 < 0 || Lambda_Q10 > 2048 ||
        psEncC->warping_Q16 <= 0 || psEncC->warping_Q16 > 32767 || ( psEncC->warping_Q16 & 1 ) ||
        ( psEncC->predictLPCOrder != 16 && psEncC->predictLPCOrder != 10 ) ) return 0;

    lag           = from->lagPrev;
    decisionDelay = silk_min_int( DECISION_DELAY, len );
    if( voiced ) {
        for( k = 0; k < psEncC->nb_subfr; k++ ) decisionDelay = silk_min_int( decisionDelay, pitchL[ k ] - LTP_ORDER / 2 - 1 );
    } else if( lag > 0 ) {
        decisionDelay = silk_min_int( decisionDelay, lag - LTP_ORDER / 2 - 1 );
    }
    if( decisionDelay < 1 ) return 0;

    OPUS_CLEAR( (opus_uint8 *)s->Rand, sizeof( *s ) - offsetof( nsq8_state, Rand ) );      /* as in silk_NSQ_del_dec_avx2() */
    s->Seed      = NSQ8_B( and )( NSQ8_ADD( NSQ8_SETR( 0, 1, 2, 3, 0, 1, 2, 3 ), NSQ8_V( psIndices->Seed ) ), NSQ8_V( 3 ) );
    s->SeedInit  = s->Seed;
    s->LF_AR_Q14 = NSQ8_V( from->sLF_AR_shp_Q14 );
    s->Diff_Q14  = NSQ8_V( from->sDiff_shp_Q14 );
    s->Shape_Q14[ 0 ] = NSQ8_V( from->sLTP_shp_Q14[ mem - 1 ] );
    s->own0      = NSQ8_SETR( 0, -1, 0, -1, 0, -1, 0, -1 );
    s->own1      = NSQ8_SETR( 0, 0, -2, -2, 0, 0, -2, -2 );
    for( i = 0; i < MAX_LPC_ORDER; i++ ) s->sLPC_Q14[ i ] = NSQ8_V( from->sLPC_Q14[ NSQ_LPC_BUF_LENGTH - 1 - i ] );
    for( i = 0; i < NSQ4_ORDER; i++ )    s->sAR2[ i ] = NSQ8_V( silk_ADD32_ovflw( from->sAR2_Q14[ i ], NSQ4_BIAS ) );

    offset_Q10             = silk_Quantization_Offsets_Q10[ psIndices->signalType >> 1 ][ psIndices->quantOffsetType ];
    smpl_buf_idx           = 0;
    LSF_interpolation_flag = psIndices->NLSFInterpCoef_Q2 == 4 ? 0 : 1;
    for( r = 0; r < NSQ8_RUNS; r++ ) {
        run[ r ].pxq                   = &run[ r ].NSQ->xq[ mem ];
        run[ r ].NSQ->sLTP_shp_buf_idx = mem;
        run[ r ].NSQ->sLTP_buf_idx     = mem;
    }
    subfr = 0;
    for( k = 0; k < psEncC->nb_subfr; k++ ) {
        const opus_int16 *A_Q12 = &PredCoef_Q12[ ( ( k >> 1 ) | ( 1 - LSF_interpolation_flag ) ) * MAX_LPC_ORDER ];
        opus_int32 HarmShapeFIRPacked_Q14, gain_adj_Q16[ NSQ8_RUNS ];

        HarmShapeFIRPacked_Q14  = silk_RSHIFT( HarmShapeGain_Q14[ k ], 2 );
        HarmShapeFIRPacked_Q14 |= silk_LSHIFT( (opus_int32)silk_RSHIFT( HarmShapeGain_Q14[ k ], 1 ), 16 );
        rewhite = 0;
        if( voiced ) {
            lag = pitchL[ k ];
            /* Re-whitening */
            if( ( k & ( 3 - silk_LSHIFT( LSF_interpolation_flag, 1 ) ) ) == 0 ) {
                if( k == 2 ) {
                    /* Reset delayed decisions */
                    nsq8_winners( s->RD_Q10, win );
                    s->RD_Q10  = NSQ8_ADD( s->RD_Q10, NSQ8_V( silk_int32_MAX >> 4 ) );
                    for( r = 0; r < NSQ8_RUNS; r++ ) ( (nsq4_i32 *)&s->RD_Q10 )[ 2 * win[ r ] ] -= silk_int32_MAX >> 4;
                    nsq8_copy_winners( s, decisionDelay, smpl_buf_idx, win, run, 1, 0, 14 );
                    subfr = 0;
                }
                start_idx = mem - lag - psEncC->predictLPCOrder - LTP_ORDER / 2;
                celt_assert( start_idx > 0 );
                for( r = 0; r < NSQ8_RUNS; r++ ) {
                    silk_LPC_analysis_filter( &run[ r ].sLTP[ start_idx ], &run[ r ].NSQ->xq[ start_idx + k * len ], A_Q12, mem - start_idx, psEncC->predictLPCOrder, psEncC->arch );
                    run[ r ].NSQ->sLTP_buf_idx = mem;
                }
                rewhite = 1;
            }
        }

        /* silk_nsq_del_dec_scale_states() */
        for( r = 0; r < NSQ8_RUNS; r++ ) {
            nsq8_run         *const o    = &run[ r ];
            silk_nsq_state   *const NSQ  = o->NSQ;
            const opus_int32 gain        = o->Gains_Q16[ k ];
            opus_int32       inv_gain_Q31 = silk_INVERSE32_varQ( silk_max( gain, 1 ), 47 );
            NSQ->rewhite_flag = rewhite;
            nsq4_smulww16( o->x_sc_Q10, x16, len, silk_RSHIFT_ROUND( inv_gain_Q31, 5 ) );
            if( rewhite ) {
                if( k == 0 ) inv_gain_Q31 = silk_LSHIFT( silk_SMULWB( inv_gain_Q31, LTP_scale_Q14 ), 2 );
                i = NSQ->sLTP_buf_idx - pitchL[ k ] - LTP_ORDER / 2;
                nsq4_smulww16( &o->sLTP_Q15[ i ], &o->sLTP[ i ], NSQ->sLTP_buf_idx - i, inv_gain_Q31 );
            }
            gain_adj_Q16[ r ] = 1 << 16;                                        /* leaves everything as it is */
            if( gain != NSQ->prev_gain_Q16 ) {
                gain_adj_Q16[ r ] = silk_DIV32_varQ( NSQ->prev_gain_Q16, gain, 16 );
                nsq4_smulww( &NSQ->sLTP_shp_Q14[ NSQ->sLTP_shp_buf_idx - mem ], mem, gain_adj_Q16[ r ] );
                if( voiced && !rewhite ) {
                    i = NSQ->sLTP_buf_idx - pitchL[ k ] - LTP_ORDER / 2;
                    nsq4_smulww( &o->sLTP_Q15[ i ], NSQ->sLTP_buf_idx - decisionDelay - i, gain_adj_Q16[ r ] );
                }
                NSQ->prev_gain_Q16 = gain;
            }
        }
        if( gain_adj_Q16[ 0 ] != 1 << 16 || gain_adj_Q16[ NSQ8_RUNS - 1 ] != 1 << 16 ) {
            const nsq8_v g = NSQ8_EACH( gain_adj_Q16, ), bias = NSQ8_V( NSQ4_BIAS );
            s->LF_AR_Q14 = NSQ8_MULW( s->LF_AR_Q14, g );
            s->Diff_Q14  = NSQ8_MULW( s->Diff_Q14, g );
            for( i = 0; i < MAX_LPC_ORDER; i++ ) s->sLPC_Q14[ i ] = NSQ8_MULW( s->sLPC_Q14[ i ], g );
            for( i = 0; i < NSQ4_ORDER; i++ )    s->sAR2[ i ] = NSQ8_ADD( NSQ8_MULW( NSQ8_SUB( s->sAR2[ i ], bias ), g ), bias );
            for( i = 0; i < DECISION_DELAY; i++ ) {
                s->Pred_Q15[  i ] = NSQ8_MULW( s->Pred_Q15[  i ], g );
                s->Shape_Q14[ i ] = NSQ8_MULW( s->Shape_Q14[ i ], g );
            }
        }

        ( psEncC->predictLPCOrder == 16 ? psEncC->warping_Q16 == NSQ_CHAIN_W ? nsq8_subframe_chain : nsq8_subframe_16 : nsq8_subframe_10 )( s, run, voiced, A_Q12, &LTPCoef_Q14[ k * LTP_ORDER ],
            &AR_Q13[ k * MAX_SHAPE_LPC_ORDER ], lag, HarmShapeFIRPacked_Q14, Tilt_Q14[ k ], LF_shp_Q14[ k ], k, Lambda_Q10, offset_Q10, len, subfr++,
            psEncC->warping_Q16, &smpl_buf_idx, decisionDelay );
        if( NSQ8_M( movepi32_mask )( s->over ) & NSQ8_LOW ) return 0;
        x16 += len;
        for( r = 0; r < NSQ8_RUNS; r++ ) {
            run[ r ].pulses += len;
            run[ r ].pxq    += len;
        }
    }

    /* Copy final part of signals from winner states to output and long-term filter states */
    nsq8_winners( s->RD_Q10, win );
    nsq8_copy_winners( s, decisionDelay, smpl_buf_idx, win, run, psEncC->nb_subfr - 1, 6, 8 );
    for( r = 0; r < NSQ8_RUNS; r++ ) {
        silk_nsq_state *const NSQ = run[ r ].NSQ;
        const opus_int lane = win[ r ];
        Seed[ r ] = (opus_int8)nsq8_get( &s->SeedInit, lane );
        for( i = 0; i < psEncC->predictLPCOrder; i++ ) NSQ->sLPC_Q14[ NSQ_LPC_BUF_LENGTH - 1 - i ] = nsq8_get( &s->sLPC_Q14[ i ], lane );
        for( ; i < NSQ_LPC_BUF_LENGTH; i++ ) {
            /* the C keeps 16 samples for a predictor of order 10 too */
            const opus_int slot = smpl_buf_idx + i < DECISION_DELAY ? smpl_buf_idx + i : smpl_buf_idx + i - DECISION_DELAY;
            const nsq8_v v = NSQ8_TAKE( s->Xq_Q14[ slot ], nsq8_owner( s->own0, s->own1, NSQ8_V64( i ) ) );
            NSQ->sLPC_Q14[ NSQ_LPC_BUF_LENGTH - 1 - i ] = nsq8_get( &v, lane );
        }
        for( i = 0; i < NSQ4_ORDER; i++ ) NSQ->sAR2_Q14[ i ] = silk_SUB32_ovflw( nsq8_get( &s->sAR2[ i ], lane ), NSQ4_BIAS );
        NSQ->sLF_AR_shp_Q14 = nsq8_get( &s->LF_AR_Q14, lane );
        NSQ->sDiff_shp_Q14  = nsq8_get( &s->Diff_Q14, lane );
        NSQ->lagPrev        = pitchL[ psEncC->nb_subfr - 1 ];
        silk_memmove( NSQ->xq,           &NSQ->xq[           psEncC->frame_length ], mem * sizeof( opus_int16 ) );
        silk_memmove( NSQ->sLTP_shp_Q14, &NSQ->sLTP_shp_Q14[ psEncC->frame_length ], mem * sizeof( opus_int32 ) );
    }
    return 1;
}

#if NSQ8_RUNS == 1
/* As silk_NSQ_del_dec_avx2() */
static opus_int silk_NSQ_del_dec_avx512(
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
    silk_nsq_state       before;
    nsq8_run             run[ 1 ];
    opus_int8            Seed[ 1 ];

    OPUS_COPY( &before, NSQ, 1 );
    run[ 0 ].NSQ       = NSQ;
    run[ 0 ].Gains_Q16 = Gains_Q16;
    run[ 0 ].pulses    = pulses;
    if( !silk_NSQ_del_dec_runs( psEncC, run, Seed, psIndices, x16, PredCoef_Q12, LTPCoef_Q14, AR_Q13, HarmShapeGain_Q14, Tilt_Q14, LF_shp_Q14, pitchL,
            Lambda_Q10, LTP_scale_Q14 ) ) {
        *NSQ = before;
        return 0;
    }
    psIndices->Seed = Seed[ 0 ];
    return 1;
}

#else
/* The frame's first quantiser run, if it was done together with the redundant copy's */
typedef struct {
    opus_int        valid;
    opus_int8       Seed;
    silk_nsq_state  *NSQ;               /* the state after it; the pulses are in place */
} nsq_ahead;

/* silk_NSQ_wrapper_FLP() for the redundant copy, with the gains in psEncCtrl, and for the frame, with Gains. The rest of psEncCtrl and of the
 * indices is the same for both, and so are its conversions. ahead->NSQ is filled in. Returns 0 if nothing has been done. */
static opus_int silk_NSQ_wrapper_pair(
    silk_encoder_state_FLP          *psEnc,
    const silk_encoder_control_FLP  *psEncCtrl,
    const silk_float                Gains[ MAX_NB_SUBFR ],
    SideInfoIndices                 *psIndices_LBRR,
    silk_nsq_state                  *psNSQ_LBRR,        /* a copy of psEnc->sCmn.sNSQ, also if 0 is returned */
    opus_int8                       pulses_LBRR[],
    nsq_ahead                       *ahead,
    const silk_float                x[]
)
{
    const silk_encoder_state *const psEncC = &psEnc->sCmn;
    opus_int     i, j, r;
    nsq8_run     run[ NSQ8_RUNS ];
    opus_int8    Seed[ NSQ8_RUNS ];
    opus_int16   x16[ MAX_FRAME_LENGTH ];
    opus_int32   Gains_Q16[ 2 ][ MAX_NB_SUBFR ];
    silk_DWORD_ALIGN opus_int16 PredCoef_Q12[ 2 ][ MAX_LPC_ORDER ];
    opus_int16   LTPCoef_Q14[ LTP_ORDER * MAX_NB_SUBFR ];
    opus_int16   AR_Q13[ MAX_NB_SUBFR * MAX_SHAPE_LPC_ORDER ];
    opus_int32   LF_shp_Q14[ MAX_NB_SUBFR ];
    opus_int     Tilt_Q14[ MAX_NB_SUBFR ], HarmShapeGain_Q14[ MAX_NB_SUBFR ];

    if( psEncC->nStatesDelayedDecision != 4 || psEncC->shapingLPCOrder != NSQ4_ORDER ) return 0;

    for( i = 0; i < psEncC->nb_subfr; i++ ) {
        for( j = 0; j < psEncC->shapingLPCOrder; j++ ) {
            AR_Q13[ i * MAX_SHAPE_LPC_ORDER + j ] = silk_float2int( psEncCtrl->AR[ i * MAX_SHAPE_LPC_ORDER + j ] * 8192.0f );
        }
        LF_shp_Q14[ i ] =   silk_LSHIFT32( silk_float2int( psEncCtrl->LF_AR_shp[ i ]     * 16384.0f ), 16 ) |
                              (opus_uint16)silk_float2int( psEncCtrl->LF_MA_shp[ i ]     * 16384.0f );
        Tilt_Q14[ i ]   =        (opus_int)silk_float2int( psEncCtrl->Tilt[ i ]          * 16384.0f );
        HarmShapeGain_Q14[ i ] = (opus_int)silk_float2int( psEncCtrl->HarmShapeGain[ i ] * 16384.0f );
        Gains_Q16[ 0 ][ i ] = silk_float2int( psEncCtrl->Gains[ i ] * 65536.0f );
        Gains_Q16[ 1 ][ i ] = silk_float2int( Gains[ i ] * 65536.0f );
        silk_assert( Gains_Q16[ 0 ][ i ] > 0 && Gains_Q16[ 1 ][ i ] > 0 );
    }
    for( i = 0; i < psEncC->nb_subfr * LTP_ORDER; i++ ) {
        LTPCoef_Q14[ i ] = (opus_int16)silk_float2int( psEncCtrl->LTPCoef[ i ] * 16384.0f );
    }
    for( j = 0; j < 2; j++ ) {
        for( i = 0; i < psEncC->predictLPCOrder; i++ ) {
            PredCoef_Q12[ j ][ i ] = (opus_int16)silk_float2int( psEncCtrl->PredCoef[ j ][ i ] * 4096.0f );
        }
    }
    for( i = 0; i < psEncC->frame_length; i++ ) {
        x16[ i ] = silk_float2int( x[ i ] );
    }

    OPUS_COPY( ahead->NSQ, &psEncC->sNSQ, 1 );
    run[ 0 ].NSQ    = psNSQ_LBRR;
    run[ 0 ].pulses = pulses_LBRR;
    run[ 1 ].NSQ    = ahead->NSQ;
    run[ 1 ].pulses = psEnc->sCmn.pulses;
    for( r = 0; r < NSQ8_RUNS; r++ ) run[ r ].Gains_Q16 = Gains_Q16[ r ];
    ahead->valid = silk_NSQ_del_dec_runs( psEncC, run, Seed, psIndices_LBRR, x16, PredCoef_Q12[ 0 ], LTPCoef_Q14, AR_Q13, HarmShapeGain_Q14, Tilt_Q14,
        LF_shp_Q14, psEncCtrl->pitchL, (opus_int)silk_float2int( psEncCtrl->Lambda * 1024.0f ),
        psIndices_LBRR->signalType == TYPE_VOICED ? silk_LTPScales_table_Q14[ psIndices_LBRR->LTP_scaleIndex ] : 0 );
    if( ahead->valid ) {
        psIndices_LBRR->Seed = Seed[ 0 ];
        ahead->Seed          = Seed[ 1 ];
    } else {
        OPUS_COPY( psNSQ_LBRR, &psEncC->sNSQ, 1 );
    }
    return ahead->valid;
}
#endif

#endif

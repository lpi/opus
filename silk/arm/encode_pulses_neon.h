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

/* NEON for encode_pulses.c: the sums of the pulses and the list of symbols, sixteen pulses at a time.
   Only included under OPUS_ARM_NEON_EXACT; everything here is static. */
#ifndef SILK_ENCODE_PULSES_NEON_H
#define SILK_ENCODE_PULSES_NEON_H

#include <arm_neon.h>
#include "main.h"

#define PULSES_NEON_MAX_SUM 6 /* shell_entries_neon() takes blocks with up to so many pulses */

/* Absolute values of a block, shifted until all sums are within silk_max_pulses_table, and the sums of the shell coder's tree:
   sums[ 0..7 ] of two pulses, [ 8..11 ] of four, [ 12..13 ] of eight, [ 14 ] of all; [ 15 ] = 0. Returns the shift. */
static OPUS_INLINE opus_int pulse_sums_neon( opus_uint8 *abs_pulses, opus_uint8 *sums, const opus_int8 *pulses )
{
    static const opus_uint8 max_sums[ 16 ] = { 8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 12, 12, 16, 0 }; /* silk_max_pulses_table */
    const uint8x16_t max = vld1q_u8( max_sums );
    uint8x16_t x = vreinterpretq_u8_s8( vabsq_s8( vld1q_s8( pulses ) ) ); /* 128 for -128 */
    opus_int shift = 0;
    while( 1 ) {
        /* a pulse over 9 is as much too large as 9 is, and with 9 nothing wraps */
        const uint8x16_t c = vminq_u8( x, vdupq_n_u8( 9 ) );
        const uint8x8_t p1 = vpadd_u8( vget_low_u8( c ), vget_high_u8( c ) );
        const uint8x8_t p2 = vpadd_u8( p1, vdup_n_u8( 0 ) );
        const uint8x8_t p3 = vpadd_u8( p2, vdup_n_u8( 0 ) );
        const uint8x8_t p4 = vpadd_u8( p3, vdup_n_u8( 0 ) );
        const uint16x4_t p34 = vzip1_u16( vreinterpret_u16_u8( p3 ), vreinterpret_u16_u8( p4 ) );
        const uint8x16_t s = vcombine_u8( p1, vreinterpret_u8_u32( vzip1_u32( vreinterpret_u32_u8( p2 ), vreinterpret_u32_u16( p34 ) ) ) );
        const uint64x2_t over = vreinterpretq_u64_u8( vcgtq_u8( s, max ) );
        if( vget_lane_u64( vorr_u64( vget_low_u64( over ), vget_high_u64( over ) ), 0 ) == 0 ) {
            vst1q_u8( abs_pulses, x );
            vst1q_u8( sums, s );
            return shift;
        }
        x = vshrq_n_u8( x, 1 );
        shift++;
    }
}

/* pulse_sums_neon() for four blocks, without shifts: all[ 0..3 ] = the sums of the blocks. Returns 0 if every sum is within its limit;
   otherwise a block needs a shift, and what was written is of no use. */
static OPUS_INLINE uint8x16_t pulse_sums4_neon( opus_uint8 *abs_pulses, opus_uint8 *sums, opus_uint8 *all, const opus_int8 *pulses )
{
    const uint8x16_t nine = vdupq_n_u8( 9 ), zero = vdupq_n_u8( 0 );
    uint8x16_t c[ 4 ], a, b, p2, p3, p4, over;
    uint32x4_t top;
    uint64x2_t h0, h1;
    opus_int i;
    for( i = 0; i < 4; i++ ) {
        const uint8x16_t x = vreinterpretq_u8_s8( vabsq_s8( vld1q_s8( &pulses[ 16 * i ] ) ) );
        vst1q_u8( &abs_pulses[ 16 * i ], x );
        c[ i ] = vminq_u8( x, nine );
    }
    a = vpaddq_u8( c[ 0 ], c[ 1 ] );
    b = vpaddq_u8( c[ 2 ], c[ 3 ] );
    p2 = vpaddq_u8( a, b );
    p3 = vpaddq_u8( p2, zero );
    p4 = vpaddq_u8( p3, zero );
    over = vcgtq_u8( vmaxq_u8( a, b ), vdupq_n_u8( 8 ) );
    over = vorrq_u8( over, vcgtq_u8( p2, vdupq_n_u8( 10 ) ) );
    over = vorrq_u8( over, vcgtq_u8( p3, vdupq_n_u8( 12 ) ) );
    over = vorrq_u8( over, vcgtq_u8( p4, vdupq_n_u8( 16 ) ) );
    vst1q_lane_u32( (opus_uint32 *)(void *)all, vreinterpretq_u32_u8( p4 ), 0 );
    /* per block: 8 sums of two, 4 of four, 2 of eight, 1 of all, 0 */
    top = vreinterpretq_u32_u16( vzip1q_u16( vreinterpretq_u16_u8( p3 ), vreinterpretq_u16_u8( vzip1q_u8( p4, zero ) ) ) );
    h0 = vreinterpretq_u64_u32( vzip1q_u32( vreinterpretq_u32_u8( p2 ), top ) );
    h1 = vreinterpretq_u64_u32( vzip2q_u32( vreinterpretq_u32_u8( p2 ), top ) );
    vst1q_u8( &sums[  0 ], vreinterpretq_u8_u64( vzip1q_u64( vreinterpretq_u64_u8( a ), h0 ) ) );
    vst1q_u8( &sums[ 16 ], vreinterpretq_u8_u64( vzip2q_u64( vreinterpretq_u64_u8( a ), h0 ) ) );
    vst1q_u8( &sums[ 32 ], vreinterpretq_u8_u64( vzip1q_u64( vreinterpretq_u64_u8( b ), h1 ) ) );
    vst1q_u8( &sums[ 48 ], vreinterpretq_u8_u64( vzip2q_u64( vreinterpretq_u64_u8( b ), h1 ) ) );
    return over;
}

/* Sums over the blocks of the bits each rate level takes: index[ 32 ] = 0..17 for the blocks there are, 255 for the others */
static OPUS_INLINE void rate_level_bits_neon( opus_int32 bits[ N_RATE_LEVELS - 1 ], const opus_uint8 index[ 32 ] )
{
    opus_int k;
    uint8x16_t i0 = vld1q_u8( index ), i1 = vld1q_u8( index + 16 );
    /* the second half of the table below starts at entry 2: 16 and 17 are at 30 and 31 */
    i0 = vqaddq_u8( i0, vandq_u8( vcgtq_u8( i0, vdupq_n_u8( 15 ) ), vdupq_n_u8( 14 ) ) );
    i1 = vqaddq_u8( i1, vandq_u8( vcgtq_u8( i1, vdupq_n_u8( 15 ) ), vdupq_n_u8( 14 ) ) );
    for( k = 0; k < N_RATE_LEVELS - 1; k++ ) {
        uint8x16x2_t t;
        t.val[ 0 ] = vld1q_u8( &silk_pulses_per_block_BITS_Q5[ k ][ 0 ] );
        t.val[ 1 ] = vld1q_u8( &silk_pulses_per_block_BITS_Q5[ k ][ 2 ] );
        bits[ k ] = vaddvq_u16( vpadalq_u8( vpaddlq_u8( vqtbl2q_u8( t, i0 ) ), vqtbl2q_u8( t, i1 ) ) );
    }
}

/* Appends those of the sixteen entries hi | lo << 8 for which keep is 0xFF; writes up to 4 entries past the new end. Returns the new length. */
static OPUS_INLINE opus_int append_entries_neon( opus_uint16 *list, opus_int n, const uint8x16_t hi, const uint8x16_t lo, const uint8x16_t keep )
{
#define P( a, b, c, d ) { 2 * a, 2 * a + 1, 2 * b, 2 * b + 1, 2 * c, 2 * c + 1, 2 * d, 2 * d + 1 }
    static const opus_uint8 pack[ 16 ][ 8 ] = {
        P( 0, 0, 0, 0 ), P( 0, 0, 0, 0 ), P( 1, 0, 0, 0 ), P( 0, 1, 0, 0 ), P( 2, 0, 0, 0 ), P( 0, 2, 0, 0 ), P( 1, 2, 0, 0 ), P( 0, 1, 2, 0 ),
        P( 3, 0, 0, 0 ), P( 0, 3, 0, 0 ), P( 1, 3, 0, 0 ), P( 0, 1, 3, 0 ), P( 2, 3, 0, 0 ), P( 0, 2, 3, 0 ), P( 1, 2, 3, 0 ), P( 0, 1, 2, 3 ) };
#undef P
    static const opus_uint8 count[ 16 ] = { 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4 };
    static const opus_uint8 bit[ 16 ] = { 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8 };
    const uint8x16_t e0 = vzip1q_u8( hi, lo ), e1 = vzip2q_u8( hi, lo );
    uint8x16_t m = vandq_u8( keep, vld1q_u8( bit ) );
    opus_uint32 mask;
    m = vpaddq_u8( m, m );
    m = vpaddq_u8( m, m );
    mask = vgetq_lane_u32( vreinterpretq_u32_u8( m ), 0 ); /* four masks of four entries */
#define APPEND( e, i ) do { \
        const opus_uint32 k = ( mask >> (i) ) & 15; \
        vst1_u8( (opus_uint8 *)&list[ n ], vqtbl1_u8( vcombine_u8( e, e ), vld1_u8( pack[ k ] ) ) ); \
        n += count[ k ]; } while( 0 )
    APPEND( vget_low_u8( e0 ), 0 );
    APPEND( vget_high_u8( e0 ), 8 );
    APPEND( vget_low_u8( e1 ), 16 );
    APPEND( vget_high_u8( e1 ), 24 );
#undef APPEND
    return n;
}

/* The first 32 entries of the four shell tables, all that up to 6 pulses need */
static OPUS_INLINE void shell_tables_neon( uint8x16x4_t t[ 2 ] )
{
    t[ 0 ].val[ 0 ] = vld1q_u8( silk_shell_code_table0 ); t[ 0 ].val[ 1 ] = vld1q_u8( silk_shell_code_table0 + 16 );
    t[ 0 ].val[ 2 ] = vld1q_u8( silk_shell_code_table1 ); t[ 0 ].val[ 3 ] = vld1q_u8( silk_shell_code_table1 + 16 );
    t[ 1 ].val[ 0 ] = vld1q_u8( silk_shell_code_table2 ); t[ 1 ].val[ 1 ] = vld1q_u8( silk_shell_code_table2 + 16 );
    t[ 1 ].val[ 2 ] = vld1q_u8( silk_shell_code_table3 ); t[ 1 ].val[ 3 ] = vld1q_u8( silk_shell_code_table3 + 16 );
}

/* silk_shell_encoder() into the list, for sums[ 14 ] <= PULSES_NEON_MAX_SUM */
static OPUS_INLINE opus_int shell_entries_neon( opus_uint16 *list, opus_int n, const opus_uint8 *abs_pulses, const opus_uint8 *sums, const uint8x16x4_t t[ 2 ] )
{
    /* the coder's order: all, first eight, first four, two and two, ...; the last is sums[ 15 ], no symbol */
    static const opus_uint8 order[ 16 ] = { 14, 12, 8, 0, 1, 9, 2, 3, 13, 10, 4, 5, 11, 6, 7, 15 };
    static const opus_uint8 table[ 16 ] = { 96, 64, 32, 0, 0, 32, 0, 0, 64, 32, 0, 0, 32, 0, 0, 0 };
    const uint8x16_t s = vld1q_u8( sums ), o = vld1q_u8( order );
    const uint8x16_t p = vqtbl1q_u8( s, o );
    const uint8x16_t child = vqtbl1q_u8( vuzp1q_u8( vld1q_u8( abs_pulses ), s ), o ); /* the first half of each sum */
    const uint8x16_t some = vtstq_u8( child, child );
    uint8x16_t i = vaddq_u8( vqtbl1q_u8( vld1q_u8( silk_shell_code_table_offsets ), p ), vaddq_u8( child, vld1q_u8( table ) ) );
    const uint8x16_t lo = vqtbx4q_u8( vqtbl4q_u8( t[ 0 ], i ), t[ 1 ], vsubq_u8( i, vdupq_n_u8( 64 ) ) );
    i = vaddq_u8( i, some ); /* the entry before, if the symbol is not the first */
    return append_entries_neon( list, n, vandq_u8( vqtbx4q_u8( vqtbl4q_u8( t[ 0 ], i ), t[ 1 ], vsubq_u8( i, vdupq_n_u8( 64 ) ) ), some ), lo, vtstq_u8( p, p ) );
}

/* silk_encode_signs() into the list, for one block */
static OPUS_INLINE opus_int sign_entries_neon( opus_uint16 *list, opus_int n, const opus_int8 *pulses, const opus_int icdf0 )
{
    const int8x16_t q = vld1q_s8( pulses );
    const uint8x16_t neg = vcltzq_s8( q ), x = vdupq_n_u8( (opus_uint8)icdf0 );
    return append_entries_neon( list, n, vbicq_u8( x, neg ), vandq_u8( x, neg ), vtstq_s8( q, q ) );
}

#endif

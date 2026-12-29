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

/* the shell and sign coders with the range coder's state in registers and no branches on the usual symbols.
 *
 * Included by silk/shell_coder.c, silk/code_signs.c and silk/encode_pulses.c.
 */
#ifndef SILK_PULSE_CODER_AVX2_H
#define SILK_PULSE_CODER_AVX2_H

#include <immintrin.h>
#include "celt/x86/entcode_avx2.h"

/* decode_split(): zero to three pulses take the same path; a split of none has only zeros in its table, which decodes to 0 and leaves the state alone */
EC_X86_INLINE opus_int shell_split( ec_dec *dec, ec_dec_regs *s, const opus_int p, const opus_uint8 *shell_table )
{
    const opus_uint8 *icdf = &shell_table[ silk_shell_code_table_offsets[ p ] ];
    opus_uint32 x;
    opus_int n;
    if( p > 3 ) {
        ec_dec_store( dec, *s );
        n = ec_dec_icdf( dec, icdf, 8 );
        *s = ec_dec_load( dec );
        return n;
    }
    silk_memcpy( &x, icdf, 4 );
    x = _bzhi_u32( x, 8 * p );
    return ec_dec_quaternary( dec, s, x & 255, x >> 8 & 255, x >> 16, 8 );
}

static OPUS_INLINE void shell_decoder_avx2( opus_int16 *pulses0, ec_dec *dec, const opus_int pulses4 )
{
    ec_dec_regs s = ec_dec_load( dec );
    const opus_int a = shell_split( dec, &s, pulses4, silk_shell_code_table3 );
    opus_int i, j, k;
    for( i = 0; i < 2; i++ ) {
        const opus_int p3 = i ? pulses4 - a : a;
        const opus_int b = shell_split( dec, &s, p3, silk_shell_code_table2 );
        for( j = 0; j < 2; j++ ) {
            const opus_int p2 = j ? p3 - b : b;
            const opus_int c = shell_split( dec, &s, p2, silk_shell_code_table1 );
            for( k = 0; k < 2; k++ ) {
                const opus_int p1 = k ? p2 - c : c;
                const opus_int d = shell_split( dec, &s, p1, silk_shell_code_table0 );
                pulses0[ 8 * i + 4 * j + 2 * k     ] = d;
                pulses0[ 8 * i + 4 * j + 2 * k + 1 ] = p1 - d;
            }
        }
    }
    ec_dec_store( dec, s );
}

/* the signs of one block of 16 pulses, those above zero only */
static OPUS_INLINE void decode_signs_avx2( ec_dec *dec, opus_int16 *q, const unsigned icdf )
{
    const __m256i v = _mm256_cmpgt_epi16( _mm256_loadu_si256( (const __m256i *)q ), _mm256_setzero_si256() );
    unsigned m = _mm_movemask_epi8( _mm_packs_epi16( _mm256_castsi256_si128( v ), _mm256_extracti128_si256( v, 1 ) ) );
    ec_dec_regs s = ec_dec_load( dec );
    for( ; m; m = _blsr_u32( m ) ) {
        const opus_int j = _tzcnt_u32( m ), neg = ec_dec_binary( dec, &s, icdf, 8 ) - 1;
        q[ j ] = ( q[ j ] ^ neg ) - neg;
    }
    ec_dec_store( dec, s );
}

/* the sums of 2, 4, 8 and 16 of a block's pulses, in order */
static OPUS_INLINE __m256i pulse_pairs( const opus_int *p )
{
    return _mm256_permute4x64_epi64( _mm256_hadd_epi32( _mm256_loadu_si256( (const __m256i *)p ), _mm256_loadu_si256( (const __m256i *)( p + 8 ) ) ), 0xD8 );
}
static OPUS_INLINE __m128i pulse_quads( const __m256i s2 )
{
    return _mm_hadd_epi32( _mm256_castsi256_si128( s2 ), _mm256_extracti128_si256( s2, 1 ) );
}

/* the four combine_and_check() of a block: 0 and the sum if no partial sum is over its limit */
static OPUS_INLINE opus_int pulses_over( opus_int *sum, const opus_int *p )
{
    const __m256i s2 = pulse_pairs( p );
    const __m128i s4 = pulse_quads( s2 ), s8 = _mm_hadd_epi32( s4, s4 );
    const opus_int s = _mm_cvtsi128_si32( s8 ) + _mm_extract_epi32( s8, 1 );
    const __m128i o = _mm_or_si128( _mm_cmpgt_epi32( s4, _mm_set1_epi32( silk_max_pulses_table[ 1 ] ) ), _mm_cmpgt_epi32( s8, _mm_set1_epi32( silk_max_pulses_table[ 2 ] ) ) );
    *sum = s;
    return !_mm256_testz_si256( _mm256_set1_epi32( -1 ), _mm256_or_si256( _mm256_zextsi128_si256( o ), _mm256_cmpgt_epi32( s2, _mm256_set1_epi32( silk_max_pulses_table[ 0 ] ) ) ) ) || s > silk_max_pulses_table[ 3 ];
}

/* encode_split(); a split of no pulses gets entry zero, which changes nothing */
EC_X86_INLINE void shell_split_enc( ec_enc *enc, ec_enc_regs *s, const opus_int n, const opus_int p, const opus_uint8 *shell_table )
{
    const opus_uint8 *icdf = &shell_table[ silk_shell_code_table_offsets[ p ] ];
    ec_enc_step( enc, s, icdf[ n ] & -(opus_uint32)( p > 0 ), icdf[ n - ( n > 0 ) ], -(opus_uint32)( n == 0 ), 8 );
}

static OPUS_INLINE void shell_encoder_avx2( ec_enc *enc, const opus_int *pulses0 )
{
    opus_int p1[ 8 ], p2[ 4 ];
    const __m256i s2 = pulse_pairs( pulses0 );
    ec_enc_regs s = ec_enc_load( enc );
    opus_int i, j, k;
    _mm256_storeu_si256( (__m256i *)p1, s2 );
    _mm_storeu_si128( (__m128i *)p2, pulse_quads( s2 ) );
    shell_split_enc( enc, &s, p2[ 0 ] + p2[ 1 ], p2[ 0 ] + p2[ 1 ] + p2[ 2 ] + p2[ 3 ], silk_shell_code_table3 );
    for( i = 0; i < 2; i++ ) {
        shell_split_enc( enc, &s, p2[ 2 * i ], p2[ 2 * i ] + p2[ 2 * i + 1 ], silk_shell_code_table2 );
        for( j = 2 * i; j < 2 * i + 2; j++ ) {
            shell_split_enc( enc, &s, p1[ 2 * j ], p2[ j ], silk_shell_code_table1 );
            for( k = 2 * j; k < 2 * j + 2; k++ ) {
                shell_split_enc( enc, &s, pulses0[ 2 * k ], p1[ k ], silk_shell_code_table0 );
            }
        }
    }
    ec_enc_store( enc, s );
}

/* the signs of one block of 16 pulses, those of zero left out */
static OPUS_INLINE void encode_signs_avx2( ec_enc *enc, const opus_int8 *q, const unsigned icdf )
{
    const __m128i v = _mm_loadu_si128( (const __m128i *)q );
    const unsigned neg = _mm_movemask_epi8( v );
    unsigned m = _mm_movemask_epi8( _mm_cmpeq_epi8( v, _mm_setzero_si128() ) ) ^ 0xFFFF;
    ec_enc_regs s = ec_enc_load( enc );
    for( ; m; m = _blsr_u32( m ) ) {
        const opus_uint32 pos = ( neg >> _tzcnt_u32( m ) & 1 ) - 1, t = ( s.rng >> 8 ) * icdf, u = s.rng - t;
        s.val += u & pos;
        s.rng = u ^ ( ( u ^ t ) & pos );
        ec_enc_flush( enc, &s );
    }
    ec_enc_store( enc, s );
}

#endif

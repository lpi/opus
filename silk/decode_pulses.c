/***********************************************************************
Copyright (c) 2006-2011, Skype Limited. All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
- Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.
- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.
- Neither the name of Internet Society, IETF or IETF Trust, nor the
names of specific contributors, may be used to endorse or promote
products derived from this software without specific prior written
permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
***********************************************************************/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "main.h"
#ifdef OPUS_FAST
#include "entdec_inline.h"

/* silk_shell_decoder() and silk_decode_signs() on a local copy of the range decoder, with few jumps that depend on the
   data: those are half wrong, and each wrong one costs as much as decoding a symbol. pos collects where the pulses are, for the signs. */
EC_DEC_INLINE opus_int decode_split( ec_dec *rc, opus_int p, const opus_uint8 *shell_table )
{
    const opus_uint8 *icdf = &shell_table[ silk_shell_code_table_offsets[ p ] ];
    if( p == 1 ) return ec_dec_icdf2_inline( rc, icdf[ 0 ], 8 );
    if( p == 2 ) return ec_dec_icdf3_inline( rc, icdf[ 0 ], icdf[ 1 ], 8 );
    return ec_dec_icdf4_inline( rc, icdf, 8 );
}

/* a single pulse among the 2 * half positions from k on: 1 is the first half */
#define DECODE_HALF( k, half, shell_table ) \
    k += ( half ) & ( ec_dec_icdf2_inline( rc, ( shell_table )[ 0 ], 8 ) - 1 )

/* p pulses in q[ k..k+3 ], which is zero before; n of pos are used, returns how many after */
EC_DEC_INLINE opus_int decode_four( ec_dec *rc, opus_int p, opus_int16 *q, opus_int k, opus_int16 *pos, opus_int n )
{
    opus_int p0, p1, a;
    if( p == 0 ) return n;
    if( p == 1 ) {
        DECODE_HALF( k, 2, silk_shell_code_table1 );
        DECODE_HALF( k, 1, silk_shell_code_table0 );
        q[ k ] = 1;
        pos[ n ] = k;
        return n + 1;
    }
    p0 = decode_split( rc, p, silk_shell_code_table1 );
    p1 = p - p0;
    if( p0 > 0 ) {
        a = decode_split( rc, p0, silk_shell_code_table0 );
        q[ k ] = a;
        q[ k + 1 ] = p0 - a;
        pos[ n ] = k;     n += a > 0;
        pos[ n ] = k + 1; n += p0 > a;
    }
    if( p1 > 0 ) {
        a = decode_split( rc, p1, silk_shell_code_table0 );
        q[ k + 2 ] = a;
        q[ k + 3 ] = p1 - a;
        pos[ n ] = k + 2; n += a > 0;
        pos[ n ] = k + 3; n += p1 > a;
    }
    return n;
}

EC_DEC_INLINE opus_int decode_eight( ec_dec *rc, opus_int p, opus_int16 *q, opus_int k, opus_int16 *pos, opus_int n )
{
    opus_int a;
    if( p == 0 ) return n;
    if( p == 1 ) {
        DECODE_HALF( k, 4, silk_shell_code_table2 );
        DECODE_HALF( k, 2, silk_shell_code_table1 );
        DECODE_HALF( k, 1, silk_shell_code_table0 );
        q[ k ] = 1;
        pos[ n ] = k;
        return n + 1;
    }
    a = decode_split( rc, p, silk_shell_code_table2 );
    n = decode_four( rc, a, q, k, pos, n );
    return decode_four( rc, p - a, q, k + 4, pos, n );
}

/* the signs of the n pulses at pos */
EC_DEC_INLINE void decode_signs( ec_dec *rc, opus_int16 *q, const opus_int16 *pos, opus_int n, opus_int signalType, opus_int quantOffsetType, const opus_int *sum_pulses )
{
    const opus_uint8 *icdf_ptr = &silk_sign_iCDF[ silk_SMULBB( 7, silk_ADD_LSHIFT( quantOffsetType, signalType, 1 ) ) ];
    opus_int i;
    for( i = 0; i < n; i++ ) {
        opus_int k = pos[ i ];
        opus_int p = sum_pulses[ k >> LOG2_SHELL_CODEC_FRAME_LENGTH ];
        /* 0: negative, 1: positive */
        opus_int m = ec_dec_icdf2_inline( rc, icdf_ptr[ silk_min( p & 0x1F, 6 ) ], 8 ) - 1;
        q[ k ] = (opus_int16)( ( q[ k ] ^ m ) - m );
    }
}
#endif

/*********************************************/
/* Decode quantization indices of excitation */
/*********************************************/
void silk_decode_pulses(
    ec_dec                      *psRangeDec,                    /* I/O  Compressor data structure                   */
    opus_int16                  pulses[],                       /* O    Excitation signal                           */
    const opus_int              signalType,                     /* I    Sigtype                                     */
    const opus_int              quantOffsetType,                /* I    quantOffsetType                             */
    const opus_int              frame_length                    /* I    Frame length                                */
)
{
    opus_int   i, j, k, iter, abs_q, nLS, RateLevelIndex;
    opus_int   sum_pulses[ MAX_NB_SHELL_BLOCKS ], nLshifts[ MAX_NB_SHELL_BLOCKS ];
    opus_int16 *pulses_ptr;
    const opus_uint8 *cdf_ptr;
#ifdef OPUS_FAST
    opus_int16 pos[ MAX_FRAME_LENGTH + 1 ];
    opus_int   n = 0, lsb = 0;
    ec_dec rc = *psRangeDec; /* a local copy, written back at the end */
#endif

    /*********************/
    /* Decode rate level */
    /*********************/
#ifdef OPUS_FAST
    ec_dec_ahead( &rc, rc.rem );
    RateLevelIndex = ec_dec_icdf_inline( &rc, silk_rate_levels_iCDF[ signalType >> 1 ], 8 );
#else
    RateLevelIndex = ec_dec_icdf( psRangeDec, silk_rate_levels_iCDF[ signalType >> 1 ], 8 );
#endif

    /* Calculate number of shell blocks */
    silk_assert( 1 << LOG2_SHELL_CODEC_FRAME_LENGTH == SHELL_CODEC_FRAME_LENGTH );
    iter = silk_RSHIFT( frame_length, LOG2_SHELL_CODEC_FRAME_LENGTH );
    if( iter * SHELL_CODEC_FRAME_LENGTH < frame_length ) {
        celt_assert( frame_length == 12 * 10 ); /* Make sure only happens for 10 ms @ 12 kHz */
        iter++;
    }

    /***************************************************/
    /* Sum-Weighted-Pulses Decoding                    */
    /***************************************************/
    cdf_ptr = silk_pulses_per_block_iCDF[ RateLevelIndex ];
    for( i = 0; i < iter; i++ ) {
        nLshifts[ i ] = 0;
#ifdef OPUS_FAST
        sum_pulses[ i ] = ec_dec_icdf4_inline( &rc, cdf_ptr, 8 );
#else
        sum_pulses[ i ] = ec_dec_icdf( psRangeDec, cdf_ptr, 8 );
#endif

        /* LSB indication */
        while( sum_pulses[ i ] == SILK_MAX_PULSES + 1 ) {
            nLshifts[ i ]++;
            /* When we've already got 10 LSBs, we shift the table to not allow (SILK_MAX_PULSES + 1) */
#ifdef OPUS_FAST
            sum_pulses[ i ] = ec_dec_icdf_inline( &rc,
#else
            sum_pulses[ i ] = ec_dec_icdf( psRangeDec,
#endif
                    silk_pulses_per_block_iCDF[ N_RATE_LEVELS - 1] + ( nLshifts[ i ] == 10 ), 8 );
        }
    }

    /***************************************************/
    /* Shell decoding                                  */
    /***************************************************/
    for( i = 0; i < iter; i++ ) {
#ifdef OPUS_FAST
        silk_memset( &pulses[ silk_SMULBB( i, SHELL_CODEC_FRAME_LENGTH ) ], 0, SHELL_CODEC_FRAME_LENGTH * sizeof( pulses[0] ) );
        if( sum_pulses[ i ] > 0 ) {
            k = silk_SMULBB( i, SHELL_CODEC_FRAME_LENGTH );
            j = decode_split( &rc, sum_pulses[ i ], silk_shell_code_table3 );
            n = decode_eight( &rc, j, pulses, k, pos, n );
            n = decode_eight( &rc, sum_pulses[ i ] - j, pulses, k + 8, pos, n );
#else
        if( sum_pulses[ i ] > 0 ) {
            silk_shell_decoder( &pulses[ silk_SMULBB( i, SHELL_CODEC_FRAME_LENGTH ) ], psRangeDec, sum_pulses[ i ] );
        } else {
            silk_memset( &pulses[ silk_SMULBB( i, SHELL_CODEC_FRAME_LENGTH ) ], 0, SHELL_CODEC_FRAME_LENGTH * sizeof( pulses[0] ) );
#endif
        }
    }

    /***************************************************/
    /* LSB Decoding                                    */
    /***************************************************/
    for( i = 0; i < iter; i++ ) {
        if( nLshifts[ i ] > 0 ) {
            nLS = nLshifts[ i ];
            pulses_ptr = &pulses[ silk_SMULBB( i, SHELL_CODEC_FRAME_LENGTH ) ];
            for( k = 0; k < SHELL_CODEC_FRAME_LENGTH; k++ ) {
                abs_q = pulses_ptr[ k ];
                for( j = 0; j < nLS; j++ ) {
                    abs_q = silk_LSHIFT( abs_q, 1 );
#ifdef OPUS_FAST
                    abs_q += ec_dec_icdf_inline( &rc, silk_lsb_iCDF, 8 );
#else
                    abs_q += ec_dec_icdf( psRangeDec, silk_lsb_iCDF, 8 );
#endif
                }
                pulses_ptr[ k ] = abs_q;
            }
            /* Mark the number of pulses non-zero for sign decoding. */
            sum_pulses[ i ] |= nLS << 5;
#ifdef OPUS_FAST
            lsb = 1;
        }
    }
    if( lsb ) {
        /* the low bits made more pulses nonzero */
        for( i = 0, n = 0; i < iter * SHELL_CODEC_FRAME_LENGTH; i++ ) {
            pos[ n ] = i;
            n += pulses[ i ] > 0;
#endif
        }
    }

    /****************************************/
    /* Decode and add signs to pulse signal */
    /****************************************/
#ifdef OPUS_FAST
    decode_signs( &rc, pulses, pos, n, signalType, quantOffsetType, sum_pulses );
    ec_dec_write_back( psRangeDec, &rc );
#else
    silk_decode_signs( psRangeDec, pulses, frame_length, signalType, quantOffsetType, sum_pulses );
#endif
}

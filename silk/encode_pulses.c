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

#ifdef OPUS_X86_COPY_AVX2
#include "x86/pulse_coder_avx2.h"
#endif
#include "stack_alloc.h"
#ifdef OPUS_FAST
#include "entenc_inline.h"
#endif
#ifdef OPUS_ARM_NEON_EXACT
#include "arm/encode_pulses_neon.h"
#endif

/*********************************************/
/* Encode quantization indices of excitation */
#ifdef OPUS_FAST
/*********************************************/

#ifndef OPUS_ARM_NEON_EXACT
static OPUS_INLINE opus_int combine_and_check(    /* return ok                           */
    opus_int         *pulses_comb,           /* O                                   */
    const opus_int   *pulses_in,             /* I                                   */
    opus_int         max_pulses,             /* I    max value for sum of pulses    */
    opus_int         len                     /* I    number of output values        */
)
{
    opus_int k, sum;

    for( k = 0; k < len; k++ ) {
        sum = pulses_in[ 2 * k ] + pulses_in[ 2 * k + 1 ];
        if( sum > max_pulses ) {
            return 1;
        }
        pulses_comb[ k ] = sum;
    }

    return 0;
}
#endif

#ifdef OPUS_ARM_NEON_EXACT
#define PULSE_AMP opus_uint8
#else
#define PULSE_AMP opus_int
#endif

/* silk_shell_encoder() into a list of symbols: the splits in the same order, those without pulses overwritten by the next */
static OPUS_INLINE opus_int shell_entries(          /* return new length of the list        */
    opus_uint16                 *list,              /* O                                    */
    opus_int                    n,                  /* I    length of the list              */
    const PULSE_AMP             *x,                 /* I    pulse amplitudes [ 16 ]         */
    const opus_int              sum                 /* I    their sum                       */
)
{
    opus_int i, j, p1[ 8 ], p2[ 4 ], p3[ 2 ];
#define SPLIT( child, p, table ) do { \
        const opus_int p_ = p; \
        list[ n ] = ec_enc_entry_icdf( child, &table[ silk_shell_code_table_offsets[ p_ ] ] ); \
        n += p_ > 0; } while( 0 )
    for( i = 0; i < 8; i++ ) p1[ i ] = x[ 2 * i ] + x[ 2 * i + 1 ];
    for( i = 0; i < 4; i++ ) p2[ i ] = p1[ 2 * i ] + p1[ 2 * i + 1 ];
    for( i = 0; i < 2; i++ ) p3[ i ] = p2[ 2 * i ] + p2[ 2 * i + 1 ];
    SPLIT( p3[ 0 ], sum, silk_shell_code_table3 );
    for( i = 0; i < 2; i++ ) {
        SPLIT( p2[ 2 * i ], p3[ i ], silk_shell_code_table2 );
        for( j = 2 * i; j < 2 * i + 2; j++ ) {
            SPLIT( p1[ 2 * j ], p2[ j ], silk_shell_code_table1 );
            SPLIT( x[ 4 * j ], p1[ 2 * j ], silk_shell_code_table0 );
            SPLIT( x[ 4 * j + 2 ], p1[ 2 * j + 1 ], silk_shell_code_table0 );
        }
    }
#undef SPLIT
    return n;
}
#else
/*********************************************/

static OPUS_INLINE opus_int combine_and_check(    /* return ok                           */
    opus_int         *pulses_comb,           /* O                                   */
    const opus_int   *pulses_in,             /* I                                   */
    opus_int         max_pulses,             /* I    max value for sum of pulses    */
    opus_int         len                     /* I    number of output values        */
)
{
    opus_int k, sum;

    for( k = 0; k < len; k++ ) {
        sum = pulses_in[ 2 * k ] + pulses_in[ 2 * k + 1 ];
        if( sum > max_pulses ) {
            return 1;
        }
        pulses_comb[ k ] = sum;
    }

    return 0;
}
#endif

/* Encode quantization indices of excitation */
void silk_encode_pulses(
    ec_enc                      *psRangeEnc,                    /* I/O  compressor data structure                   */
    const opus_int              signalType,                     /* I    Signal type                                 */
    const opus_int              quantOffsetType,                /* I    quantOffsetType                             */
    opus_int8                   pulses[],                       /* I    quantization indices                        */
    const opus_int              frame_length                    /* I    Frame length                                */
)
{
#ifdef OPUS_FAST
    opus_int   i, k, j, n, iter, bit, nLS, scale_down, RateLevelIndex = 0;
    opus_int32 abs_q, minSumBits_Q5, sumBits_Q5;
    VARDECL( PULSE_AMP, abs_pulses );
    VARDECL( opus_int, sum_pulses );
    VARDECL( opus_int, nRshifts );
    VARDECL( opus_uint16, list );
#ifdef OPUS_ARM_NEON_EXACT
    opus_int32 rate_level_bits[ N_RATE_LEVELS - 1 ];
    opus_uint8 block_bits_index[ 32 ];
    VARDECL( opus_uint8, tree_sums );
    uint8x16x4_t shell_tables[ 2 ];
#else
    opus_int   pulses_comb[ 8 ];
    opus_int   *abs_pulses_ptr;
    const opus_uint8 *nBits_ptr;
#endif
    const opus_int8 *pulses_ptr;
    const opus_uint8 *cdf_ptr;
#else
    opus_int   i, k, j, iter, bit, nLS, scale_down, RateLevelIndex = 0;
    opus_int32 abs_q, minSumBits_Q5, sumBits_Q5;
    VARDECL( opus_int, abs_pulses );
    VARDECL( opus_int, sum_pulses );
    VARDECL( opus_int, nRshifts );
    opus_int   pulses_comb[ 8 ];
    opus_int   *abs_pulses_ptr;
    const opus_int8 *pulses_ptr;
    const opus_uint8 *cdf_ptr;
    const opus_uint8 *nBits_ptr;
#endif
    SAVE_STACK;

#ifndef OPUS_ARM_NEON_EXACT
    silk_memset( pulses_comb, 0, 8 * sizeof( opus_int ) ); /* Fixing Valgrind reported problem*/
#endif

    /****************************/
    /* Prepare for shell coding */
    /****************************/
    /* Calculate number of shell blocks */
    silk_assert( 1 << LOG2_SHELL_CODEC_FRAME_LENGTH == SHELL_CODEC_FRAME_LENGTH );
    iter = silk_RSHIFT( frame_length, LOG2_SHELL_CODEC_FRAME_LENGTH );
    if( iter * SHELL_CODEC_FRAME_LENGTH < frame_length ) {
        celt_assert( frame_length == 12 * 10 ); /* Make sure only happens for 10 ms @ 12 kHz */
        iter++;
        silk_memset( &pulses[ frame_length ], 0, SHELL_CODEC_FRAME_LENGTH * sizeof(opus_int8));
    }

    /* Take the absolute value of the pulses */
#ifdef OPUS_FAST
    ALLOC( abs_pulses, iter * SHELL_CODEC_FRAME_LENGTH, PULSE_AMP );
    ALLOC( sum_pulses, iter, opus_int );
    ALLOC( nRshifts, iter, opus_int );
#else
    ALLOC( abs_pulses, iter * SHELL_CODEC_FRAME_LENGTH, opus_int );
#endif
#ifdef OPUS_ARM_NEON_EXACT
    ALLOC( tree_sums, iter * SHELL_CODEC_FRAME_LENGTH, opus_uint8 );
    celt_assert( iter <= MAX_NB_SHELL_BLOCKS );
    silk_memset( block_bits_index, 255, sizeof( block_bits_index ) );
    i = 0;
    if( ( iter & 3 ) == 0 ) { /* most frames need no shift: four blocks at a time, and one test for all */
        uint8x16_t over = vdupq_n_u8( 0 );
        for( ; i < iter; i += 4 ) {
            k = i * SHELL_CODEC_FRAME_LENGTH;
            over = vorrq_u8( over, pulse_sums4_neon( &abs_pulses[ k ], &tree_sums[ k ], &block_bits_index[ i ], &pulses[ k ] ) );
        }
        if( vmaxvq_u8( over ) > 0 ) i = 0;
        for( k = 0; k < i; k++ ) {
            nRshifts[ k ] = 0;
            sum_pulses[ k ] = block_bits_index[ k ];
        }
    }
    for( ; i < iter; i++ ) {
        k = i * SHELL_CODEC_FRAME_LENGTH;
        nRshifts[ i ] = pulse_sums_neon( &abs_pulses[ k ], &tree_sums[ k ], &pulses[ k ] );
        sum_pulses[ i ] = tree_sums[ k + 14 ];
        block_bits_index[ i ] = nRshifts[ i ] > 0 ? SILK_MAX_PULSES + 1 : sum_pulses[ i ];
    }
    rate_level_bits_neon( rate_level_bits, block_bits_index );
#else
    silk_assert( !( SHELL_CODEC_FRAME_LENGTH & 3 ) );
    for( i = 0; i < iter * SHELL_CODEC_FRAME_LENGTH; i+=4 ) {
        abs_pulses[i+0] = ( opus_int )silk_abs( pulses[ i + 0 ] );
        abs_pulses[i+1] = ( opus_int )silk_abs( pulses[ i + 1 ] );
        abs_pulses[i+2] = ( opus_int )silk_abs( pulses[ i + 2 ] );
        abs_pulses[i+3] = ( opus_int )silk_abs( pulses[ i + 3 ] );
    }

    /* Calc sum pulses per shell code frame */
#ifndef OPUS_FAST
    ALLOC( sum_pulses, iter, opus_int );
    ALLOC( nRshifts, iter, opus_int );
#endif
    abs_pulses_ptr = abs_pulses;
    for( i = 0; i < iter; i++ ) {
        nRshifts[ i ] = 0;

        while( 1 ) {
#ifdef OPUS_X86_COPY_AVX2
            /* all sums at once */
            scale_down = pulses_over( &sum_pulses[ i ], abs_pulses_ptr );
#else
            /* 1+1 -> 2 */
            scale_down = combine_and_check( pulses_comb, abs_pulses_ptr, silk_max_pulses_table[ 0 ], 8 );
            /* 2+2 -> 4 */
            scale_down += combine_and_check( pulses_comb, pulses_comb, silk_max_pulses_table[ 1 ], 4 );
            /* 4+4 -> 8 */
            scale_down += combine_and_check( pulses_comb, pulses_comb, silk_max_pulses_table[ 2 ], 2 );
            /* 8+8 -> 16 */
            scale_down += combine_and_check( &sum_pulses[ i ], pulses_comb, silk_max_pulses_table[ 3 ], 1 );
#endif

            if( scale_down ) {
                /* We need to downscale the quantization signal */
                nRshifts[ i ]++;
                for( k = 0; k < SHELL_CODEC_FRAME_LENGTH; k++ ) {
                    abs_pulses_ptr[ k ] = silk_RSHIFT( abs_pulses_ptr[ k ], 1 );
                }
            } else {
                /* Jump out of while(1) loop and go to next shell coding frame */
                break;
            }
        }
        abs_pulses_ptr += SHELL_CODEC_FRAME_LENGTH;
    }
#endif

    /**************/
    /* Rate level */
    /**************/
    /* find rate level that leads to fewest bits for coding of pulses per block info */
    minSumBits_Q5 = silk_int32_MAX;
    for( k = 0; k < N_RATE_LEVELS - 1; k++ ) {
#ifdef OPUS_FAST
        sumBits_Q5 = silk_rate_levels_BITS_Q5[ signalType >> 1 ][ k ];
#ifdef OPUS_ARM_NEON_EXACT
        sumBits_Q5 += rate_level_bits[ k ];
#else
        nBits_ptr  = silk_pulses_per_block_BITS_Q5[ k ];
        for( i = 0; i < iter; i++ ) {
            if( nRshifts[ i ] > 0 ) {
                sumBits_Q5 += nBits_ptr[ SILK_MAX_PULSES + 1 ];
            } else {
                sumBits_Q5 += nBits_ptr[ sum_pulses[ i ] ];
            }
        }
#endif
        if( sumBits_Q5 < minSumBits_Q5 ) {
#else
        nBits_ptr  = silk_pulses_per_block_BITS_Q5[ k ];
        sumBits_Q5 = silk_rate_levels_BITS_Q5[ signalType >> 1 ][ k ];
        for( i = 0; i < iter; i++ ) {
            if( nRshifts[ i ] > 0 ) {
                sumBits_Q5 += nBits_ptr[ SILK_MAX_PULSES + 1 ];
            } else {
                sumBits_Q5 += nBits_ptr[ sum_pulses[ i ] ];
            }
        }
        if( sumBits_Q5 < minSumBits_Q5 ) {
#endif
            minSumBits_Q5 = sumBits_Q5;
            RateLevelIndex = k;
        }
    }
#ifdef OPUS_FAST
    /* all symbols first go into a list: this one; per block up to 1 for its sum, 15 splits and 16 signs, and for each shift
       1 more and 16 LSBs; and up to 4 that are written for nothing after the last */
    n = 5;
    for( i = 0; i < iter; i++ ) n += 32 + 17 * nRshifts[ i ];
    ALLOC( list, n, opus_uint16 );
    n = 0;
    list[ n++ ] = ec_enc_entry_icdf( RateLevelIndex, silk_rate_levels_iCDF[ signalType >> 1 ] );
#else
    ec_enc_icdf( psRangeEnc, RateLevelIndex, silk_rate_levels_iCDF[ signalType >> 1 ], 8 );
#endif

    /***************************************************/
    /* Sum-Weighted-Pulses Encoding                    */
    /***************************************************/
    cdf_ptr = silk_pulses_per_block_iCDF[ RateLevelIndex ];
    for( i = 0; i < iter; i++ ) {
        if( nRshifts[ i ] == 0 ) {
#ifdef OPUS_FAST
            list[ n++ ] = ec_enc_entry_icdf( sum_pulses[ i ], cdf_ptr );
        } else {
            list[ n++ ] = ec_enc_entry_icdf( SILK_MAX_PULSES + 1, cdf_ptr );
            for( k = 0; k < nRshifts[ i ] - 1; k++ ) {
                list[ n++ ] = ec_enc_entry_icdf( SILK_MAX_PULSES + 1, silk_pulses_per_block_iCDF[ N_RATE_LEVELS - 1 ] );
            }
            list[ n++ ] = ec_enc_entry_icdf( sum_pulses[ i ], silk_pulses_per_block_iCDF[ N_RATE_LEVELS - 1 ] );
#else
            ec_enc_icdf( psRangeEnc, sum_pulses[ i ], cdf_ptr, 8 );
        } else {
            ec_enc_icdf( psRangeEnc, SILK_MAX_PULSES + 1, cdf_ptr, 8 );
            for( k = 0; k < nRshifts[ i ] - 1; k++ ) {
                ec_enc_icdf( psRangeEnc, SILK_MAX_PULSES + 1, silk_pulses_per_block_iCDF[ N_RATE_LEVELS - 1 ], 8 );
            }
            ec_enc_icdf( psRangeEnc, sum_pulses[ i ], silk_pulses_per_block_iCDF[ N_RATE_LEVELS - 1 ], 8 );
#endif
        }
    }

    /******************/
    /* Shell Encoding */
    /******************/
#ifdef OPUS_ARM_NEON_EXACT
    shell_tables_neon( shell_tables );
#endif
    for( i = 0; i < iter; i++ ) {
#ifdef OPUS_ARM_NEON_EXACT
        if( sum_pulses[ i ] <= PULSES_NEON_MAX_SUM ) {
            k = i * SHELL_CODEC_FRAME_LENGTH;
            n = shell_entries_neon( list, n, &abs_pulses[ k ], &tree_sums[ k ], shell_tables );
        } else
#endif
        if( sum_pulses[ i ] > 0 ) {
#ifdef OPUS_FAST
            n = shell_entries( list, n, &abs_pulses[ i * SHELL_CODEC_FRAME_LENGTH ], sum_pulses[ i ] );
#else
            silk_shell_encoder( psRangeEnc, &abs_pulses[ i * SHELL_CODEC_FRAME_LENGTH ] );
#endif
        }
    }

    /****************/
    /* LSB Encoding */
    /****************/
    for( i = 0; i < iter; i++ ) {
        if( nRshifts[ i ] > 0 ) {
            pulses_ptr = &pulses[ i * SHELL_CODEC_FRAME_LENGTH ];
            nLS = nRshifts[ i ] - 1;
            for( k = 0; k < SHELL_CODEC_FRAME_LENGTH; k++ ) {
                abs_q = (opus_int8)silk_abs( pulses_ptr[ k ] );
                for( j = nLS; j > 0; j-- ) {
                    bit = silk_RSHIFT( abs_q, j ) & 1;
#ifdef OPUS_FAST
                    list[ n++ ] = ec_enc_entry_icdf( bit, silk_lsb_iCDF );
                }
                bit = abs_q & 1;
                list[ n++ ] = ec_enc_entry_icdf( bit, silk_lsb_iCDF );
#else
                    ec_enc_icdf( psRangeEnc, bit, silk_lsb_iCDF, 8 );
                }
                bit = abs_q & 1;
                ec_enc_icdf( psRangeEnc, bit, silk_lsb_iCDF, 8 );
#endif
            }
        }
    }

    /****************/
    /* Encode signs */
    /****************/
#ifdef OPUS_FAST
    /* silk_encode_signs() into the list */
    cdf_ptr = &silk_sign_iCDF[ silk_SMULBB( 7, silk_ADD_LSHIFT( quantOffsetType, signalType, 1 ) ) ];
    for( i = 0; i < iter; i++ ) {
        if( sum_pulses[ i ] > 0 ) {
            const opus_int icdf0 = cdf_ptr[ silk_min( sum_pulses[ i ], 6 ) ];
            pulses_ptr = &pulses[ i * SHELL_CODEC_FRAME_LENGTH ];
#ifdef OPUS_ARM_NEON_EXACT
            n = sign_entries_neon( list, n, pulses_ptr, icdf0 );
#else
            for( k = 0; k < SHELL_CODEC_FRAME_LENGTH; k++ ) {
                list[ n ] = (opus_uint16)( icdf0 << ( 8 & ( pulses_ptr[ k ] >> 7 ) ) ); /* { icdf0, 0 }: negative first */
                n += pulses_ptr[ k ] != 0;
            }
#endif
        }
    }
    ec_enc_list( psRangeEnc, list, n );
#else
    silk_encode_signs( psRangeEnc, pulses, frame_length, signalType, quantOffsetType, sum_pulses );
#endif
    RESTORE_STACK;
}

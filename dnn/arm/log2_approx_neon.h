/* Copyright (c) 2002-2008 Jean-Marc Valin
   Copyright (c) 2007-2008 CSIRO
   Copyright (c) 2007-2009 Xiph.Org Foundation
   Copyright (c) 2024 Arm Limited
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

#ifndef LOG2_APPROX_NEON_H
#define LOG2_APPROX_NEON_H

#include <arm_neon.h>
#include "mathops.h"

#ifdef FLOAT_APPROX
/* celt_log2() of mathops.h: the polynomial, with every product fused into the sum it goes to */
static OPUS_INLINE float32x4_t log2_approx_neon(float32x4_t x)
{
   const uint8x16x2_t norm_x = vld1q_u8_x2((const unsigned char *)log2_x_norm_coeff);
   const uint8x16x2_t norm_y = vld1q_u8_x2((const unsigned char *)log2_y_norm_coeff);
   const int32x4_t integer = vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_f32(x), 23)), vdupq_n_s32(127));
   const int32x4_t m = vsubq_s32(vreinterpretq_s32_f32(x), vshlq_n_s32(integer, 23));
   const uint32x4_t range = vandq_u32(vshrq_n_u32(vreinterpretq_u32_s32(m), 20), vdupq_n_u32(7));
   /* the bytes of the table entry */
   const uint8x16_t entry = vreinterpretq_u8_u32(vmlaq_n_u32(vdupq_n_u32(0x03020100), range, 0x04040404));
   float32x4_t f = vreinterpretq_f32_s32(m), y;
   f = vfmaq_f32(vdupq_n_f32(-1.0625f), f, vreinterpretq_f32_u8(vqtbl2q_u8(norm_x, entry)));
   y = vfmaq_f32(vdupq_n_f32(LOG2_COEFF_A3), f, vdupq_n_f32(LOG2_COEFF_A4));
   y = vfmaq_f32(vdupq_n_f32(LOG2_COEFF_A2), f, y);
   y = vfmaq_f32(vdupq_n_f32(LOG2_COEFF_A1), f, y);
   y = vfmaq_f32(vdupq_n_f32(LOG2_COEFF_A0), f, y);
   return vaddq_f32(vaddq_f32(vcvtq_f32_s32(integer), y), vreinterpretq_f32_u8(vqtbl2q_u8(norm_y, entry)));
}
#endif

#endif

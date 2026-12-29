/* Copyright (c) 2026 Li Pi */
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

/* when the encoder-side float kernels (analysis, DRED features) may use NEON and still
 * give the C's exact bits.
 *
 * The C leaves the fusing of multiply-adds to the compiler, so a kernel has to fuse where the
 * compiler does. Clang decides that per statement (-ffp-contract=on), the same way at every
 * optimisation level. gcc also fuses across statements, but only when it optimises.
 *
 * ENC_NEON       element-wise code; the rounding is known for gcc -O and for clang.
 * ENC_NEON_SUMS  also ordered sums (s += a[i]*b[i]). Whether clang fuses those depends on whether
 *                it vectorises the loop, and Apple's clang and the NDK's choose differently: only
 *                gcc builds use these kernels, clang keeps compiling the C.
 */
#ifndef ENC_NEON_EXACT_H
#define ENC_NEON_EXACT_H

#if defined(OPUS_ARM_NEON_EXACT) && !defined(FIXED_POINT) && defined(__OPTIMIZE__)
#include <arm_neon.h>
#include "opus_defines.h"
#define ENC_NEON 1
#ifndef __clang__
#define ENC_NEON_SUMS 1
#endif

/* The product a*b, rounded. gcc sees intrinsics as plain arithmetic and would fuse
 * vaddq_f32(c, vmulq_f32(a, b)); use this wherever the C rounds the product first. */
static OPUS_INLINE float32x4_t enc_mulq(float32x4_t a, float32x4_t b)
{
   float32x4_t p = vmulq_f32(a, b);
   __asm__("" : "+w"(p));
   return p;
}
#endif

#endif

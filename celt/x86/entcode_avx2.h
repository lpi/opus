/* Copyright (c) 2001-2011 Timothy B. Terriberry
   Copyright (c) 2008-2009 Xiph.Org Foundation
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

/* the range coder's steps with the range and the value in the caller's registers, for loops over many symbols.
 * The other fields are only touched when a byte is read or written. All steps are ec_dec_icdf()'s and ec_enc_icdf()'s, integer for integer.
 */
#ifndef CELT_ENTCODE_AVX2_H
#define CELT_ENTCODE_AVX2_H

#include "entdec.h"
#include "entenc.h"
#include "mfrngcod.h"

#define EC_X86_INLINE static inline __attribute__((always_inline))

typedef struct { opus_uint32 rng, val; } ec_dec_regs;

EC_X86_INLINE ec_dec_regs ec_dec_load(const ec_dec *dec) { ec_dec_regs s; s.rng = dec->rng; s.val = dec->val; return s; }
EC_X86_INLINE void ec_dec_store(ec_dec *dec, ec_dec_regs s) { dec->rng = s.rng; dec->val = s.val; }

/* d < t ? a : b. In C, gcc makes branches of most of these, and a symbol is as good as random. */
EC_X86_INLINE opus_uint32 ec_if_below(opus_uint32 d, opus_uint32 t, opus_uint32 a, opus_uint32 b)
{
   __asm__("cmpl %2, %1\n\tcmovb %3, %0" : "+r"(b) : "r"(d), "r"(t), "r"(a) : "cc");
   return b;
}

/* ec_dec_normalize() */
EC_X86_INLINE void ec_dec_refill(ec_dec *dec, ec_dec_regs *s)
{
   while (__builtin_expect(s->rng <= EC_CODE_BOT, 0))
   {
      int sym = dec->rem;
      dec->nbits_total += EC_SYM_BITS;
      s->rng <<= EC_SYM_BITS;
      dec->rem = dec->offs < dec->storage ? dec->buf[dec->offs++] : 0;
      sym = (sym<<EC_SYM_BITS|dec->rem)>>(EC_SYM_BITS-EC_CODE_EXTRA);
      s->val = ((s->val<<EC_SYM_BITS)+(EC_SYM_MAX&~sym))&(EC_CODE_TOP-1);
   }
}

/* ec_dec_icdf() of the table { x, 0 }, without a branch on the symbol */
EC_X86_INLINE int ec_dec_binary(ec_dec *dec, ec_dec_regs *s, unsigned x, unsigned ftb)
{
   const opus_uint32 d = s->val, t = (s->rng>>ftb)*x;
   s->val = ec_if_below(d, t, d, d - t);
   s->rng = ec_if_below(d, t, t, s->rng - t);
   ec_dec_refill(dec, s);
   return d < t;
}

/* ec_dec_icdf() of the table { x0, x1, x2, 0 } with x0 >= x1 >= x2, any of them zero, without a branch on the symbol.
 * With all of them zero nothing is read and nothing changes. */
EC_X86_INLINE int ec_dec_quaternary(ec_dec *dec, ec_dec_regs *s, unsigned x0, unsigned x1, unsigned x2, unsigned ftb)
{
   const opus_uint32 r = s->rng>>ftb, d = s->val, t0 = r*x0, t1 = r*x1, t2 = r*x2;
   const opus_uint32 hi = ec_if_below(d, t2, t2, ec_if_below(d, t1, t1, ec_if_below(d, t0, t0, s->rng)));
   const opus_uint32 lo = ec_if_below(d, t2,  0, ec_if_below(d, t1, t2, ec_if_below(d, t0, t1, t0)));
   s->val = d - lo;
   s->rng = hi - lo;
   ec_dec_refill(dec, s);
   return (d < t0) + (d < t1) + (d < t2);
}

/* the table of ec_laplace_decode_p0() and ec_laplace_encode_p0(): entry i from the one before, up to the sixth */
EC_X86_INLINE unsigned ec_laplace_next(unsigned y, unsigned decay, int i)
{
   y = y*decay>>15;
   return y > (unsigned)(7-i) ? y : (unsigned)(7-i);
}

/* ec_laplace_decode_p0(); the table is worked out only as far as it is read */
EC_X86_INLINE int ec_dec_laplace_p0(ec_dec *dec, ec_dec_regs *s, unsigned p0, unsigned decay)
{
   const unsigned x = 32768 - p0;
   const opus_uint32 r0 = s->rng>>15, d = s->val, t0 = r0*x, t1 = r0*(x>>1);
   unsigned y[3];
   int value = 1, v, neg;
   /* zero is the likely value, so this branch is worth it; the sign is a coin toss */
   if (d >= t0)
   {
      s->val = d - t0;
      s->rng -= t0;
      ec_dec_refill(dec, s);
      return 0;
   }
   neg = -(d < t1);
   s->val = ec_if_below(d, t1, d, d - t1);
   s->rng = ec_if_below(d, t1, t1, t0 - t1);
   ec_dec_refill(dec, s);
   /* the first three values without a branch: how far the table goes is random as well, but seldom further */
   y[0] = decay > 7 ? decay : 7;
   for (v = 1; v < 3; v++) y[v] = ec_laplace_next(y[v-1], decay, v);
   do {
      const opus_uint32 r = s->rng>>15, e = s->val, a = r*y[0], b = r*y[1], c = r*y[2];
      opus_uint32 hi, lo;
      if (__builtin_expect(e < c, 0))
      {
         unsigned z = y[2];
         hi = lo = c;
         for (v = 2; e < lo; )
         {
            v++;
            z = v == 7 ? 0 : ec_laplace_next(z, decay, v);
            hi = lo;
            lo = r*z;
         }
      } else {
         hi = ec_if_below(e, b, b, ec_if_below(e, a, a, s->rng));
         lo = ec_if_below(e, b, c, ec_if_below(e, a, b, a));
         v = (e < a) + (e < b);
      }
      s->val = e - lo;
      s->rng = hi - lo;
      ec_dec_refill(dec, s);
      value += v;
   } while (v == 7);
   return (value ^ neg) - neg;
}

typedef struct { opus_uint32 rng, val; } ec_enc_regs;

EC_X86_INLINE ec_enc_regs ec_enc_load(const ec_enc *enc) { ec_enc_regs s; s.rng = enc->rng; s.val = enc->val; return s; }
EC_X86_INLINE void ec_enc_store(ec_enc *enc, ec_enc_regs s) { enc->rng = s.rng; enc->val = s.val; }

/* ec_write_byte() */
EC_X86_INLINE void ec_enc_put(ec_enc *enc, unsigned v)
{
   if (enc->offs+enc->end_offs >= enc->storage) enc->error = -1;
   else enc->buf[enc->offs++] = (unsigned char)v;
}

/* ec_enc_normalize() and ec_enc_carry_out() */
EC_X86_INLINE void ec_enc_flush(ec_enc *enc, ec_enc_regs *s)
{
   while (__builtin_expect(s->rng <= EC_CODE_BOT, 0))
   {
      const int c = (int)(s->val>>EC_CODE_SHIFT);
      if (__builtin_expect(c != EC_SYM_MAX, 1))
      {
         const int carry = c>>EC_SYM_BITS;
         if (enc->rem >= 0) ec_enc_put(enc, enc->rem+carry);
         for (; enc->ext > 0; enc->ext--) ec_enc_put(enc, (EC_SYM_MAX+carry)&EC_SYM_MAX);
         enc->rem = c&EC_SYM_MAX;
      }
      else enc->ext++;
      s->val = (s->val<<EC_SYM_BITS)&(EC_CODE_TOP-1);
      s->rng <<= EC_SYM_BITS;
      enc->nbits_total += EC_SYM_BITS;
   }
}

/* ec_enc_icdf(): the symbol's own entry of the table, and the one before it. For the first symbol first is all ones, else zero.
 * A first symbol of entry zero writes nothing and changes nothing. */
EC_X86_INLINE void ec_enc_step(ec_enc *enc, ec_enc_regs *s, unsigned own, unsigned before, opus_uint32 first, unsigned ftb)
{
   const opus_uint32 r = s->rng>>ftb, b = r*before, hi = b ^ ((b^s->rng)&first);
   s->val += s->rng - hi;
   s->rng = hi - r*own;
   ec_enc_flush(enc, s);
}

/* ec_laplace_encode_p0() */
EC_X86_INLINE void ec_enc_laplace_p0(ec_enc *enc, ec_enc_regs *s, int value, unsigned p0, unsigned decay)
{
   const unsigned x = 32768 - p0;
   const opus_uint32 neg = -(opus_uint32)(value < 0);
   unsigned y[5];
   if (value == 0)
   {
      ec_enc_step(enc, s, x, 0, ~(opus_uint32)0, 15);
      return;
   }
   /* 1: from x/2 to x, 2: from 0 to x/2 */
   ec_enc_step(enc, s, (x>>1)&~neg, x ^ ((x^(x>>1))&neg), 0, 15);
   value = (value ^ (int)neg) - (int)neg - 1;
   /* y[i+1] is entry i. The first four at once: how far the table goes is random, but seldom further */
   y[0] = 0;
   y[1] = decay > 7 ? decay : 7;
   y[2] = ec_laplace_next(y[1], decay, 1);
   y[3] = ec_laplace_next(y[2], decay, 2);
   y[4] = ec_laplace_next(y[3], decay, 3);
   do {
      const int k = IMIN(value, 7);
      if (__builtin_expect(k < 4, 1)) ec_enc_step(enc, s, y[k+1], y[k], -(opus_uint32)(k == 0), 15);
      else
      {
         unsigned z = y[4], before = z;
         int i;
         for (i = 4; i <= k; i++)
         {
            before = z;
            z = i == 7 ? 0 : ec_laplace_next(z, decay, i);
         }
         ec_enc_step(enc, s, z, before, 0, 15);
      }
      value -= 7;
   } while (value >= 0);
}

#endif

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

/* the range decoder's symbols for loops that decode many of them. The loop copies its ec_dec to a local, decodes with these and
   copies it back, so the state stays in registers. Same results and same final state as entdec.c. */
#ifndef ENTDEC_INLINE_H
#define ENTDEC_INLINE_H

#include "entdec.h"
#include "mfrngcod.h"

/* One helper left out of line is enough for the local copy to live in memory, and then every symbol waits for a store and a load. */
#if defined(__GNUC__) && defined(__OPTIMIZE__)
# define EC_DEC_INLINE __attribute__((always_inline)) static OPUS_INLINE
#else
# define EC_DEC_INLINE static OPUS_INLINE
#endif

/* gcc: _x may have changed. The same comparison again is then a select of its own; otherwise gcc makes one jump of all of them, and half of
   those jumps would go wrong. */
#if defined(__GNUC__)
# define EC_DEC_KEEP(_x) __asm__("":"+r"(_x))
#else
# define EC_DEC_KEEP(_x) ((void)0)
#endif

/* The local copy reads one byte ahead, so that a symbol does not wait for it: rem holds the last byte used and, below it, the next one, and
   ext what ec_dec_normalize() will add. Between ec_dec_ahead(), after copying, and ec_dec_write_back() only the functions below may use it. */
EC_DEC_INLINE void ec_dec_ahead(ec_dec *_copy,int _last){
  _copy->rem=_last<<EC_SYM_BITS|(_copy->offs<_copy->storage?_copy->buf[_copy->offs]:0);
  _copy->ext=EC_SYM_MAX&~(_copy->rem>>(EC_SYM_BITS-EC_CODE_EXTRA));
}
/* ec_dec_normalize(). Five symbols in six need no byte. */
EC_DEC_INLINE void ec_dec_normalize_ahead(ec_dec *_copy){
  while(_copy->rng<=EC_CODE_BOT){
    _copy->nbits_total+=EC_SYM_BITS;
    _copy->rng<<=EC_SYM_BITS;
    _copy->val=((_copy->val<<EC_SYM_BITS)+_copy->ext)&(EC_CODE_TOP-1);
    _copy->offs+=_copy->offs<_copy->storage;
    ec_dec_ahead(_copy,_copy->rem&EC_SYM_MAX);
  }
}

/* Back from a local copy that only the functions in this file have changed. Not as a struct: that reads the fields just written again as
   vectors, which has to wait until the stores are done. */
EC_DEC_INLINE void ec_dec_write_back(ec_dec *_this,const ec_dec *_copy){
  _this->nbits_total=_copy->nbits_total;
  _this->offs=_copy->offs;
  _this->rng=_copy->rng;
  _this->val=_copy->val;
  _this->rem=_copy->rem>>EC_SYM_BITS;
}

/* A symbol with two values: ec_dec_icdf*() on the table { _icdf0, 0 } */
EC_DEC_INLINE int ec_dec_icdf2_inline(ec_dec *_this,unsigned _icdf0,unsigned _ftb){
  opus_uint32 t=_this->rng;
  opus_uint32 d=_this->val;
  opus_uint32 s=IMUL32(t>>_ftb,_icdf0);
  /* both differences at once with the comparison: one step less until the next symbol than select, then subtract */
  opus_uint32 t1=t-s;
  opus_uint32 d1=d-s;
  int ret=d<s;
  EC_DEC_KEEP(t1);
  EC_DEC_KEEP(d1);
  _this->rng=d<s?s:t1;
  EC_DEC_KEEP(s);
  _this->val=d<s?d:d1;
  ec_dec_normalize_ahead(_this);
  return ret;
}

/* A symbol with three values: the table { _icdf0, _icdf1, 0 } */
EC_DEC_INLINE int ec_dec_icdf3_inline(ec_dec *_this,unsigned _icdf0,unsigned _icdf1,unsigned _ftb){
  opus_uint32 t=_this->rng;
  opus_uint32 d=_this->val;
  opus_uint32 r=t>>_ftb;
  opus_uint32 s0=IMUL32(r,_icdf0);
  opus_uint32 s1=IMUL32(r,_icdf1); /* at most s0 */
  /* the results for the first and the second value; those for the third are s1 and d */
  opus_uint32 t0=t-s0;
  opus_uint32 d0=d-s0;
  opus_uint32 t1=s0-s1;
  opus_uint32 d1=d-s1;
  int ret=(d<s0)+(d<s1);
  EC_DEC_KEEP(t0);
  EC_DEC_KEEP(d0);
  EC_DEC_KEEP(t1);
  EC_DEC_KEEP(d1);
  EC_DEC_KEEP(d);
  t1=d<s1?s1:t1;
  EC_DEC_KEEP(d);
  d1=d<s1?d:d1;
  EC_DEC_KEEP(d);
  _this->rng=d<s0?t1:t0;
  EC_DEC_KEEP(d);
  _this->val=d<s0?d1:d0;
  ec_dec_normalize_ahead(_this);
  return ret;
}

/* ec_dec_icdf() on a table of four or more: the first three values without a jump, the others one by one */
EC_DEC_INLINE int ec_dec_icdf4_inline(ec_dec *_this,const unsigned char *_icdf,unsigned _ftb){
  opus_uint32 t=_this->rng;
  opus_uint32 d=_this->val;
  opus_uint32 r=t>>_ftb;
  opus_uint32 s0=IMUL32(r,_icdf[0]);
  opus_uint32 s1=IMUL32(r,_icdf[1]);
  opus_uint32 low=IMUL32(r,_icdf[2]);
  int ret=2;
  if(d<low){
    do{
      t=low;
      low=IMUL32(r,_icdf[++ret]);
    }
    while(d<low);
  }
  else{
    ret=(d<s0)+(d<s1);
    EC_DEC_KEEP(d);
    low=d<s1?low:s1;
    EC_DEC_KEEP(d);
    low=d<s0?low:s0;
    EC_DEC_KEEP(d);
    t=d<s0?s0:t;
    EC_DEC_KEEP(d);
    t=d<s1?s1:t;
    EC_DEC_KEEP(t);
  }
  _this->val=d-low;
  _this->rng=t-low;
  ec_dec_normalize_ahead(_this);
  return ret;
}

/* ec_dec_icdf() */
EC_DEC_INLINE int ec_dec_icdf_inline(ec_dec *_this,const unsigned char *_icdf,unsigned _ftb){
  opus_uint32 s=_this->rng;
  opus_uint32 d=_this->val;
  opus_uint32 r=s>>_ftb;
  opus_uint32 t;
  int ret=-1;
  do{
    t=s;
    s=IMUL32(r,_icdf[++ret]);
  }
  while(d<s);
  _this->val=d-s;
  _this->rng=t-s;
  ec_dec_normalize_ahead(_this);
  return ret;
}

#endif

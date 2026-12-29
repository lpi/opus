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

/* the range encoder for a list of symbols that is known beforehand. Whether a symbol is the first of its table and whether it
   completes a byte are coin tosses to the branch predictor; here neither is a jump. Same bytes and same final state as entenc.c. */
#ifndef ENTENC_INLINE_H
#define ENTENC_INLINE_H

#include "entenc.h"
#include "mfrngcod.h"

/* Symbol _s of an 8-bit table as a list entry: _icdf[_s-1] (0 for the first symbol, and only for that) and _icdf[_s] */
#define EC_ENC_ENTRY(_hi,_lo) ((opus_uint16)((_hi)|(_lo)<<8))

static OPUS_INLINE opus_uint16 ec_enc_entry_icdf(int _s,const unsigned char *_icdf){
  int nz=_s>0;
  return EC_ENC_ENTRY(_icdf[_s-nz]&-nz,_icdf[_s]);
}

#define EC_ENC_CHUNK 64

/* gcc: compute this value as written, so that what follows is a select and not a jump */
#if defined(__GNUC__)
# define EC_ENC_KEEP(_x) __asm__("":"+r"(_x))
#else
# define EC_ENC_KEEP(_x) ((void)0)
#endif

/* ec_enc_carry_out() for _n symbols */
static OPUS_INLINE void ec_enc_carry_out_list(ec_enc *_this,const opus_uint16 *_c,int _n){
  opus_uint32 offs=_this->offs;
  opus_uint32 ext=_this->ext;
  opus_uint32 end=_this->storage-_this->end_offs; /* end_offs<=storage */
  int rem=_this->rem;
  int i;
  for(i=0;i<_n;i++){
    int c=_c[i];
    if(c!=EC_SYM_MAX){
      int carry=c>>EC_SYM_BITS;
      if(rem>=0){
        if(offs<end)_this->buf[offs++]=(unsigned char)(rem+carry);
        else _this->error|=-1;
      }
      for(;ext>0;ext--){
        if(offs<end)_this->buf[offs++]=(unsigned char)(EC_SYM_MAX+carry);
        else _this->error|=-1;
      }
      rem=c&EC_SYM_MAX;
    }
    else ext++;
  }
  _this->offs=offs;
  _this->ext=ext;
  _this->rem=rem;
}

/* ec_enc_icdf(...,8) for the _n entries of _list, in order */
static OPUS_INLINE void ec_enc_list(ec_enc *_this,const opus_uint16 *_list,int _n){
  opus_uint16 out[2*EC_ENC_CHUNK+1];
  opus_uint32 rng=_this->rng;
  opus_uint32 val=_this->val;
  int nbits=0;
  while(_n>0){
    int i;
    int m=0;
    int n=IMIN(_n,EC_ENC_CHUNK);
    for(i=0;i<n;i++){
      opus_uint32 hi=_list[i]&0xFF;
      opus_uint32 lo=_list[i]>>8;
      opus_uint32 first=-(opus_uint32)(hi==0);
      opus_uint32 low=first&0xFF;
      opus_uint32 r=rng>>8;
      opus_uint32 add=(rng&~first)-IMUL32(r,hi);
      opus_uint32 test;
      opus_uint32 up;
      /* The first symbol: rng-r*lo = r*(256-lo)+(rng&255), and val stays. Others: rng = r*(hi-lo), val += rng-r*hi. */
      EC_ENC_KEEP(low);
      EC_ENC_KEEP(add);
      val+=add;
      rng=(rng&low)+IMUL32(r,hi+(first&256)-lo);
      out[m]=(opus_uint16)(val>>EC_CODE_SHIFT);
      test=rng;
      EC_ENC_KEEP(test);
      m+=test<=EC_CODE_BOT;
      /* Three separate tests of the same, or they become one jump */
      up=(val<<EC_SYM_BITS)&(EC_CODE_TOP-1);
      EC_ENC_KEEP(up);
      EC_ENC_KEEP(test);
      val=test<=EC_CODE_BOT?up:val;
      up=rng<<EC_SYM_BITS;
      EC_ENC_KEEP(up);
      rng=rng<=EC_CODE_BOT?up:rng;
      EC_ENC_KEEP(rng);
      /* A second byte takes a probability of 1/256 and the smallest range */
      while(rng<=EC_CODE_BOT){
        out[m++]=(opus_uint16)(val>>EC_CODE_SHIFT);
        val=(val<<EC_SYM_BITS)&(EC_CODE_TOP-1);
        rng<<=EC_SYM_BITS;
      }
    }
    ec_enc_carry_out_list(_this,out,m);
    nbits+=m;
    _list+=n;
    _n-=n;
  }
  _this->rng=rng;
  _this->val=val;
  _this->nbits_total+=nbits*EC_SYM_BITS;
}

#endif

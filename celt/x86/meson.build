# Copyright (c) 2026 Li Pi
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# - Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
#
# - Redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution.
#
# - Neither the name of Internet Society, IETF or IETF Trust, nor the
# names of specific contributors, may be used to endorse or promote
# products derived from this software without specific prior written
# permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
# OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# The x86-64 build of the fast kernels: the codec again for AVX2 and for
# AVX-512 (see opus_x86_dispatch.c). Tables and weights are shared.
fast_libs = []
if fast_target == 'x86_64'
  fast_shared = sources['FAST_SOURCES_X86_SHARED']
  fast_copy = []
  fast_all = celt_sources + silk_sources + sources['OPUS_SOURCES'] + sources['OPUS_SOURCES_FLOAT']
  if opt_deep_plc.enabled() or opt_osce.enabled()
    fast_all += dnn_sources
  endif
  foreach f : fast_all
    if f not in fast_shared
      fast_copy += f
    endif
  endforeach
  foreach level : ['avx2', 'avx512']
    fast_libs += static_library('opus-' + level, fast_copy,
      c_args: get_variable('fast_@0@_args'.format(level)) + fast_name_args,
      include_directories: silk_includes,
      dependencies: libm,
      install: false)
  endforeach
  # The names in the thunks are in assembly, where the link-time optimiser does not see them.
  fast_libs += static_library('opus-dispatch', sources['FAST_SOURCES_X86_DISPATCH'],
    c_args: ['-fno-lto'],
    include_directories: opus_includes,
    install: false)
endif

#!/usr/bin/env python3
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

"""Prints the results of scripts/bench.sh as Markdown. Usage: table.py WORK-DIRECTORY

Every speed is the time of the baseline divided by the time of the fork: 1.20
means that the baseline takes 1.20 times as long. The range is the 10th to the
90th percentile of the rounds. "In cycles" is the same comparison in CPU cycles
instead of time. "Noise" is the release timed against itself."""
import os
import subprocess
import sys

work = sys.argv[1]
what = dict(l.split('\t') for l in subprocess.run([work + '/bench'], capture_output=True, text=True, check=True).stdout.splitlines()) \
    if os.access(work + '/bench', os.X_OK) else {}


def table(directory, names):
    rows = {}
    for n in names:
        path = '%s/%s.tsv' % (directory, n)
        if os.path.exists(path):
            rows[n] = {}
            for l in open(path):
                f = l.rstrip('\n').split('\t')
                rows[n][f[2]] = dict(ns=float(f[4]), cycles=float(f[5]), speed=float(f[6]), low=float(f[7]), high=float(f[8]), speed_c=float(f[9]), same=f[10].split(','))
    if not rows:
        return
    avx2 = any('fork-avx2' in r for r in rows.values())
    counted = all(x['cycles'] for r in rows.values() for x in r.values())
    print('| Job | 1.6.1, µs per frame | fork, µs per frame | against 1.6.1 |' + (' in cycles |' if counted else '') + ' against main |' + (' AVX2 level, against 1.6.1 |' if avx2 else '')
          + ' noise | same output as 1.6.1 / main |')
    print('|---|--:|--:|--:|' + ('--:|' if counted else '') + '--:|' + ('--:|' if avx2 else '') + '--:|---|')
    for n, r in rows.items():
        f, b, m, again = r['fork'], r['1.6.1'], r['main'], r['1.6.1-again']
        cells = [what.get(n, n), '%.1f' % (b['ns'] / 1e3), '%.1f' % (f['ns'] / 1e3), '**%.2f** (%.2f to %.2f)' % (f['speed'], f['low'], f['high'])]
        if counted:
            cells.append('%.2f' % f['speed_c'])
        cells.append('%.2f' % (m['ns'] / f['ns']))
        if avx2:
            a = r.get('fork-avx2')
            cells.append('%.2f' % a['speed'] if a else '')
        cells += ['%.3f (%.3f to %.3f)' % (again['speed'], again['low'], again['high']),
                  '%s / %s' % tuple('yes' if x in f['same'] else 'no' for x in ('1.6.1', 'main'))]
        print('| ' + ' | '.join(cells) + ' |')
    print()


order = list(what) or sorted({f[:-4] for d, _, fs in os.walk(work + '/result') for f in fs if f.endswith('.tsv')})
dred = [n for n in order if '-dred-' in n]
neural = [n for n in order if n.endswith(('deepplc', 'lace'))]
plain = [n for n in order if n not in dred and n not in neural]
if os.path.isdir(work + '/result'):
    for d in sorted(os.listdir(work + '/result')):
        for title, names in (('voice and music', plain), ('neural decoder features', neural), ('with DRED', dred)):
            if any(os.path.exists('%s/result/%s/%s.tsv' % (work, d, n)) for n in names):
                print('### %s, %s\n' % (d, title))
                table('%s/result/%s' % (work, d), names)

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

"""Checks that every upstream C file this fork edits is upstream's file again
when none of the fork's macros is defined.

Usage: check-upstream-files.py [-v] [UPSTREAM-COMMIT]

UPSTREAM-COMMIT defaults to the merge base with upstream/main.  Each file is
run through a small evaluator that knows only one thing: the macros in FORK are
undefined.  What is left must be upstream's text, apart from blank lines and
from how a condition is spelt ("#ifdef X" and "#if defined(X)").
Exits 0 if all files match and 1 if one does not (-v prints the difference).
"""
import difflib
import re
import subprocess
import sys

FORK = {
    'OPUS_FAST', 'OPUS_ARM_NEON_EXACT', 'OPUS_ARM_DOTPROD_DISPATCH',
    'OPUS_ARM_DOTPROD_KERNELS', 'OPUS_X86_BASE', 'OPUS_X86_COPY_AVX2',
    'OPUS_X86_COPY_AVX512',
    # defined by the fork's own headers when one of the above is
    'ENC_NEON', 'ENC_NEON_SUMS', 'TANH16_NEON', 'CONV2D_PAIR', 'PITCHDNN_FRAMES',
}

TOKEN = re.compile(r'\s*(&&|\|\||!(?!=)|\(|\)|defined\b|[A-Za-z_]\w*|\d\w*|==|!=|<=|>=|<<|>>|[-+*/%<>&|^~?:,])')


class Skip(Exception):
    """An expression this parser does not handle: left alone."""


def simplify(expr):
    """The value of a condition: True, False or the text that is left of it."""
    toks, pos = [], 0
    expr = re.sub(r'/\*.*?\*/', ' ', expr).strip()
    while pos < len(expr):
        m = TOKEN.match(expr, pos)
        if not m:
            raise Skip(expr)
        toks.append(m.group(1))
        pos = m.end()
    i = 0

    def peek():
        return toks[i] if i < len(toks) else None

    def binary(op, sub, stop, neutral):
        nonlocal i
        parts = [sub()]
        while peek() == op:
            i += 1
            parts.append(sub())
        if any(p is stop for p in parts):
            return stop
        rest = [p for p in parts if p is not neutral]
        if not rest:
            return neutral
        return rest[0] if len(rest) == 1 else (op, rest)

    def p_or():
        return binary('||', p_and, True, False)

    def p_and():
        return binary('&&', p_not, False, True)

    def p_not():
        nonlocal i
        if peek() == '!':
            i += 1
            v = p_not()
            return (not v) if isinstance(v, bool) else ('!', [v])
        return p_atom()

    def p_atom():
        nonlocal i
        t = peek()
        if t == '(':
            i += 1
            v = p_or()
            if peek() != ')':
                raise Skip(expr)
            i += 1
        elif t == 'defined':
            i += 1
            paren = peek() == '('
            i += paren
            name = peek()
            i += 1
            if paren:
                if peek() != ')':
                    raise Skip(expr)
                i += 1
            v = False if name in FORK else 'defined(%s)' % name
        elif t is None or t in ('&&', '||', ')'):
            raise Skip(expr)
        else:
            words = []
            while peek() not in (None, '&&', '||', ')'):
                if peek() in FORK or peek() in ('(', 'defined'):
                    raise Skip(expr)
                words.append(peek())
                i += 1
            v = ' '.join(words)
        return v

    v = p_or()
    if i != len(toks):
        raise Skip(expr)
    return v


def show(v, outer=None):
    if isinstance(v, str):
        return v
    op, parts = v
    if op == '!':
        return '!' + show(parts[0], '!')
    s = (' %s ' % op).join(show(p, op) for p in parts)
    return '(%s)' % s if outer not in (None, op) else s


def in_comment(line, inside):
    """Whether a block comment is open at the end of the line."""
    line = re.sub(r'"(\\.|[^"\\])*"', '""', line)
    while True:
        i = line.find('*/' if inside else '/*')
        if i < 0:
            return inside
        line = line[i+2:]
        inside = not inside


DIRECTIVE = re.compile(r'\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)', re.S)


def strip(text):
    """The text without what the undefined macros of the fork switch off."""
    lines, out, stack = text.split('\n'), [], []
    n, comment = 0, False
    while n < len(lines):
        line = lines[n]
        n += 1
        m = None if comment else DIRECTIVE.match(line)
        comment = in_comment(line, comment)
        while m and line.endswith('\\') and n < len(lines):
            line = line[:-1] + ' ' + lines[n].strip()
            n += 1
            m = DIRECTIVE.match(line)
        live = not stack or stack[-1]['live']
        if not m:
            if live:
                out.append(line.rstrip())
            continue
        kind, arg = m.group(1), m.group(2)
        if kind in ('ifdef', 'ifndef', 'if', 'elif'):
            arg = re.sub(r'/\*.*?(\*/|$)', '', arg).strip()
            try:
                if kind == 'ifdef':
                    v = simplify('defined(%s)' % arg)
                elif kind == 'ifndef':
                    v = simplify('!defined(%s)' % arg)
                else:
                    v = simplify(arg)
            except Skip:
                if any(re.search(r'\b%s\b' % f, arg) for f in FORK):
                    raise SystemExit('cannot evaluate: ' + line)
                v = ' '.join(arg.split())
        if kind in ('ifdef', 'ifndef', 'if'):
            f = {'outer': live, 'shown': False, 'done': False}
            stack.append(f)
            f['live'] = live and v is not False
            if live and v is True:
                f['done'] = True
            elif live and v is not False:
                f['shown'] = True
                out.append('#if ' + (show(v)))
        elif kind == 'elif':
            f = stack[-1]
            f['live'] = f['outer'] and not f['done'] and v is not False
            if f['live']:
                if v is True:
                    f['done'] = True
                    if f['shown']:
                        out.append('#else')
                else:
                    out.append(('#elif ' if f['shown'] else '#if ') + show(v))
                    f['shown'] = True
        elif kind == 'else':
            f = stack[-1]
            f['live'] = f['outer'] and not f['done']
            if f['live'] and f['shown']:
                out.append('#else')
        else:
            f = stack.pop()
            if f['shown']:
                out.append('#endif')
    return [l for l in out if l.strip()]


def git(*args):
    return subprocess.run(('git',) + args, check=True, capture_output=True,
                          text=True, errors='surrogateescape').stdout


def main():
    args = sys.argv[1:]
    verbose = '-v' in args
    args = [a for a in args if a != '-v']
    base = args[0] if args else git('merge-base', 'HEAD', 'upstream/main').strip()
    top = git('rev-parse', '--show-toplevel').strip()
    files = git('-C', top, 'diff', '--name-only', '--diff-filter=MT', base, '--', '*.c', '*.h').split()
    gone = git('-C', top, 'diff', '--name-only', '--diff-filter=D', base).split()
    bad = 0
    for name in gone:
        print('deleted: ' + name)
        bad += 1
    for name in files:
        if name in OWN:
            print('%s: changed on purpose (%s)' % (name, OWN[name]))
            continue
        with open(top + '/' + name, errors='surrogateescape') as f:
            ours = strip(f.read())
        theirs = strip(git('-C', top, 'show', base + ':' + name))
        if ours != theirs:
            bad += 1
            diff = list(difflib.unified_diff(theirs, ours, 'upstream/' + name, name, lineterm=''))
            print('%s: differs from upstream without the fork\'s macros (%d lines)'
                  % (name, sum(l[0] in '+-' for l in diff) - 2))
            if verbose:
                print('\n'.join(diff))
    print('%d upstream C files edited, %d differ' % (len(files), bad))
    return bad != 0


# Files of upstream's that this fork changes in every build, with the reason.
OWN = {
    'silk/arm/NSQ_del_dec_neon_intr.c': 'narrow copy of a state for four states at complexity 10, same output',
}

if __name__ == '__main__':
    sys.exit(main())

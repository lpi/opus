#!/usr/bin/env bash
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

# Merges xiph/opus into this fork, on a branch of its own, and runs the gate.
#
#   scripts/sync-upstream.sh [--remote NAME] [--branch NAME] [-- GATE OPTIONS]
#
#   --remote   the remote of xiph/opus (upstream; added if it is missing)
#   --branch   its branch (main)
#
# Run it on the branch that upstream goes into, with nothing uncommitted. The
# result is the branch sync/<short sha of upstream>; the current branch does
# not change, and nothing is pushed.
#
# Exit code:
#    0  nothing new upstream
#   10  merged, and the gate passed
#   20  conflicts; the files are listed, no branch is left behind
#   30  merged, but the gate failed; the branch is left for the repair
#    1  could not start (uncommitted changes, no network, branch exists)
set -u
cd "$(dirname "$0")/.." || exit 1
remote=upstream branch=main
while [ $# -gt 0 ]; do
  case $1 in
    --remote) remote=$2; shift 2 ;;
    --branch) branch=$2; shift 2 ;;
    --) shift; break ;;
    *) sed -n '/^# Merges/,/^set -u/p' "$0" | sed '$d;s/^# \{0,1\}//'; exit 1 ;;
  esac
done
stop() { echo "sync: $*" >&2; exit 1; }

git diff --quiet HEAD -- || stop "there are uncommitted changes"
start=$(git symbolic-ref --quiet --short HEAD) || stop "not on a branch"
git remote get-url "$remote" > /dev/null 2>&1 || git remote add "$remote" https://github.com/xiph/opus.git
git fetch --quiet --no-tags "$remote" "+refs/heads/$branch:refs/remotes/$remote/$branch" || stop "cannot fetch $remote"
theirs=$(git rev-parse "refs/remotes/$remote/$branch")
short=$(git rev-parse --short "$theirs")
if git merge-base --is-ancestor "$theirs" HEAD; then
  echo "nothing new: $start has $remote/$branch $short"
  exit 0
fi

base=$(git merge-base HEAD "$theirs") || stop "no common history with $remote/$branch"
work=$(mktemp -d) || stop "no temporary directory"
trap 'rm -rf "${work:?}"' EXIT
git diff --name-only "$base" HEAD | sort > "$work/ours"
git diff --name-only "$base" "$theirs" | sort > "$work/theirs"
echo "new in $remote/$branch since $(git rev-parse --short "$base"), * = touches a file that this fork changes too:"
git rev-list --reverse "$base..$theirs" | while read -r c; do
  mark=' '
  git diff-tree --no-commit-id --name-only -r -m "$c" | sort -u | comm -12 - "$work/ours" | grep -q . && mark='*'
  printf '%s %s\n' "$mark" "$(git log -1 --format='%h %cs %s' "$c")"
done
if comm -12 "$work/ours" "$work/theirs" | grep -q .; then
  echo "changed on both sides (read these after the merge, a clean merge can still be wrong):"
  comm -12 "$work/ours" "$work/theirs" | sed 's/^/  /'
fi

new=sync/$short
git show-ref --verify --quiet "refs/heads/$new" && stop "the branch $new exists already"
git switch --quiet -c "$new" || stop "cannot create $new"
if ! git merge --quiet --no-ff -m "Merge xiph/opus $short" "$theirs" > "$work/merge" 2>&1; then
  files=$(git diff --name-only --diff-filter=U)
  git merge --abort 2> /dev/null
  git switch --quiet "$start"
  git branch --quiet -D "$new"
  if [ -z "$files" ]; then cat "$work/merge" >&2; stop "the merge failed"; fi
  echo "conflicts:"
  echo "$files" | sed 's/^/  /'
  echo "to resolve them: git switch -c $new && git merge $short"
  exit 20
fi
echo "merged into $new, running the gate"
if scripts/gate.sh --upstream "$remote/$branch" "$@"; then code=10; else code=30; fi
git switch --quiet "$start"
if [ $code = 10 ]; then echo "$new is ready: git merge --ff-only $new"
else echo "the gate failed; repair it on $new"; fi
exit $code

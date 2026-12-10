#!/bin/sh
# Pin the editable upstream tree and preserve local changes.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
source_dir=${1:-"$root/vendor/llama.cpp"}
revision=757b728aa93d7d14052e14abc0d2badb9f4ff380
patch="$root/patches/llama-bytelevel.patch"
if [ ! -d "$source_dir/.git" ]; then
    mkdir -p "$source_dir"
    git -C "$source_dir" init
    git -C "$source_dir" remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C "$source_dir" fetch --depth 1 origin "$revision"
    git -C "$source_dir" checkout --detach FETCH_HEAD
fi
if git -C "$source_dir" apply --reverse --check "$patch" 2>/dev/null; then
    printf '%s\n' 'Patch já aplicado.'
elif git -C "$source_dir" apply --check "$patch"; then
    git -C "$source_dir" apply "$patch"
else
    printf '%s\n' 'Patch incompatível; preserve as alterações e revise manualmente.' >&2
    exit 1
fi
printf 'Fonte pronta: %s\n' "$source_dir"

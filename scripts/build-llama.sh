#!/bin/sh
# Build a user-editable llama.cpp checkout, keeping the existing binary until successful.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
source_dir=${1:-"$root/vendor/llama.cpp"}
build_dir=${2:-"$source_dir/build-mlx"}
command -v cmake >/dev/null || { echo "Instale o CMake antes de compilar." >&2; exit 1; }
cmake -S "$source_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$build_dir" --target llama-server llama-quantize --parallel 2
"$build_dir/bin/llama-server" --version
printf 'Configure o campo binary em ~/.mlx-lab/llama.json para: %s/bin/llama-server\n' "$build_dir"

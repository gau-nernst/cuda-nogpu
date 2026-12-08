#!/bin/sh
# Unpack a compile-only CUDA toolkit (no driver, no math libraries, no root) from NVIDIA's per-component redist.
# Usage: fetch-cuda.sh 13.0.0 [extra components, e.g. libcurand]   (needs curl, tar with xz, python3)
# Installs to ./cuda-<version>, as Linux binaries for the host CPU (on macOS, for the Linux container).
# Extra components get headers only, which is all compiling needs.
set -eu
ver=$1; shift
B=https://developer.download.nvidia.com/compute/cuda/redist
case "$(uname -m)" in
  x86_64|amd64) plat=linux-x86_64 ;;
  aarch64|arm64) plat=linux-sbsa ;;
  *) echo "unsupported CPU $(uname -m)" >&2; exit 1 ;;
esac
dest=cuda-$ver
mkdir -p "$dest"
manifest=$(curl -fsSL "$B/redistrib_$ver.json")
lookup() { printf '%s' "$manifest" | python3 -c 'import json,sys; print(json.load(sys.stdin).get(sys.argv[1], {}).get(sys.argv[2], {}).get("relative_path", ""))' "$1" "$plat"; }
fetch() {  # $1 = relative path, $2 = member to extract (empty = all)
  root=$(basename "$1" .tar.xz)
  curl -fsSL "$B/$1" | tar -xJf - -C "$dest" --strip-components=1 ${2:+"$root/$2"}
}
# Names vary by version (cuda_crt and libnvvm split out in 13.0, cuda_cccl became cccl by 13.5), so skip missing ones.
for c in cuda_nvcc cuda_crt cuda_cudart cuda_cccl cccl cuda_cuobjdump cuda_nvdisasm libnvvm; do
  path=$(lookup "$c")
  if [ -n "$path" ]; then echo "fetch $c"; fetch "$path" ""; fi
done
for c in "$@"; do
  path=$(lookup "$c")
  if [ -z "$path" ]; then echo "no component '$c' in $ver/$plat" >&2; exit 1; fi
  echo "fetch $c (headers)"; fetch "$path" include
done
echo "CUDA $ver in $dest"
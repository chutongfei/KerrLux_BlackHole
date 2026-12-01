#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
nvcc=${NVCC:-/usr/local/cuda-11.8/bin/nvcc}
cxx=${CXX:-g++-11}
read -ra exr_flags <<< "$(pkg-config --cflags OpenEXR libpng libjpeg)"
read -ra image_libs <<< "$(pkg-config --libs OpenEXR libpng libjpeg)"
mkdir -p build
"$cxx" -std=c++17 -O3 -fPIC "${exr_flags[@]}" -c image_io.cpp -o build/image_io.o
"$nvcc" -ccbin "$cxx" -std=c++17 -arch=sm_86 -O3 -lineinfo -Xptxas=-v -Xcompiler=-fPIC,-pthread \
    -shared kerr.cu build/image_io.o -o build/libkerr.so.next -lcufft "${image_libs[@]}" \
    -Xlinker=-rpath -Xlinker="$(dirname "$(realpath "$nvcc")")/../lib64"
mv -f build/libkerr.so.next build/libkerr.so

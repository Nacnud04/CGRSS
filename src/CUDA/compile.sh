#!/bin/bash

set -euo pipefail

case "$(hostname)" in
    hpdl380g6)
        echo "Compiling for hpdl380g6"
        cmake -S . -B build \
	       	-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-8 \
		    -DCMAKE_CUDA_ARCHITECTURES=30 \
		    -DCGRSS_LINK_STDCXXFS=ON
	    ;;
    CCAR-L-006)
        echo "Compiling for CCAR-L-006"
    	cmake -S . -B build \
            -DCGRSS_ALLOW_UNSUPPORTED_COMPILER=ON \
            -DCMAKE_CUDA_ARCHITECTURES=89
	    cmake --build build --parallel
    	;;
    passiveradarlab)
        echo "Compiling for passiveradarlab"
        cmake -S . -B build -DCGRSS_ALLOW_UNSUPPORTED_COMPILER=ON \
            -DCMAKE_CUDA_ARCHITECTURES=
        cmake --build build --parallel
	    ;;
        *)
        echo "Error: unsupported hostname: $(hostname)" >&2
        exit 1
        ;;
esac


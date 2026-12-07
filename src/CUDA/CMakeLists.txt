cmake_minimum_required(VERSION 3.18)

project(CGRSS_CUDA LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_executable(sim
    sim.cu
    chirp.cu
    elementary_kernels.cu
    facet_funcs.cu
    file_io.cu
    geometry_kernels.cu
    radar_kernels.cu
    scattering.cu
)

target_link_libraries(sim PRIVATE
    CUDA::cudart
    CUDA::cufft
)

# nvcc -O3 -lineinfo.
target_compile_options(sim PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>"
)

# -rdc=true
# CMake resolves device symbols at link time
set_target_properties(sim PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

# for CCAR-L-006's where its passed to nvcc
option(CGRSS_ALLOW_UNSUPPORTED_COMPILER
    "Pass --allow-unsupported-compiler to nvcc" OFF
)
if(CGRSS_ALLOW_UNSUPPORTED_COMPILER)
    string(APPEND CMAKE_CUDA_FLAGS " --allow-unsupported-compiler")
endif()


# for hpdl380g6's (older hardware), link libstdc++fs.
option(CGRSS_LINK_STDCXXFS
    "Link libstdc++fs (needed by some older GCC/libstdc++ combinations)" OFF
)
if(CGRSS_LINK_STDCXXFS)
    target_link_libraries(sim PRIVATE stdc++fs)
endif()

install(TARGETS sim RUNTIME DESTINATION bin)
include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)

    # Jetson AGX Thor reports SM 11.0 with CUDA 13; Jetson Orin is SM 8.7.
    # Refresh older build directories that cached the previous desktop default.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR
       CMAKE_CUDA_ARCHITECTURES STREQUAL "" OR
       CMAKE_CUDA_ARCHITECTURES STREQUAL "75")
        set(CMAKE_CUDA_ARCHITECTURES "110" CACHE STRING "CUDA architectures" FORCE)
    else()
        set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}" CACHE STRING "CUDA architectures")
    endif()
    set(CMAKE_CUDA_STANDARD 17)
endif()

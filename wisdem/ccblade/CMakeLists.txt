cmake_minimum_required(VERSION 3.18)

project(ccblade_musa LANGUAGES CXX)

set(CCBLADE_MUSA_ARCH "mp_31" CACHE STRING "MUSA architecture for the CCBlade radial-station kernels")
if(NOT CCBLADE_MUSA_ARCH STREQUAL "mp_31")
  message(FATAL_ERROR "This production slice is validated only for CCBLADE_MUSA_ARCH=mp_31")
endif()

if(DEFINED ENV{MUSA_HOME})
  set(_musa_root "$ENV{MUSA_HOME}")
else()
  set(_musa_root "/usr/local/musa")
endif()

find_path(MUSA_RUNTIME_INCLUDE musa_runtime.h PATHS "${_musa_root}/include" NO_DEFAULT_PATH REQUIRED)
find_library(MUSA_RUNTIME_LIBRARY musart PATHS "${_musa_root}/lib" NO_DEFAULT_PATH REQUIRED)

add_library(ccblade_musa SHARED musa_bem.cpp)
target_compile_features(ccblade_musa PRIVATE cxx_std_17)
target_compile_options(ccblade_musa PRIVATE -x musa "--offload-arch=${CCBLADE_MUSA_ARCH}")
target_include_directories(ccblade_musa PRIVATE "${MUSA_RUNTIME_INCLUDE}")
target_link_libraries(ccblade_musa PRIVATE "${MUSA_RUNTIME_LIBRARY}")
set_target_properties(
  ccblade_musa
  PROPERTIES
    BUILD_RPATH "${_musa_root}/lib"
    INSTALL_RPATH "${_musa_root}/lib"
)

install(TARGETS ccblade_musa LIBRARY DESTINATION .)


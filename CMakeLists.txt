cmake_minimum_required(VERSION 3.15...3.30)
project(${SKBUILD_PROJECT_NAME} LANGUAGES C)

find_package(
  Python
  COMPONENTS Interpreter Development.Module
  REQUIRED)

set(CMAKE_C_STANDARD 99)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(SKBUILD_STATE STREQUAL "editable")
  set(INSTALL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/MCEq) # Specify the
                                                        # installation directory
else()
  set(INSTALL_DIR ${SKBUILD_PROJECT_NAME}) # Specify the installation directory
endif()

# Both loaders scan their own directory for `_lib*${EXT_SUFFIX}`, so the .so has
# to land beside the __init__.py that loads it.
python_add_library(
  _libnrlmsise00 MODULE src/MCEq/geometry/nrlmsise00/nrlmsise-00_data.c
  src/MCEq/geometry/nrlmsise00/nrlmsise-00.c WITH_SOABI)
install(TARGETS _libnrlmsise00 DESTINATION ${INSTALL_DIR}/geometry/nrlmsise00)

python_add_library(_libcorsikaatm MODULE
                   src/MCEq/geometry/corsikaatm/corsikaatm.c WITH_SOABI)
install(TARGETS _libcorsikaatm DESTINATION ${INSTALL_DIR}/geometry/corsikaatm)

# Platform-neutral ETD2 step stages, diagonal factors and CSR product — no
# library deps, builds on every platform. The host backend runs them on every
# route and precision.
python_add_library(
  _libetd2_kernels MODULE src/MCEq/solvers/_kernels/etd2/etd2_kernels.c
  src/MCEq/solvers/_kernels/etd2/csr_apply_off.c
  src/MCEq/solvers/_kernels/etd2/diag_factors.c WITH_SOABI)
# Worker threads of the CSR product and the diagonal factors: GCD on macOS
# (blocks.h), OpenMP elsewhere when the compiler has it, else serial. MSVC stays
# serial: its OpenMP runtime is not redistributed with the wheel.
if(NOT APPLE AND NOT MSVC)
  find_package(OpenMP COMPONENTS C)
  if(OpenMP_C_FOUND)
    target_link_libraries(_libetd2_kernels PRIVATE OpenMP::OpenMP_C)
  endif()
endif()
# These must produce the same bits as the numpy lowering of the same formula
# table (MCEq.solvers.numerics), which tests/test_solvers.py pins. Contracting a
# * b + c into an FMA is a different rounding of the same association, so it
# would break that wherever FMA is baseline — aarch64, or x86-64 built with
# -march=native. It does not fire on baseline x86-64 only for want of an FMA
# instruction, which is luck, not a guarantee.
target_compile_options(
  _libetd2_kernels
  PRIVATE $<$<C_COMPILER_ID:GNU,Clang,AppleClang,IntelLLVM>:-ffp-contract=off>)
install(TARGETS _libetd2_kernels
        DESTINATION ${INSTALL_DIR}/solvers/_kernels/etd2)

if(APPLE)
  # –– declare and name the extension with the correct SOABI suffix
  python_add_library(_libspacc MODULE src/MCEq/solvers/_kernels/spacc/spacc.c
                     WITH_SOABI)
  target_link_libraries(_libspacc PRIVATE "-framework Accelerate")

  # Install beside the ctypes loader in the solvers kernel package.
  install(TARGETS _libspacc
          LIBRARY # on macOS, MODULE behaves like LIBRARY
                  DESTINATION ${INSTALL_DIR}/solvers/_kernels/spacc)
endif()

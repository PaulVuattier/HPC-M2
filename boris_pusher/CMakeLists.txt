cmake_minimum_required(VERSION 3.16)
project(boris_pusher LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Python module pypic (used by the notebooks), built only if pybind11 is found.
# Pick the Python it is built for with -DPython_EXECUTABLE=/path/to/python.
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG QUIET)
if(pybind11_FOUND)
  pybind11_add_module(pypic src/pypic.cpp)
  target_include_directories(pypic PRIVATE include)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    # -ffp-contract=off: keep a*b+c from fusing into an FMA, so that results
    # compared bitwise do not differ in the last ulp.
    target_compile_options(pypic PRIVATE -Wall -Wextra -O2 -ffp-contract=off)
  endif()
else()
  message(STATUS "pybind11 not found: skipping the pypic Python module")
endif()

enable_testing()
# Two parts, also usable alone: ctest -L physics, ctest -L numerics.
#   physics   the code reproduces what the plasma theory predicts
#   numerics  the code returns the values expected from the scheme, and with what errors
# Python tests (tests/physics, tests/numerics; unittest + ddt) through the pypic module.
if(pybind11_FOUND)
  set(TESTS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  foreach(part physics numerics)
    add_test(NAME ${part}_tests
             COMMAND ${Python_EXECUTABLE} -m unittest discover -s ${TESTS_DIR}/${part} -t ${TESTS_DIR})
    set_tests_properties(${part}_tests PROPERTIES LABELS ${part}
                         ENVIRONMENT "PYPIC_BUILD=$<TARGET_FILE_DIR:pypic>")
  endforeach()
endif()

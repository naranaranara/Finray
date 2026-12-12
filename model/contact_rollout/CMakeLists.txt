cmake_minimum_required(VERSION 3.15)
project(finray_contact LANGUAGES CXX)
add_library(contact_solver SHARED impulse.cpp)
set_target_properties(contact_solver PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}>"
    LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}>")

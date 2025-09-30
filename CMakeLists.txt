cmake_minimum_required(VERSION 3.28)
project(sort_drawer)
set(CMAKE_CXX_STANDARD 23)
find_package(raylib CONFIG REQUIRED)
find_package(OpenMP COMPONENTS CXX REQUIRED)



add_executable(${PROJECT_NAME} main.cpp)


target_link_libraries(${PROJECT_NAME} PRIVATE ${OpenCV_LIBS})
target_link_libraries(${PROJECT_NAME} PRIVATE raylib)
target_link_libraries(${PROJECT_NAME} PUBLIC OpenMP::OpenMP_CXX)
if (OPENMP_FOUND)
    target_compile_options(${PROJECT_NAME} PRIVATE ${OpenMP_CXX_FLAGS}) # For C++
    target_compile_options(${PROJECT_NAME} PRIVATE ${OpenMP_C_FLAGS})
endif()

set(CMAKE_CXX_FLAGS_DEBUG "-g")
cmake_minimum_required(VERSION 3.21)
project(consumer LANGUAGES CXX)

find_package(SlateTide 0.1 CONFIG REQUIRED)
add_executable(client main.cpp)
target_compile_features(client PRIVATE cxx_std_17)
target_link_libraries(client PRIVATE SlateTide::slatetide)
enable_testing()
add_test(NAME client COMMAND client)

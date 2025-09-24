# CMakeLists.txt
cmake_minimum_required(VERSION 3.12)
project(realtime_bev)

set(CMAKE_CXX_STANDARD 17)
find_package(realsense2 REQUIRED)
find_package(OpenCV REQUIRED core imgproc highgui)

add_executable(realtime_bev realtime_bev.cpp)
target_link_libraries(realtime_bev realsense2::realsense2 ${OpenCV_LIBS})

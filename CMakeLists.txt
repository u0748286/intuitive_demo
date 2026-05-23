cmake_minimum_required(VERSION 3.16)
project(intuitive_demo)

set(CMAKE_CXX_STANDARD 17)

set(OpenCV_DIR "C:/opencv/OpenCV-MinGW-Build-OpenCV-4.5.5-x64")
include_directories(${OpenCV_DIR}/include)
link_directories(${OpenCV_DIR}/x64/mingw/lib)

add_executable(intuitive_demo
    main.cpp
    detector.cpp
    tracker.cpp
    single_pipeline.cpp
    multi_pipeline.cpp
    detector.h multi_pipeline.h single_pipeline.h tracker.h
)

target_link_libraries(intuitive_demo
    opencv_core455
    opencv_imgproc455
    opencv_imgcodecs455
    opencv_videoio455
    opencv_highgui455
    opencv_dnn455
)
cmake_minimum_required(VERSION 3.16)
project(unitree_rl_sim2sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -Wall")

set(MUJOCO_DIR "$ENV{HOME}/mujoco-4.2.0")
set(ONNXRUNTIME_DIR "${PROJECT_SOURCE_DIR}/third_party/onnxruntime")

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(yaml-cpp REQUIRED)

option(ENABLE_ROS2 "Enable ROS2 Foxy /cmd_vel teleop & telemetry bridge" OFF)

include_directories(
    ${PROJECT_SOURCE_DIR}/deploy_cpp/include
    ${MUJOCO_DIR}/include
    ${ONNXRUNTIME_DIR}/include
)
link_directories(
    ${MUJOCO_DIR}/lib
    ${ONNXRUNTIME_DIR}/lib
)

add_executable(sim2sim_deploy
    deploy_cpp/src/sim2sim_config.cpp
    deploy_cpp/src/onnx_policy.cpp
    deploy_cpp/src/locomotion_controller.cpp
    deploy_cpp/src/main.cpp
)

target_link_libraries(sim2sim_deploy
    Eigen3::Eigen
    mujoco
    onnxruntime
    yaml-cpp
    glfw
    OpenGL::GL
)

if(ENABLE_ROS2)
    find_package(rclcpp REQUIRED)
    find_package(geometry_msgs REQUIRED)
    target_compile_definitions(sim2sim_deploy PRIVATE USE_ROS2)
    ament_target_dependencies(sim2sim_deploy rclcpp geometry_msgs)
endif()

set_target_properties(sim2sim_deploy PROPERTIES
    INSTALL_RPATH "${MUJOCO_DIR}/lib:${ONNXRUNTIME_DIR}/lib"
    BUILD_WITH_INSTALL_RPATH TRUE
)

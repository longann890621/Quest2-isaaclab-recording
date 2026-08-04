cmake_minimum_required(VERSION 3.8)
project(quest_bridge_pkg)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(quest_bridge_msgs REQUIRED)

# Install Python package
ament_python_install_package(${PROJECT_NAME})

# Install Python scripts
install(PROGRAMS
  scripts/quest_bridge_node
  scripts/quest_auto_cycle_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()

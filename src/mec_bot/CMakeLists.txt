cmake_minimum_required(VERSION 3.8)
project(mec_bot)

find_package(ament_cmake REQUIRED)
find_package(xacro REQUIRED)
find_package(realsense2_description REQUIRED)

# Install folders
install(
  DIRECTORY
    config
    launch
    meshes
    rviz
    urdf
    worlds
  DESTINATION share/${PROJECT_NAME}
)

# Install Python executable
install(
  PROGRAMS
    scripts/mecanum_twist_controller.py
    scripts/mecanum_odometry.py
    scripts/autonomous_search_node.py
    scripts/yolo_car_detector.py
    scripts/car_depth_node.py
    scripts/wall_painter_node.py
    scripts/right_wall_painter.py
    scripts/shape_painter_node.py
    scripts/image_painter_node.py
    scripts/gazebo_wall_painter_node.py
    scripts/gazebo_spray_visualizer_node.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()

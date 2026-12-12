import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("mec_bot")
    nav2_bringup_share = get_package_share_directory("nav2_bringup")

    # Launch Configurations
    use_sim_time = LaunchConfiguration("use_sim_time", default="true")
    map_yaml_file = LaunchConfiguration(
        "map",
        default=os.path.join(pkg_share, "config", "map.yaml")
    )
    params_file = LaunchConfiguration(
        "params_file",
        default=os.path.join(pkg_share, "config", "nav2_params.yaml")
    )
    open_rviz = LaunchConfiguration("open_rviz", default="true")

    # Declare Arguments
    declare_use_sim_time_cmd = DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        description="Use simulation (Gazebo) clock if true"
    )

    declare_map_yaml_cmd = DeclareLaunchArgument(
        "map",
        default_value=os.path.join(pkg_share, "config", "map.yaml"),
        description="Full path to map yaml file to load"
    )

    declare_params_file_cmd = DeclareLaunchArgument(
        "params_file",
        default_value=os.path.join(pkg_share, "config", "nav2_params.yaml"),
        description="Full path to the ROS2 parameters file for Nav2"
    )

    declare_open_rviz_cmd = DeclareLaunchArgument(
        "open_rviz",
        default_value="true",
        description="Whether to launch RViz2"
    )

    # 1. Nav2 Bringup Launch
    nav2_bringup_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(nav2_bringup_share, "launch", "bringup_launch.py")
        ),
        launch_arguments={
            "map": map_yaml_file,
            "params_file": params_file,
            "use_sim_time": use_sim_time,
            "autostart": "true",
        }.items()
    )

    # 2. RViz2 Node
    rviz_config_file = os.path.join(nav2_bringup_share, "rviz", "nav2_default_view.rviz")
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config_file],
        parameters=[{"use_sim_time": use_sim_time}],
        condition=IfCondition(open_rviz)
    )

    return LaunchDescription([
        declare_use_sim_time_cmd,
        declare_map_yaml_cmd,
        declare_params_file_cmd,
        declare_open_rviz_cmd,
        nav2_bringup_launch,
        rviz_node,
    ])

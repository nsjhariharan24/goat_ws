import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("mec_bot")

    use_sim_time = LaunchConfiguration("use_sim_time", default="true")
    open_rviz = LaunchConfiguration("open_rviz", default="true")
    slam_params_file = LaunchConfiguration(
        "slam_params_file",
        default=os.path.join(pkg_share, "config", "slam_params.yaml")
    )

    declare_use_sim_time_cmd = DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        description="Use simulation (Gazebo) clock if true"
    )

    declare_open_rviz_cmd = DeclareLaunchArgument(
        "open_rviz",
        default_value="true",
        description="Whether to open RViz2 automatically"
    )

    declare_slam_params_file_cmd = DeclareLaunchArgument(
        "slam_params_file",
        default_value=os.path.join(pkg_share, "config", "slam_params.yaml"),
        description="Full path to the ROS2 parameters file for slam_toolbox"
    )

    # SLAM Toolbox Node (2D Online Async SLAM)
    slam_toolbox_node = Node(
        package="slam_toolbox",
        executable="async_slam_toolbox_node",
        name="slam_toolbox",
        output="screen",
        parameters=[
            slam_params_file,
            {"use_sim_time": use_sim_time}
        ]
    )

    # RViz2 Node
    rviz_config_file = os.path.join(pkg_share, "config", "mec_bot.rviz")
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
        declare_open_rviz_cmd,
        declare_slam_params_file_cmd,
        slam_toolbox_node,
        rviz_node,
    ])

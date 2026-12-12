import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("mec_bot")
    ros_gz_pkg = get_package_share_directory("ros_gz_sim")

    # Launch configuration for real RPLIDAR hardware vs simulation bridge
    use_sllidar = LaunchConfiguration("use_sllidar", default="false")

    declare_use_sllidar = DeclareLaunchArgument(
        "use_sllidar",
        default_value="false",
        description="Whether to run sllidar_ros2 node for real RPLIDAR hardware"
    )

    # Set up Gazebo resource path to find meshes/models
    resource_paths = [os.path.dirname(pkg_share)]

    if "IGN_GAZEBO_RESOURCE_PATH" in os.environ:
        resource_paths.append(os.environ["IGN_GAZEBO_RESOURCE_PATH"])
    if "GZ_SIM_RESOURCE_PATH" in os.environ:
        resource_paths.append(os.environ["GZ_SIM_RESOURCE_PATH"])

    gz_resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=":".join(resource_paths)
    )

    ign_resource_path = SetEnvironmentVariable(
        name="IGN_GAZEBO_RESOURCE_PATH",
        value=":".join(resource_paths)
    )

    # Process URDF file
    urdf_file = os.path.join(pkg_share, "urdf", "mec_bot_optimized.urdf.xacro")
    robot_desc = xacro.process_file(urdf_file).toxml()

    # 1. Gazebo Sim
    world_file = os.path.join(pkg_share, "worlds", "wall_world.sdf")

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_pkg, "launch", "gz_sim.launch.py")
        ),
        launch_arguments={
            "gz_args": f"-r {world_file}"
        }.items()
    )

    # 2. Clock Bridge
    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="clock_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        ],
        parameters=[{"use_sim_time": True}],
        output="screen"
    )

    # 3. Robot State Publisher
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[{
            "robot_description": robot_desc,
            "use_sim_time": True,
        }]
    )

    # 4. Spawn Robot in Gazebo
    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        name="spawn_mec_bot",
        output="screen",
        arguments=[
            "-name", "mec_bot",
            "-topic", "robot_description",
            "-x", "0.0",
            "-y", "0.0",
            "-z", "0.15",
        ]
    )

    # Controller Spawner (Joint State Broadcaster & Forward Velocity Controller)
    controller_params_file = os.path.join(pkg_share, "config", "mecanum_controller.yaml")

    jsb_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager",
            "/controller_manager",
            "--param-file",
            controller_params_file,
        ],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )

    fvc_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "forward_velocity_controller",
            "--controller-manager",
            "/controller_manager",
            "--param-file",
            controller_params_file,
        ],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )

    # Mecanum Twist Controller
    mecanum_twist_controller = Node(
        package="mec_bot",
        executable="mecanum_twist_controller.py",
        name="mecanum_twist_controller",
        output="screen",
        parameters=[{"use_sim_time": True}],
    )

    load_jsb = RegisterEventHandler(
        OnProcessExit(
            target_action=spawn_robot,
            on_exit=[
                TimerAction(
                    period=5.0,
                    actions=[jsb_spawner]
                )
            ],
        )
    )

    load_fvc = RegisterEventHandler(
        OnProcessExit(
            target_action=jsb_spawner,
            on_exit=[
                fvc_spawner
            ],
        )
    )

    start_twist_controller = RegisterEventHandler(
        OnProcessExit(
            target_action=fvc_spawner,
            on_exit=[
                TimerAction(
                    period=1.0,
                    actions=[mecanum_twist_controller]
                )
            ],
        )
    )

    # 2D RPLIDAR Scan & Odom Bridge
    lidar_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="lidar_bridge",
        arguments=[
            "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        ],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )

    # sllidar_ros2 Node for Real RPLIDAR Hardware
    sllidar_node = Node(
        package="sllidar_ros2",
        executable="sllidar_node",
        name="sllidar_node",
        parameters=[{
            "channel_type": "serial",
            "serial_port": "/dev/ttyUSB0",
            "serial_baudrate": 115200,
            "frame_id": "laser_frame",
            "inverted": False,
            "angle_compensate": True,
        }],
        condition=IfCondition(use_sllidar),
        output="screen",
    )

    imu_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="imu_bridge",
        arguments=[
            "/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
        ],
        parameters=[{"use_sim_time": True}],
        output="screen",
    )
    ekf_node = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_filter_node",
        output="screen",
        parameters=[
            os.path.join(pkg_share, "config", "ekf.yaml"),
            {"use_sim_time": True},
        ],
    )
    navigation_launch = IncludeLaunchDescription(
    PythonLaunchDescriptionSource(
        os.path.join(
            get_package_share_directory('mec_bot'),
            'launch',
            'navigation.launch.py'
        )
    )
    )

    return LaunchDescription([
        declare_use_sllidar,
        gz_resource_path,
        ign_resource_path,

        gazebo,
        clock_bridge,
        lidar_bridge,
        sllidar_node,
        imu_bridge,
        ekf_node,
        robot_state_publisher,
        spawn_robot,
        load_jsb,
        load_fvc,
        start_twist_controller,
        navigation_launch,
    ])


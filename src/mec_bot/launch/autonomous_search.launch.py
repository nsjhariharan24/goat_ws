import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():

    # Packages
    pkg_mec_bot = get_package_share_directory('mec_bot')
    pkg_nav2_bringup = get_package_share_directory('nav2_bringup')

    # Launch configurations
    use_sim_time = LaunchConfiguration('use_sim_time')
    localization = LaunchConfiguration('localization')
    waypoint_mode = LaunchConfiguration('waypoint_mode')
    num_waypoints = LaunchConfiguration('num_waypoints')
    min_waypoint_distance = LaunchConfiguration('min_waypoint_distance')
    safety_margin = LaunchConfiguration('safety_margin')
    waypoint_spacing = LaunchConfiguration('waypoint_spacing')
    approach_distance = LaunchConfiguration('approach_distance')
    autostart = LaunchConfiguration('autostart')
    use_rviz = LaunchConfiguration('rviz')

    target_object_id = LaunchConfiguration('target_object_id')
    permanent_car_frame = LaunchConfiguration('permanent_car_frame')

    nav2_params_file = os.path.join(
        pkg_mec_bot,
        'config',
        'nav2_params.yaml'
    )

    rviz_config_file = os.path.join(
        pkg_mec_bot,
        'config',
        'mec_bot.rviz'
    )

    # Find-Object paths
    config_find_object = os.path.join(
        pkg_mec_bot,
        'config',
        'find_object.ini'
    )

    data_find_object = os.path.join(
        pkg_mec_bot,
        'data',
        'painting_objects'
    )

    # RTAB-Map parameters
    parameters = {
        'frame_id': 'base_footprint',
        'use_sim_time': use_sim_time,
        'subscribe_depth': True,
        'use_action_for_goal': True,
        'Reg/Force3DoF': 'false',
        'Grid/RayTracing': 'true',
        'Grid/3D': 'false',
        'Grid/RangeMax': '4.0',
        'Grid/NormalsSegmentation': 'true',
        'Grid/MaxGroundAngle': '1.4',
        'Grid/MaxGroundHeight': '0.1',
        'Grid/MaxObstacleHeight': '1.5',
        'Optimizer/GravitySigma': '0'
    }

    remappings = [
        ('rgb/image', '/camera/image'),
        ('rgb/camera_info', '/camera/camera_info'),
        ('depth/image', '/camera/depth_image')
    ]

    return LaunchDescription([

        # Launch Arguments
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true'
        ),

        DeclareLaunchArgument(
            'localization',
            default_value='true',
            description='Use existing RTAB-Map database for localization'
        ),

        DeclareLaunchArgument(
            'autostart',
            default_value='true',
            description='Automatically start Nav2 lifecycle nodes'
        ),

        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Open RViz visualization'
        ),

        DeclareLaunchArgument(
            'waypoint_mode',
            default_value='random',
            description='Waypoint generation mode: random or grid'
        ),

        DeclareLaunchArgument(
            'num_waypoints',
            default_value='10',
            description='Number of random waypoints to generate in random mode'
        ),

        DeclareLaunchArgument(
            'min_waypoint_distance',
            default_value='1.0',
            description='Minimum spacing between generated random waypoints (meters)'
        ),

        DeclareLaunchArgument(
            'safety_margin',
            default_value='0.45',
            description='Clearance distance from obstacles for waypoints (meters)'
        ),

        DeclareLaunchArgument(
            'waypoint_spacing',
            default_value='1.5',
            description='Distance between generated grid search waypoints (meters)'
        ),

        DeclareLaunchArgument(
            'approach_distance',
            default_value='0.6',
            description='Stand-off distance when approaching detected object (meters)'
        ),

        DeclareLaunchArgument(
            'target_object_id',
            default_value='-1',
            description='Target object ID to detect (-1 for any detected object)'
        ),

        DeclareLaunchArgument(
            'permanent_car_frame',
            default_value='target_car',
            description='Frame ID for permanent static TF published on detected car'
        ),

        # RTAB-Map Localization
        Node(
            package='rtabmap_slam',
            executable='rtabmap',
            name='rtabmap',
            output='screen',
            parameters=[
                parameters,
                {
                    'Mem/IncrementalMemory': 'False',
                    'Mem/InitWMWithAllNodes': 'True'
                }
            ],
            remappings=remappings
        ),

        # Depth → PointCloud
        Node(
            package='rtabmap_util',
            executable='point_cloud_xyz',
            name='point_cloud_xyz',
            output='screen',
            parameters=[
                {
                    'decimation': 2,
                    'max_depth': 4.0,
                    'voxel_size': 0.05,
                    'use_sim_time': use_sim_time
                }
            ],
            remappings=[
                ('depth/image', '/camera/depth_image'),
                ('depth/camera_info', '/camera/camera_info'),
                ('cloud', '/camera/cloud')
            ]
        ),

        # Obstacle Detection
        Node(
            package='rtabmap_util',
            executable='obstacles_detection',
            name='obstacles_detection',
            output='screen',
            parameters=[parameters],
            remappings=[
                ('cloud', '/camera/cloud'),
                ('obstacles', '/camera/obstacles'),
                ('ground', '/camera/ground')
            ]
        ),

        # Find-Object 2D
        Node(
            package='find_object_2d',
            executable='find_object_2d',
            name='find_object_2d',
            output='screen',
            parameters=[
                {
                    'gui': True,
                    'subscribe_depth': True,
                    'use_sim_time': use_sim_time,
                    'settings_path': config_find_object,
                    'objects_path': data_find_object
                }
            ],
            remappings=[
                ('rgb/image_rect_color', '/camera/image'),
                ('depth_registered/image_raw', '/camera/depth_image'),
                ('depth_registered/camera_info', '/camera/camera_info')
            ]
        ),

        # Nav2 Bringup with autostart enabled
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(
                    pkg_nav2_bringup,
                    'launch',
                    'navigation_launch.py'
                )
            ),
            launch_arguments={
                'use_sim_time': use_sim_time,
                'autostart': autostart,
                'params_file': nav2_params_file
            }.items()
        ),

        # RViz2 Visualization Node
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config_file],
            parameters=[{'use_sim_time': use_sim_time}],
            condition=IfCondition(use_rviz)
        ),

        # Autonomous Search & Approach Node
        Node(
            package='mec_bot',
            executable='autonomous_search_node.py',
            name='autonomous_search_node',
            output='screen',
            parameters=[
                {
                    'use_sim_time': use_sim_time,
                    'waypoint_mode': waypoint_mode,
                    'num_waypoints': num_waypoints,
                    'min_waypoint_distance_m': min_waypoint_distance,
                    'safety_margin_m': safety_margin,
                    'waypoint_spacing_m': waypoint_spacing,
                    'approach_distance_m': approach_distance,
                    'target_object_id': target_object_id,
                    'permanent_car_frame': permanent_car_frame,
                    'robot_base_frame': 'base_footprint',
                    'map_frame': 'map'
                }
            ]
        )

    ])

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    teleop_node = Node(
        package="teleop_twist_keyboard",
        executable="teleop_twist_keyboard",
        name="teleop_twist_keyboard",
        output="screen",
        prefix="x-terminal-emulator -e",
        remappings=[
            ("/cmd_vel", "/mecanum_controller/reference_unstamped")
        ]
    )

    return LaunchDescription([
        teleop_node
    ])

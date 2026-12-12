#!/usr/bin/env python3

"""Control the wrist-mounted paint particle emitter in Gazebo Sim 6."""

import shutil
import subprocess

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool


class GazeboSprayVisualizer(Node):

    def __init__(self):
        super().__init__('gazebo_spray_visualizer')

        # Parameters
        self.declare_parameter(
            'emitter_topic',
            '/model/mobile_manipulator/link/wrist_link/'
            'particle_emitter/paint_spray_cyan/cmd'
        )
        self.declare_parameter('rate', 2200.0)

        self.topic = str(self.get_parameter('emitter_topic').value)
        self.rate = float(self.get_parameter('rate').value)

        # Gazebo Sim 6 / Fortress uses Ignition Transport.
        self.cli = shutil.which('ign')
        self.msg_type = 'ignition.msgs.ParticleEmitter'

        # None means the initial OFF command has not been confirmed.
        self.enabled = None

        self.create_subscription(
            Bool,
            '/paint_ejection',
            self._cb,
            10
        )

        if self.cli is None:
            self.get_logger().error(
                "'ign' CLI not found. Source your Gazebo environment."
            )
            return

        self.get_logger().info(
            f'Gazebo spray controller ready. '
            f'Topic: {self.topic}'
        )

        # Initially stop spraying.
        if self._send(False):
            self.enabled = False

    def _payload(self, enabled):
        """Build the Ignition ParticleEmitter message."""
        return (
            f'emitting: {{data: {str(enabled).lower()}}}, '
            f'rate: {{data: {self.rate}}}, '
            'color_start: {r: 0.0, g: 1.0, b: 1.0, a: 1.0}, '
            'color_end: {r: 0.0, g: 1.0, b: 1.0, a: 0.15}'
        )

    def _send(self, enabled):
        """Send an ON/OFF command to the Gazebo particle emitter."""

        if not self.cli:
            return False

        command = [
            self.cli,
            'topic',
            '-t', self.topic,
            '-m', self.msg_type,
            '-p', self._payload(enabled)
        ]

        try:
            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=3.0,
                check=False
            )

            if result.returncode != 0:
                self.get_logger().error(
                    f'Gazebo particle command failed: '
                    f'{result.stderr.strip()[:300]}'
                )
                return False

            return True

        except subprocess.TimeoutExpired:
            self.get_logger().error(
                'Timed out while sending the Gazebo particle command.'
            )
            return False

        except Exception as exc:
            self.get_logger().error(
                f'Could not control the spray emitter: {exc}'
            )
            return False

    def _cb(self, msg):
        state = bool(msg.data)

        # Avoid repeatedly sending the same command.
        if state == self.enabled:
            return

        if self._send(state):
            self.enabled = state

            if state:
                self.get_logger().info('CYAN SPRAY ON')
            else:
                self.get_logger().info('SPRAY OFF')

    def destroy_node(self):
        # Stop emission when this ROS node shuts down.
        if self.cli:
            self._send(False)

        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)

    node = GazeboSprayVisualizer()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

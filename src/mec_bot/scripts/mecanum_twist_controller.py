#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64MultiArray
import numpy as np

class MecanumTwistController(Node):
    def __init__(self):
        super().__init__('mecanum_twist_controller')
        self.R   = 0.04
        self.lx  = 0.1249
        self.ly  = 0.1425
        self.C   = self.lx + self.ly
        self.max_vel = 15.0

        self.pub = self.create_publisher(
            Float64MultiArray,
            '/forward_velocity_controller/commands', 10)

        self.sub = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_vel_callback, 10)

        self.get_logger().info('MecanumTwistController started')

    def cmd_vel_callback(self, msg):
        vx = msg.linear.x
        vy = msg.linear.y
        wz = msg.angular.z

        # Fixed mecanum kinematics — joint order: FL, FR, RR, RL
        FL = (-vx + vy + self.C * wz) / self.R
        FR = (-vx - vy - self.C * wz) / self.R
        RR = (-vx + vy - self.C * wz) / self.R
        RL = (-vx - vy + self.C * wz) / self.R

        wheels = np.clip([FL, FR, RR, RL], -self.max_vel, self.max_vel)
        self.pub.publish(Float64MultiArray(data=wheels.tolist()))

def main(args=None):
    rclpy.init(args=args)
    node = MecanumTwistController()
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

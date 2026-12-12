#!/usr/bin/env python3

import math

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped

from tf2_ros import TransformBroadcaster


class MecanumOdometry(Node):

    def __init__(self):
        super().__init__('mecanum_odometry')

        # Robot parameters
        self.R = 0.04
        self.lx = 0.1249
        self.ly = 0.1425
        self.C = self.lx + self.ly

        # Robot pose
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

        self.last_time = self.get_clock().now()

        self.odom_pub = self.create_publisher(
            Odometry,
            '/odom',
            10)

        self.tf_broadcaster = TransformBroadcaster(self)

        self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_callback,
            10)

        self.get_logger().info("Mecanum odometry started.")

    def joint_callback(self, msg):

        try:
            idx_fl = msg.name.index("FL_wheel_joint")
            idx_fr = msg.name.index("FR_wheel_joint")
            idx_rr = msg.name.index("RR_wheel_joint")
            idx_rl = msg.name.index("RL_wheel_joint")
        except ValueError:
            return

        FL = msg.velocity[idx_fl]
        FR = msg.velocity[idx_fr]
        RR = msg.velocity[idx_rr]
        RL = msg.velocity[idx_rl]

        # Forward mecanum kinematics
        vx = -(self.R / 4.0) * (FL + FR + RR + RL)
        vy = (self.R / 4.0) * (FL - FR + RR - RL)
        wz = (self.R / (4.0 * self.C)) * (FL - FR - RR + RL)

        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds * 1e-9
        self.last_time = now

        # Integrate pose
        dx = (vx * math.cos(self.theta) - vy * math.sin(self.theta)) * dt
        dy = (vx * math.sin(self.theta) + vy * math.cos(self.theta)) * dt

        self.x += dx
        self.y += dy
        self.theta += wz * dt

        qz = math.sin(self.theta / 2.0)
        qw = math.cos(self.theta / 2.0)

        # Publish TF (handled by EKF node)
        # self.tf_broadcaster.sendTransform(t)

        # Publish Odometry
        odom = Odometry()

        odom.header.stamp = now.to_msg()
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_footprint"

        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.position.z = 0.0

        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw

        odom.twist.twist.linear.x = vx
        odom.twist.twist.linear.y = vy
        odom.twist.twist.angular.z = wz

        self.odom_pub.publish(odom)


def main(args=None):
    rclpy.init(args=args)

    node = MecanumOdometry()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""
Step-by-Step Right Wall LIDAR Detection & Smooth Strafe Spraying Node.

Steps:
1. Detect Right Wall using 2D RPLIDAR (/scan), compute wall distance and length.
2. Navigate to Left Corner of Right Wall (0.4m standoff) facing the wall face-to-face (yaw = 0.0).
3. Set arm to spray pose.
4. Smoothly strafe sideways from Left End to Right End at controlled slow speed (vy = 0.08 m/s).
"""

import math
import sys
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from nav2_msgs.action import NavigateToPose
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


def euler_to_quaternion(roll, pitch, yaw):
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    return qx, qy, qz, qw


def quaternion_to_yaw(qx, qy, qz, qw):
    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


class RightWallPainterNode(Node):
    def __init__(self):
        super().__init__("right_wall_painter")

        # Action Client for Nav2 Navigation
        self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")

        # Publisher for Mecanum Cmd Vel (Twist)
        self.cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        # Publisher for Robotic Arm Trajectory
        self.arm_pub = self.create_publisher(
            JointTrajectory, "/arm_controller/joint_trajectory", 10
        )

        # Subscriber for 2D LIDAR Scan
        self.scan_sub = self.create_subscription(
            LaserScan, "/scan", self.scan_callback, 10
        )

        # Subscriber for Odometry
        self.odom_sub = self.create_subscription(
            Odometry, "/odom", self.odom_callback, 10
        )

        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0
        self.odom_received = False

        self.latest_scan = None
        self.scan_received = False

        self.STANDOFF_DIST = 0.4  # 0.4m from wall to base_link

    def odom_callback(self, msg: Odometry):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        self.current_yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)
        self.odom_received = True

    def scan_callback(self, msg: LaserScan):
        self.latest_scan = msg
        self.scan_received = True

    # -------------------------------------------------------------
    # STEP 1: LIDAR WALL DETECTION
    # -------------------------------------------------------------
    def detect_right_wall_with_lidar(self):
        """Processes 2D LIDAR scan to detect Right Wall distance and length."""
        self.get_logger().info("==============================================")
        self.get_logger().info("STEP 1: Detecting Right Wall using 2D RPLIDAR")
        self.get_logger().info("==============================================")

        # Wait for LIDAR scan message
        timeout = 10.0
        start_t = time.time()
        while not self.scan_received and (time.time() - start_t) < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)

        if not self.scan_received or self.latest_scan is None:
            self.get_logger().warn("LIDAR scan topic /scan not received. Using default standoff x = 1.60m (0.4m from x = 2.0m wall).")
            return 1.60, 4.0, -1.2, 1.2

        scan = self.latest_scan
        angle_min = scan.angle_min
        angle_inc = scan.angle_increment

        x_pts = []
        y_pts = []

        for i, r in enumerate(scan.ranges):
            if math.isinf(r) or math.isnan(r) or r < scan.range_min or r > scan.range_max:
                continue
            angle = angle_min + i * angle_inc
            # Convert polar to Cartesian relative to robot
            x_rel = r * math.cos(angle)
            y_rel = r * math.sin(angle)

            # Filter points on the right side of robot (facing +x)
            if 0.5 < x_rel < 4.0 and abs(y_rel) < 3.0:
                x_pts.append(x_rel + self.current_x)
                y_pts.append(y_rel + self.current_y)

        if len(x_pts) < 10:
            self.get_logger().warn("Insufficient LIDAR wall points. Defaulting standoff x = 1.60m.")
            return 1.60, 4.0, -1.2, 1.2

        # Right wall X coordinate is average X of right-quadrant points
        detected_wall_x = sum(x_pts) / len(x_pts)
        min_y = min(y_pts)
        max_y = max(y_pts)
        wall_length = max_y - min_y

        self.get_logger().info(f"[LIDAR SUCCESS] Detected Right Wall at x = {detected_wall_x:.2f}m")
        self.get_logger().info(f"[LIDAR SUCCESS] Wall Y-Span = [{min_y:.2f}m to {max_y:.2f}m] | Length = {wall_length:.2f}m")

        # Standoff position (0.4m in front of wall)
        standoff_x = detected_wall_x - self.STANDOFF_DIST

        # Waypoints: Left end (y = -1.2m or min_y + 0.4m) to Right end (y = +1.2m or max_y - 0.4m)
        start_y = max(-1.3, min_y + 0.4)
        end_y = min(1.3, max_y - 0.4)

        return standoff_x, wall_length, start_y, end_y

    # -------------------------------------------------------------
    # ARM SPRAY POSE
    # -------------------------------------------------------------
    def set_arm_spray_pose(self):
        """Positions robotic arm facing the wall for spray painting."""
        self.get_logger().info("Configuring Robotic Arm End-Effector to Spray Pose...")
        traj = JointTrajectory()
        traj.joint_names = ["base_joint", "shoulder_joint", "elbow_joint", "wrist_joint"]

        point = JointTrajectoryPoint()
        point.positions = [0.0, 0.4, -0.6, 0.2]  # Arm angled forward facing wall
        point.time_from_start.sec = 2
        traj.points.append(point)

        for _ in range(5):
            self.arm_pub.publish(traj)
            time.sleep(0.1)

    # -------------------------------------------------------------
    # STEP 2: MOVE TO LEFT CORNER FACING WALL FACE-TO-FACE
    # -------------------------------------------------------------
    def navigate_to_left_corner(self, standoff_x, start_y):
        """Navigates to Left Corner of Right Wall (0.4m standoff, facing yaw = 0.0)."""
        self.get_logger().info("==============================================")
        self.get_logger().info("STEP 2: Moving to Left Corner of Right Wall")
        self.get_logger().info(f"Target: x = {standoff_x:.2f}m, y = {start_y:.2f}m, yaw = 0.0° (face-to-face)")
        self.get_logger().info("==============================================")

        if not self.nav_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("Nav2 Action Server not available!")
            return False

        qx, qy, qz, qw = euler_to_quaternion(0.0, 0.0, 0.0)  # yaw = 0.0 (facing +x Right Wall)

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = "map"
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = float(standoff_x)
        goal_msg.pose.pose.position.y = float(start_y)
        goal_msg.pose.pose.position.z = 0.0
        goal_msg.pose.pose.orientation.x = float(qx)
        goal_msg.pose.pose.orientation.y = float(qy)
        goal_msg.pose.pose.orientation.z = float(qz)
        goal_msg.pose.pose.orientation.w = float(qw)

        send_goal_future = self.nav_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, send_goal_future)

        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            self.get_logger().error("Nav2 rejected Left Corner goal!")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)

        status = result_future.result().status
        if status == 4:  # SUCCEEDED
            self.get_logger().info(f"[ARRIVED] Reached Left Corner at x={standoff_x:.2f}m, y={start_y:.2f}m facing wall face-to-face!")
            return True
        else:
            self.get_logger().warn(f"Navigation to Left Corner finished with status: {status}")
            return False

    # -------------------------------------------------------------
    # STEP 3: CONTROLLED LINEAR SIDEWAYS STRAFING TO RIGHT END
    # -------------------------------------------------------------
    def strafe_left_to_right(self, standoff_x, end_y):
        """Performs smooth, controlled Mecanum sideways strafing from left end to right end."""
        self.get_logger().info("==============================================")
        self.get_logger().info("STEP 3: Strafing Linearly from Left End to Right End")
        self.get_logger().info(f"Strafing along y = {self.current_y:.2f}m -> {end_y:.2f}m at standoff x = {standoff_x:.2f}m")
        self.get_logger().info("==============================================")

        rate = self.create_rate(20)  # 20Hz control loop
        target_vy = 0.08  # Controlled, gentle sideways speed = 0.08 m/s (NOT crazy fast)

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)

            # Check if reached right end (end_y)
            if self.current_y >= end_y:
                self.get_logger().info(f"[STRAFE COMPLETE] Reached Right End at y = {self.current_y:.2f}m!")
                break

            cmd = Twist()
            # 1. Sideways strafing velocity (linear.y > 0 moves left relative to body = +y in world when facing +x)
            cmd.linear.y = target_vy

            # 2. Gentle standoff distance correction (keep exact 0.4m standoff from wall)
            x_err = standoff_x - self.current_x
            cmd.linear.x = max(-0.04, min(0.04, 0.5 * x_err))  # Capped at +-0.04 m/s

            # 3. Gentle yaw orientation correction (keep facing face-to-face with wall yaw = 0.0)
            yaw_err = 0.0 - self.current_yaw
            yaw_err = math.atan2(math.sin(yaw_err), math.cos(yaw_err))
            cmd.angular.z = max(-0.05, min(0.05, 0.5 * yaw_err))  # Capped at +-0.05 rad/s

            self.cmd_vel_pub.publish(cmd)
            rate.sleep()

        # Stop robot cleanly
        stop_cmd = Twist()
        for _ in range(5):
            self.cmd_vel_pub.publish(stop_cmd)
            time.sleep(0.05)

    def run(self):
        """Executes the step-by-step Right Wall painting operation."""
        time.sleep(1.0)

        # Step 1: Detect Right Wall with LIDAR
        standoff_x, wall_len, start_y, end_y = self.detect_right_wall_with_lidar()

        # Step 2: Navigate to Left Corner of Right Wall
        nav_ok = self.navigate_to_left_corner(standoff_x, start_y)
        if not nav_ok:
            self.get_logger().error("Aborting: Could not reach Left Corner.")
            return

        # Position Arm for Spraying
        self.set_arm_spray_pose()
        time.sleep(1.0)

        # Step 3: Strafe Linearly from Left End to Right End
        self.strafe_left_to_right(standoff_x, end_y)

        self.get_logger().info("=====================================================")
        self.get_logger().info(" RIGHT WALL SPRAY-PAINTING COMPLETED SUCCESSFULLY! ")
        self.get_logger().info("=====================================================")


def main(args=None):
    rclpy.init(args=args)
    node = RightWallPainterNode()
    try:
        node.run()
    except KeyboardInterrupt:
        node.get_logger().info("Operation cancelled by user.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

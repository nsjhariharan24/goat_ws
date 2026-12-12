#!/usr/bin/env python3
"""
Autonomous Wall Spray-Painting Node for Mecanum Mobile Manipulator.

4 Inner Corner Waypoints (0.4m standoff from intersecting room walls):
- Corner C_BL (Bottom-Left)  : (-1.60, -1.60)
- Corner C_BR (Bottom-Right) : ( 1.60, -1.60)
- Corner C_TL (Top-Left)     : (-1.60,  1.60)
- Corner C_TR (Top-Right)    : ( 1.60,  1.60)

Flow:
1. User selects target wall (front, back, left, right).
2. Robot navigates autonomously (via Nav2) to the Left Corner Waypoint of the chosen wall (facing wall).
3. Robotic arm moves to spray-painting pose.
4. Robot performs a linear MECANUM SIDEWAYS STRAFING traversal along the wall to the Right Corner Waypoint.
"""

import argparse
import math
import sys
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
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


class WallPainterNode(Node):
    def __init__(self, selected_wall=None):
        super().__init__("wall_painter_node")

        # Action Client for Nav2 Navigation
        self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")

        # Publisher for Mecanum Cmd Vel (Twist)
        self.cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        # Publisher for Robotic Arm Trajectory
        self.arm_pub = self.create_publisher(
            JointTrajectory, "/arm_controller/joint_trajectory", 10
        )

        # Subscriber for Odometry (to track strafing execution)
        self.odom_sub = self.create_subscription(
            Odometry, "/odom", self.odom_callback, 10
        )

        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0
        self.odom_received = False

        self.selected_wall = selected_wall

        # Room bounds (inner wall faces at +-2.0m, standoff = 0.4m -> inner corner waypoints at +-1.6m)
        self.STANDOFF_DIST = 0.4
        self.ROOM_HALF_SIZE = 2.0
        self.CORNER_OFFSET = self.ROOM_HALF_SIZE - self.STANDOFF_DIST  # 1.60m

        # 4 Inner Corner Waypoints
        self.CORNER_WAYPOINTS = {
            "C_BL": (-self.CORNER_OFFSET, -self.CORNER_OFFSET),  # (-1.60, -1.60)
            "C_BR": ( self.CORNER_OFFSET, -self.CORNER_OFFSET),  # ( 1.60, -1.60)
            "C_TL": (-self.CORNER_OFFSET,  self.CORNER_OFFSET),  # (-1.60,  1.60)
            "C_TR": ( self.CORNER_OFFSET,  self.CORNER_OFFSET),  # ( 1.60,  1.60)
        }

        # Configuration mapping for each wall
        self.WALL_CONFIGS = {
            "front": {
                "desc": "Front Wall (y = -2.0m)",
                "start_corner": self.CORNER_WAYPOINTS["C_BL"],  # Left Waypoint (-1.60, -1.60)
                "end_corner":   self.CORNER_WAYPOINTS["C_BR"],  # Right Waypoint ( 1.60, -1.60)
                "yaw": -math.pi / 2,  # -90 deg (facing front wall -y)
                "type": "horizontal",
                "strafe_dir": 1.0,  # vy > 0 strafes right in world (+x)
                "standoff_val": -1.60,
            },
            "back": {
                "desc": "Back Wall (y = +2.0m)",
                "start_corner": self.CORNER_WAYPOINTS["C_TL"],  # Left Waypoint (-1.60, 1.60)
                "end_corner":   self.CORNER_WAYPOINTS["C_TR"],  # Right Waypoint ( 1.60, 1.60)
                "yaw": math.pi / 2,  # +90 deg (facing back wall +y)
                "type": "horizontal",
                "strafe_dir": -1.0,  # vy < 0 strafes right in world (+x)
                "standoff_val": 1.60,
            },
            "left": {
                "desc": "Left Wall (x = -2.0m)",
                "start_corner": self.CORNER_WAYPOINTS["C_BL"],  # Left Waypoint (-1.60, -1.60)
                "end_corner":   self.CORNER_WAYPOINTS["C_TL"],  # Right Waypoint (-1.60, 1.60)
                "yaw": math.pi,  # 180 deg (facing left wall -x)
                "type": "vertical",
                "strafe_dir": -1.0,  # vy < 0 strafes up in world (+y)
                "standoff_val": -1.60,
            },
            "right": {
                "desc": "Right Wall (x = +2.0m)",
                "start_corner": self.CORNER_WAYPOINTS["C_BR"],  # Left Waypoint (1.60, -1.60)
                "end_corner":   self.CORNER_WAYPOINTS["C_TR"],  # Right Waypoint (1.60, 1.60)
                "yaw": 0.0,  # 0 deg (facing right wall +x)
                "type": "vertical",
                "strafe_dir": 1.0,  # vy > 0 strafes up in world (+y)
                "standoff_val": 1.60,
            },
        }

    def odom_callback(self, msg: Odometry):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        self.current_yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)
        self.odom_received = True

    def set_arm_spray_pose(self):
        """Commands robotic arm joints to spray-painting pose facing wall."""
        self.get_logger().info("Configuring Robotic Arm to Spray-Painting Pose...")
        traj = JointTrajectory()
        traj.joint_names = ["base_joint", "shoulder_joint", "elbow_joint", "wrist_joint"]

        point = JointTrajectoryPoint()
        point.positions = [0.0, 0.4, -0.6, 0.2]  # Arm angled forward towards wall
        point.time_from_start.sec = 2
        traj.points.append(point)

        for _ in range(5):
            self.arm_pub.publish(traj)
            time.sleep(0.1)

    def navigate_to_corner_waypoint(self, x, y, yaw, label="Start Corner"):
        """Navigates to a specific corner waypoint facing the wall using Nav2."""
        self.get_logger().info(f"Navigating to {label} Waypoint (x={x:.2f}, y={y:.2f}, yaw={math.degrees(yaw):.1f}°)...")

        if not self.nav_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("Nav2 Action Server not available!")
            return False

        qx, qy, qz, qw = euler_to_quaternion(0.0, 0.0, yaw)

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = "map"
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = float(x)
        goal_msg.pose.pose.position.y = float(y)
        goal_msg.pose.pose.position.z = 0.0
        goal_msg.pose.pose.orientation.x = float(qx)
        goal_msg.pose.pose.orientation.y = float(qy)
        goal_msg.pose.pose.orientation.z = float(qz)
        goal_msg.pose.pose.orientation.w = float(qw)

        send_goal_future = self.nav_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, send_goal_future)

        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            self.get_logger().error(f"Nav2 rejected {label} goal!")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)

        status = result_future.result().status
        if status == 4:  # SUCCEEDED
            self.get_logger().info(f"Arrived at {label} (x={x:.2f}, y={y:.2f})!")
            return True
        else:
            self.get_logger().warn(f"Navigation to {label} finished with status code: {status}")
            return False

    def strafe_to_end_corner(self, wall_key):
        """Performs closed-loop linear Mecanum sideways strafing to the Right Corner Waypoint."""
        cfg = self.WALL_CONFIGS[wall_key]
        end_x, end_y = cfg["end_corner"]
        target_yaw = cfg["yaw"]
        strafe_dir = cfg["strafe_dir"]
        is_horizontal = (cfg["type"] == "horizontal")
        standoff_val = cfg["standoff_val"]

        self.get_logger().info(f"Starting MECANUM SIDEWAYS STRAFING to End Waypoint (x={end_x:.2f}, y={end_y:.2f})...")

        rate = self.create_rate(20)  # 20Hz control loop
        speed = 0.15  # 0.15 m/s linear strafe speed

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)

            # Compute remaining distance to end corner
            if is_horizontal:
                dist_remaining = end_x - self.current_x
            else:
                dist_remaining = end_y - self.current_y

            # Check arrival condition
            if dist_remaining <= 0.05:
                self.get_logger().info("End Waypoint reached! Stopping strafe.")
                break

            cmd = Twist()
            # Constant sideways strafing velocity
            cmd.linear.y = speed * strafe_dir

            # Heading correction (yaw PID)
            yaw_err = target_yaw - self.current_yaw
            yaw_err = math.atan2(math.sin(yaw_err), math.cos(yaw_err))
            cmd.angular.z = 1.0 * yaw_err

            # Standoff distance correction (perpendicular forward/backward alignment at 0.4m from wall)
            if wall_key == "front":
                dist_err = standoff_val - self.current_y
                cmd.linear.x = -1.0 * dist_err
            elif wall_key == "back":
                dist_err = standoff_val - self.current_y
                cmd.linear.x = 1.0 * dist_err
            elif wall_key == "left":
                dist_err = standoff_val - self.current_x
                cmd.linear.x = -1.0 * dist_err
            elif wall_key == "right":
                dist_err = standoff_val - self.current_x
                cmd.linear.x = 1.0 * dist_err

            self.cmd_vel_pub.publish(cmd)
            rate.sleep()

        # Stop robot completely upon reaching end corner
        stop_cmd = Twist()
        for _ in range(5):
            self.cmd_vel_pub.publish(stop_cmd)
            time.sleep(0.05)

    def run_painting_operation(self):
        """Main execution sequence."""
        if not self.selected_wall or self.selected_wall not in self.WALL_CONFIGS:
            print("\n==============================================")
            print("  4-CORNER WAYPOINT MECANUM WALL PAINTER     ")
            print("==============================================")
            print("4 Inner Corner Waypoints (0.4m from room walls):")
            print("  - C_BL (Bottom-Left)  : (-1.60, -1.60)")
            print("  - C_BR (Bottom-Right) : ( 1.60, -1.60)")
            print("  - C_TL (Top-Left)     : (-1.60,  1.60)")
            print("  - C_TR (Top-Right)    : ( 1.60,  1.60)")
            print("----------------------------------------------")
            print("Select wall to spray paint:")
            print("  1. front  (Start: C_BL (-1.60, -1.60) -> Strafe: C_BR (1.60, -1.60))")
            print("  2. back   (Start: C_TL (-1.60,  1.60) -> Strafe: C_TR (1.60,  1.60))")
            print("  3. left   (Start: C_BL (-1.60, -1.60) -> Strafe: C_TL (-1.60, 1.60))")
            print("  4. right  (Start: C_BR ( 1.60, -1.60) -> Strafe: C_TR (1.60, 1.60))")
            choice = input("Enter choice [front/back/left/right]: ").strip().lower()

            mapping = {"1": "front", "2": "back", "3": "left", "4": "right"}
            self.selected_wall = mapping.get(choice, choice)

        if self.selected_wall not in self.WALL_CONFIGS:
            self.get_logger().error(f"Invalid wall choice '{self.selected_wall}'!")
            return

        cfg = self.WALL_CONFIGS[self.selected_wall]
        start_x, start_y = cfg["start_corner"]
        end_x, end_y = cfg["end_corner"]

        self.get_logger().info(f"Target Selected: {cfg['desc']}")
        self.get_logger().info(f"Left Waypoint  = ({start_x:.2f}, {start_y:.2f})")
        self.get_logger().info(f"Right Waypoint = ({end_x:.2f}, {end_y:.2f})")

        # 1. Navigate to Left Corner Waypoint of Selected Wall
        self.get_logger().info(">>> STEP 1/3: Navigating to Left Corner Waypoint facing the wall...")
        nav_ok = self.navigate_to_corner_waypoint(start_x, start_y, cfg["yaw"], label="Left Corner")
        if not nav_ok:
            self.get_logger().error("Aborting operation: Could not reach Left Corner Waypoint.")
            return

        # 2. Position Arm for Spraying
        self.get_logger().info(">>> STEP 2/3: Positioning Arm to Spray Pose...")
        self.set_arm_spray_pose()
        time.sleep(1.0)

        # 3. Perform Mecanum Sideways Strafing Traversal to Right Corner Waypoint
        self.get_logger().info(">>> STEP 3/3: Executing Mecanum Sideways Strafing Movement to Right Corner Waypoint...")
        self.strafe_to_end_corner(self.selected_wall)

        self.get_logger().info("=================================================")
        self.get_logger().info(" 4-CORNER WALL PAINTING STRAFE OPERATION COMPLETED! ")
        self.get_logger().info("=================================================")


def main(args=None):
    rclpy.init(args=args)

    parser = argparse.ArgumentParser(description="4-Corner Waypoint Mecanum Wall Painter Node")
    parser.add_argument("--wall", choices=["front", "back", "left", "right"], help="Wall to spray paint")
    parsed_args, unknown = parser.parse_known_args()

    node = WallPainterNode(selected_wall=parsed_args.wall)
    try:
        node.run_painting_operation()
    except KeyboardInterrupt:
        node.get_logger().info("Operation cancelled by user.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

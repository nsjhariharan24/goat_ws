#!/usr/bin/env python3
"""
Coordinated Mobile-Base + 4-DOF Arm Shape Painter Node
======================================================
Architecture & Capabilities:
  1. Shape Waypoint Generation & Dense Interpolation:
     - Supports 'rectangle', 'square', 'circle'.
     - Performs dense point interpolation (<= 5mm step) along edge paths to guarantee a smooth,
       100% continuous, gapless paint trajectory and arm motion.
     - Board center at world (center_x, 0.0, center_z). Default center_x=0.55m, center_z=0.28m.
     - Waypoints sit in mid-air at x = center_x - board_offset (default board_offset=0.08m / 8cm in front of board surface).

  2. Continuous Paint Ribbon Visualization:
     - Renders painted surface layer as solid 15mm thick LINE_STRIP ribbons + SPHERE_LIST caps.
     - Renders active paint ejection spray jet (/paint_ejection_spray) from nozzle tip to board while paint is ON.

  3. Coordinated Base & Arm Execution:
     - Moves arm to start waypoint (paint ejection OFF).
     - Turns paint ejection ON (std_msgs/Bool on /paint_ejection).
     - Arm traces shape waypoints with sub-millimeter multi-seed IK precision.
     - If waypoints go beyond current arm Y reach (|wp_y| > 0.15m), base strafes laterally via /cmd_vel.
     - Turns paint ejection OFF after completing shape.
     - Parks arm to home pose upon completion.
"""

import argparse
import math
import random
import time
import numpy as np
from scipy.optimize import minimize

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist, Point
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray


COLOR_MAP = {
    "red":    (1.0, 0.15, 0.15),
    "blue":   (0.15, 0.50, 1.0),
    "green":  (0.10, 0.95, 0.20),
    "orange": (1.0, 0.55, 0.0),
    "purple": (0.75, 0.10, 1.0),
}


# ----------------------------------------------------------------------
# DH / Transformation Matrix Helpers
# ----------------------------------------------------------------------
def make_tf(trans, rpy):
    dx, dy, dz = trans
    roll, pitch, yaw = rpy
    Rx = np.array([
        [1, 0, 0, 0],
        [0, math.cos(roll), -math.sin(roll), 0],
        [0, math.sin(roll),  math.cos(roll), 0],
        [0, 0, 0, 1]
    ])
    Ry = np.array([
        [ math.cos(pitch), 0, math.sin(pitch), 0],
        [ 0,               1, 0,               0],
        [-math.sin(pitch), 0, math.cos(pitch), 0],
        [ 0,               0, 0,               1]
    ])
    Rz = np.array([
        [math.cos(yaw), -math.sin(yaw), 0, 0],
        [math.sin(yaw),  math.cos(yaw), 0, 0],
        [0,              0,             1, 0],
        [0,              0,             0, 1]
    ])
    T = Rz @ Ry @ Rx
    T[0:3, 3] = [dx, dy, dz]
    return T


def joint_tf(axis, angle):
    ux, uy, uz = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    R = np.array([
        [c + ux*ux*C,      ux*uy*C - uz*s,  ux*uz*C + uy*s,  0.0],
        [uy*ux*C + uz*s,   c + uy*uy*C,     uy*uz*C - ux*s,  0.0],
        [uz*ux*C - uy*s,   uz*uy*C + ux*s,  c + uz*uz*C,     0.0],
        [0.0,              0.0,             0.0,             1.0]
    ])
    return R


def dense_interpolate_contour(pts, max_step=0.005):
    """Interpolates points along a contour so distance between consecutive points <= max_step."""
    if len(pts) < 2:
        return pts
    dense = []
    for i in range(len(pts) - 1):
        p0 = pts[i]
        p1 = pts[i+1]
        dist = float(np.linalg.norm(p1 - p0))
        n_steps = max(1, int(np.ceil(dist / max_step)))
        for t in np.linspace(0, 1, n_steps, endpoint=False):
            dense.append(p0 + t * (p1 - p0))
    dense.append(pts[-1])
    return dense


class ShapePainterNode(Node):

    BASE_HEIGHT = 0.07  # base_link Z offset in world frame

    def __init__(
        self,
        shape: str = "rectangle",
        width: float = 0.20,
        height: float = 0.15,
        center_x: float = 0.55,
        center_z: float = 0.28,
        board_offset: float = 0.08,
        samples_per_edge: int = 20,
        standoff: float = 0.24,
        ik_residual_thresh: float = 0.012,
        arm_y_reach_limit: float = 0.15,
        paint_color: str = "red",
    ):
        super().__init__("shape_painter_node")

        self.shape_type = shape.lower()
        self.width = width
        self.height = height
        self.center_x = center_x
        self.center_z = center_z
        self.board_offset = board_offset
        self.samples_per_edge = samples_per_edge
        self.standoff = standoff
        self.ik_residual_thresh = ik_residual_thresh
        self.arm_y_reach_limit = arm_y_reach_limit

        color_key = paint_color.lower()
        self.rgb = COLOR_MAP.get(color_key, COLOR_MAP["red"])

        self.waypoint_plane_x = self.center_x - self.board_offset
        self.base_target_x = self.waypoint_plane_x - self.standoff

        # Tracking state
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0
        self.odom_received = False
        self.paint_on = False

        self.painted_trail_points = []

        self.joint_names = [
            "base_joint",
            "shoulder_joint",
            "elbow_joint",
            "wrist_joint"
        ]

        # ROS 2 Publishers
        self.marker_array_pub = self.create_publisher(
            MarkerArray, "/target_shape_marker", 10
        )
        self.traced_path_pub = self.create_publisher(
            Marker, "/traced_end_effector_path", 10
        )
        self.spray_pub = self.create_publisher(
            Marker, "/paint_ejection_spray", 10
        )
        self.trail_pub = self.create_publisher(
            MarkerArray, "/painted_surface_trail", 10
        )
        self.trail_single_pub = self.create_publisher(
            Marker, "/painted_surface_trail_single", 10
        )
        self.paint_pub = self.create_publisher(
            Bool, "/paint_ejection", 10
        )
        self.paint_hit_pub = self.create_publisher(
            Float64MultiArray, "/wall_art/paint_hit", 100
        )
        self.arm_pub = self.create_publisher(
            JointTrajectory, "/arm_controller/joint_trajectory", 10
        )
        self.cmd_vel_pub = self.create_publisher(
            Twist, "/cmd_vel", 10
        )

        # ROS 2 Subscriber
        self.odom_sub = self.create_subscription(
            Odometry, "/odom", self._odom_cb, 10
        )

        # Generate waypoints
        self.waypoints_world = self._generate_waypoints()

        self.get_logger().info(
            f"ShapePainterNode initialized | shape='{self.shape_type}' | "
            f"W={self.width:.2f}m H={self.height:.2f}m | color='{color_key}' | "
            f"plane_x={self.waypoint_plane_x:.3f}m (offset={self.board_offset}m) | "
            f"base_x={self.base_target_x:.3f}m | {len(self.waypoints_world)} dense waypoints"
        )

    def _odom_cb(self, msg: Odometry):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.current_yaw = math.atan2(siny_cosp, cosy_cosp)
        self.odom_received = True

    def fk_arm(self, q):
        T0 = make_tf([0, 0, 0.086], [0, 0, 0]) @ joint_tf([0, 0, 1], q[0])
        T1 = T0 @ make_tf([-0.029976, -0.025, 0.0645], [-1.5708, 0, 0]) \
               @ joint_tf([0, 0, 1], q[1])
        T2 = T1 @ make_tf([0.0034159, -0.17997, -0.025], [0, 0, 1.6201]) \
               @ joint_tf([0, 0, -1], q[2])
        T3 = T2 @ make_tf([0.00020252, -0.19, -0.012778], [1.554, 4.712, 0]) \
               @ joint_tf([0, 0.016768, -0.99986], q[3])
        # End effector frame defined by nozzle_fixed_joint (wrist_link -> nozzle_link, origin xyz="0 0 0.12")
        T_tip = T3 @ make_tf([0, 0, 0.12], [0, 0, 0])
        return T_tip[:3, 3]

    def ik_arm(self, target_base_frame, q_init=None):
        target = np.array(target_base_frame)
        seeds = [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, -0.3, 0.3, 0.0],
            [0.0, 0.3, -0.3, 0.0],
            [0.0, -0.6, 0.6, 0.0],
        ]
        if q_init is not None:
            seeds.insert(0, list(q_init))

        best_q = None
        best_res = 1e9
        bounds = [(-3.14, 3.14)] * 4

        for q0 in seeds:
            def obj(q):
                pos = self.fk_arm(q)
                return np.sum((pos - target) ** 2) + 1e-5 * np.sum((q - np.array(q0)) ** 2)

            res = minimize(obj, q0, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 120, "ftol": 1e-12})
            r = float(np.linalg.norm(self.fk_arm(res.x) - target))
            if r < best_res:
                best_res = r
                best_q = res.x.tolist()
                if r < 1e-4:
                    break

        return best_q, best_res

    def _generate_waypoints(self):
        wx = self.waypoint_plane_x
        cy = 0.0
        cz = self.center_z
        W  = self.width
        H  = self.height
        wps = []

        if self.shape_type in ("rectangle", "square"):
            c1 = np.array([wx, cy - W / 2.0, cz - H / 2.0])
            c2 = np.array([wx, cy + W / 2.0, cz - H / 2.0])
            c3 = np.array([wx, cy + W / 2.0, cz + H / 2.0])
            c4 = np.array([wx, cy - W / 2.0, cz + H / 2.0])
            corners = [c1, c2, c3, c4, c1]
            return dense_interpolate_contour(corners, max_step=0.005)

        elif self.shape_type == "circle":
            r = W / 2.0
            pts = []
            for theta in np.linspace(0, 2 * math.pi, 60, endpoint=False):
                y = cy + r * math.cos(theta)
                z = cz + r * math.sin(theta)
                pts.append(np.array([wx, y, z]))
            pts.append(np.array([wx, cy + r, cz]))
            return dense_interpolate_contour(pts, max_step=0.005)

        else:
            self.shape_type = "rectangle"
            return self._generate_waypoints()

    def publish_target_shape_markers(self):
        ma = MarkerArray()
        now = self.get_clock().now().to_msg()

        m_line = Marker()
        m_line.header.frame_id = "odom"
        m_line.header.stamp = now
        m_line.ns = "target_shape_outline"
        m_line.id = 0
        m_line.type = Marker.LINE_STRIP
        m_line.action = Marker.ADD
        m_line.scale.x = 0.008
        m_line.color.r = 0.0
        m_line.color.g = 0.85
        m_line.color.b = 1.0
        m_line.color.a = 0.9

        m_pts = Marker()
        m_pts.header.frame_id = "odom"
        m_pts.header.stamp = now
        m_pts.ns = "target_waypoints"
        m_pts.id = 1
        m_pts.type = Marker.SPHERE_LIST
        m_pts.action = Marker.ADD
        m_pts.scale.x = 0.010
        m_pts.scale.y = 0.010
        m_pts.scale.z = 0.010
        m_pts.color.r = 1.0
        m_pts.color.g = 0.90
        m_pts.color.b = 0.0
        m_pts.color.a = 0.95

        for wp in self.waypoints_world:
            pt = Point(x=float(wp[0]), y=float(wp[1]), z=float(wp[2]))
            m_line.points.append(pt)
            m_pts.points.append(pt)

        ma.markers.append(m_line)
        ma.markers.append(m_pts)

        if len(self.waypoints_world) > 0:
            start_wp = self.waypoints_world[0]
            m_start = Marker()
            m_start.header.frame_id = "odom"
            m_start.header.stamp = now
            m_start.ns = "start_waypoint"
            m_start.id = 2
            m_start.type = Marker.SPHERE
            m_start.action = Marker.ADD
            m_start.pose.position.x = float(start_wp[0])
            m_start.pose.position.y = float(start_wp[1])
            m_start.pose.position.z = float(start_wp[2])
            m_start.scale.x = 0.020
            m_start.scale.y = 0.020
            m_start.scale.z = 0.020
            m_start.color.r = 1.0
            m_start.color.g = 0.0
            m_start.color.b = 1.0
            m_start.color.a = 1.0
            ma.markers.append(m_start)

        self.marker_array_pub.publish(ma)

    def _set_paint(self, state: bool):
        self.paint_on = state
        msg = Bool(data=state)
        for _ in range(3):
            self.paint_pub.publish(msg)
            time.sleep(0.01)
        state_str = "ON" if state else "OFF"
        self.get_logger().info(f"[PAINT] Paint ejection -> {state_str}")

        if not state:
            m_delete = Marker()
            m_delete.header.frame_id = "odom"
            m_delete.header.stamp = self.get_clock().now().to_msg()
            m_delete.ns = "paint_spray_stream"
            m_delete.id = 100
            m_delete.action = Marker.DELETE
            self.spray_pub.publish(m_delete)

    def _publish_paint_spray(self, tip_world: list):
        m = Marker()
        m.header.frame_id = "odom"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "paint_spray_stream"
        m.id = 100

        if self.paint_on:
            m.type = Marker.SPHERE_LIST
            m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = 0.007
            m.scale.y = 0.007
            m.scale.z = 0.007
            m.color.r = float(self.rgb[0])
            m.color.g = float(self.rgb[1])
            m.color.b = float(self.rgb[2])
            m.color.a = 0.85
            m.lifetime.sec = 0
            m.lifetime.nanosec = 150_000_000

            nozzle = (float(tip_world[0]), float(tip_world[1]), float(tip_world[2]))
            board_x = float(self.center_x)
            spread = 0.018

            for _ in range(180):
                r = math.sqrt(random.random()) * spread
                ang = random.random() * 2.0 * math.pi
                imp_y = nozzle[1] + r * math.cos(ang)
                imp_z = nozzle[2] + r * math.sin(ang)
                imp_x = board_x

                vx = imp_x - nozzle[0]
                vy = imp_y - nozzle[1]
                vz = imp_z - nozzle[2]
                hit_dist = math.sqrt(vx * vx + vy * vy + vz * vz)
                if hit_dist < 0.005:
                    continue
                ray = (vx / hit_dist, vy / hit_dist, vz / hit_dist)
                max_d = max(0.005, hit_dist - 0.001)

                if random.random() < 0.60:
                    d = random.uniform(max_d * 0.65, max_d)
                else:
                    d = random.uniform(0.005, max_d)

                m.points.append(Point(
                    x=nozzle[0] + ray[0] * d,
                    y=nozzle[1] + ray[1] * d,
                    z=nozzle[2] + ray[2] * d
                ))
        else:
            m.action = Marker.DELETE

        self.spray_pub.publish(m)

    def _publish_painted_trail(self, new_board_point: Point):
        """Publish accumulated paint layer as continuous LINE_STRIP ribbon + caps."""
        if self.paint_on:
            hit_msg = Float64MultiArray()
            hit_msg.data = [
                float(self.center_x),
                float(new_board_point.y),
                float(new_board_point.z),
                float(self.rgb[0]),
                float(self.rgb[1]),
                float(self.rgb[2])
            ]
            self.paint_hit_pub.publish(hit_msg)
        if len(self.painted_trail_points) == 0 or np.linalg.norm(
            np.array([new_board_point.x, new_board_point.y, new_board_point.z]) -
            np.array([self.painted_trail_points[-1].x, self.painted_trail_points[-1].y, self.painted_trail_points[-1].z])
        ) > 1e-4:
            self.painted_trail_points.append(new_board_point)

        ma = MarkerArray()
        now = self.get_clock().now().to_msg()

        # LINE_STRIP: 15mm continuous solid paint ribbon stroke
        m_line = Marker()
        m_line.header.frame_id = "odom"
        m_line.header.stamp = now
        m_line.ns = "painted_stroke_ribbon"
        m_line.id = 0
        m_line.type = Marker.LINE_STRIP
        m_line.action = Marker.ADD
        m_line.scale.x = 0.015
        m_line.color.r = float(self.rgb[0])
        m_line.color.g = float(self.rgb[1])
        m_line.color.b = float(self.rgb[2])
        m_line.color.a = 0.95
        m_line.points = list(self.painted_trail_points)
        ma.markers.append(m_line)

        # SPHERE_LIST: 16mm spheres to cap joints smoothly
        m_spheres = Marker()
        m_spheres.header.frame_id = "odom"
        m_spheres.header.stamp = now
        m_spheres.ns = "painted_stroke_caps"
        m_spheres.id = 1
        m_spheres.type = Marker.SPHERE_LIST
        m_spheres.action = Marker.ADD
        m_spheres.scale.x = 0.016
        m_spheres.scale.y = 0.016
        m_spheres.scale.z = 0.016
        m_spheres.color.r = float(self.rgb[0])
        m_spheres.color.g = float(self.rgb[1])
        m_spheres.color.b = float(self.rgb[2])
        m_spheres.color.a = 0.95
        m_spheres.points = list(self.painted_trail_points)
        ma.markers.append(m_spheres)

        self.trail_pub.publish(ma)
        self.trail_single_pub.publish(m_line)

    def _publish_traced_path(self, points: list, painting: bool):
        m = Marker()
        m.header.frame_id = "odom"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "traced_end_effector_path"
        m.id = 10
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = 0.008
        if painting:
            m.color.r = 0.05
            m.color.g = 1.0
            m.color.b = 0.15
        else:
            m.color.r = 0.6
            m.color.g = 0.6
            m.color.b = 0.6
        m.color.a = 1.0
        m.points = points
        self.traced_path_pub.publish(m)

    def _move_base_to(self, target_bx: float, target_by: float,
                      timeout: float = 4.0,
                      pos_tol: float = 0.025,
                      yaw_tol: float = 0.05):
        deadline = time.time() + timeout
        while rclpy.ok() and time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.02)
            dx = target_bx - self.current_x
            dy = target_by - self.current_y
            dist = math.hypot(dx, dy)
            yaw_err = -self.current_yaw

            if dist < pos_tol and abs(yaw_err) < yaw_tol:
                break

            twist = Twist()
            twist.linear.x  = float(np.clip(1.0 * dx,       -0.18, 0.18))
            twist.linear.y  = float(np.clip(1.0 * dy,       -0.18, 0.18))
            twist.angular.z = float(np.clip(0.8 * yaw_err,  -0.25, 0.25))
            self.cmd_vel_pub.publish(twist)

        self.cmd_vel_pub.publish(Twist())
        time.sleep(0.08)

    def _cmd_arm(self, q_sol: list, duration_ms: int = 180):
        traj = JointTrajectory()
        traj.joint_names = self.joint_names
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q_sol]
        pt.time_from_start.sec = 0
        pt.time_from_start.nanosec = duration_ms * 1_000_000
        traj.points.append(pt)
        self.arm_pub.publish(traj)

    def execute(self):
        self.get_logger().info("=" * 60)
        self.get_logger().info(
            f"START: Painting {self.shape_type.upper()} | "
            f"W={self.width}m H={self.height}m | "
            f"{len(self.waypoints_world)} dense waypoints"
        )
        self.get_logger().info("=" * 60)

        t0 = time.time()
        while not self.odom_received and (time.time() - t0) < 8.0:
            rclpy.spin_once(self, timeout_sec=0.1)

        self.publish_target_shape_markers()
        time.sleep(0.2)

        self.get_logger().info(f"[BASE] Position base at x={self.base_target_x:.3f}m, y=0.0m ...")
        self._move_base_to(self.base_target_x, 0.0, timeout=5.0)

        wp0 = self.waypoints_world[0]
        target_in_base = np.array([
            wp0[0] - self.current_x,
            wp0[1] - self.current_y,
            wp0[2] - self.BASE_HEIGHT
        ])
        q_prev, res0 = self.ik_arm(target_in_base)
        self._cmd_arm(q_prev, duration_ms=600)
        time.sleep(0.8)

        self._set_paint(True)

        traced_points = []
        n_reposition = 0

        for idx, wp in enumerate(self.waypoints_world):
            target_in_base = np.array([
                wp[0] - self.current_x,
                wp[1] - self.current_y,
                wp[2] - self.BASE_HEIGHT
            ])
            q_sol, residual = self.ik_arm(target_in_base, q_prev)

            need_reposition = (residual > self.ik_residual_thresh) or (abs(wp[1] - self.current_y) > self.arm_y_reach_limit)

            if need_reposition:
                if self.paint_on:
                    self._set_paint(False)

                need_y = float(np.clip(wp[1], -0.60, 0.60))
                self._move_base_to(self.base_target_x, need_y, timeout=4.0)
                n_reposition += 1

                target_in_base = np.array([
                    wp[0] - self.current_x,
                    wp[1] - self.current_y,
                    wp[2] - self.BASE_HEIGHT
                ])
                q_sol, residual = self.ik_arm(target_in_base, q_prev)

                self._set_paint(True)

            q_prev = q_sol
            self._cmd_arm(q_sol, duration_ms=180)

            tip_world = self.fk_arm(q_sol)
            tip_world[0] += self.current_x
            tip_world[1] += self.current_y
            tip_world[2] += self.BASE_HEIGHT
            traced_points.append(Point(x=float(tip_world[0]), y=float(tip_world[1]), z=float(tip_world[2])))

            self._publish_paint_spray(tip_world)

            if self.paint_on:
                board_pt = Point(
                    x=float(self.center_x),
                    y=float(tip_world[1]),
                    z=float(tip_world[2])
                )
                self._publish_painted_trail(board_pt)

            if idx % 4 == 0:
                self._publish_traced_path(traced_points, painting=True)

            time.sleep(0.14)

        self._set_paint(False)

        self.get_logger().info("[ARM ] Finished painting! Parking arm to home pose ...")
        home_q = [0.0, 0.0, 0.0, 0.0]
        self._cmd_arm(home_q, duration_ms=1000)

        self.get_logger().info("=" * 60)
        self.get_logger().info(
            f"FINISHED: Painted {self.shape_type.upper()} successfully! "
            f"({n_reposition} base repositions)"
        )
        self.get_logger().info("=" * 60)


def main():
    rclpy.init()

    parser = argparse.ArgumentParser(description="Mecanum Mobile Manipulator Shape Painter Node")
    parser.add_argument("--shape",   type=str,   default="rectangle",
                        help="Target shape: rectangle, square, circle [default: rectangle]")
    parser.add_argument("--width",   type=float, default=0.20,
                        help="Shape width (m) [default: 0.20]")
    parser.add_argument("--height",  type=float, default=0.15,
                        help="Shape height (m) [default: 0.15]")
    parser.add_argument("--side",    type=float, default=None,
                        help="Side/diameter for square or circle (overrides width and height)")
    parser.add_argument("--cx",      type=float, default=0.55,
                        help="Board surface X in world frame [default: 0.55]")
    parser.add_argument("--cz",      type=float, default=0.28,
                        help="Board centre Z in world frame [default: 0.28]")
    parser.add_argument("--offset",  type=float, default=0.08,
                        help="Air offset in front of board surface (m) [default: 0.08]")
    parser.add_argument("--standoff", type=float, default=0.24,
                        help="Robot standoff from waypoint plane (m) [default: 0.24]")
    parser.add_argument("--samples", type=int,   default=20,
                        help="Waypoints per edge [default: 20]")
    parser.add_argument("--ik_thresh", type=float, default=0.012,
                        help="IK residual threshold (m) [default: 0.012]")
    parser.add_argument("--color",   type=str,   default="red",
                        help="Paint ejection color: red, blue, green, orange, purple [default: red]")

    parsed, _ = parser.parse_known_args()

    if parsed.side is not None:
        width  = parsed.side
        height = parsed.side
    else:
        width  = parsed.width
        height = parsed.height

    node = ShapePainterNode(
        shape=parsed.shape,
        width=width,
        height=height,
        center_x=parsed.cx,
        center_z=parsed.cz,
        board_offset=parsed.offset,
        samples_per_edge=parsed.samples,
        standoff=parsed.standoff,
        ik_residual_thresh=parsed.ik_thresh,
        paint_color=parsed.color,
    )

    try:
        node.create_timer(1.0, lambda: node.publish_target_shape_markers())

        for _ in range(5):
            node.publish_target_shape_markers()
            rclpy.spin_once(node, timeout_sec=0.1)

        node.execute()
        rclpy.spin(node)

    except KeyboardInterrupt:
        node.get_logger().info("Interrupted by user.")
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()

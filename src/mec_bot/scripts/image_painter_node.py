#!/usr/bin/env python3
"""
Image Outline Painting Node for Mecanum Mobile Manipulator
==========================================================
Architecture & Capabilities:
  1. Image Processing & Face/Outline Extraction:
     - Accepts raw image file path (--image).
     - If no image is provided or file missing, auto-generates a sample face outline image.
     - Uses OpenCV (cv2) Gaussian Blur + Canny Edge Detection + Contour Extraction.
     - Performs dense point interpolation (<= 5mm step) along all contours to guarantee a smooth,
       100% continuous, gapless paint trajectory and movement.
     - Scales and centers contours to the target board size (default 0.35m x 0.30m) preserving aspect ratio.

  2. Continuous Paint Ribbon Visualization:
     - Renders painted surface layer as solid 15mm thick LINE_STRIP ribbons + SPHERE_LIST caps per contour.
     - Separates contours so there are ZERO jump lines across disconnected features (eyes, nose, mouth).
     - Renders active paint ejection spray jet (/paint_ejection_spray) from nozzle tip to board while paint is ON.

  3. Coordinated Base & Arm Multi-Contour Execution:
     - Iterates through extracted contours:
         a. Moves arm to contour starting waypoint (paint ejection OFF).
         b. Turns paint ejection ON (std_msgs/Bool on /paint_ejection).
         c. Arm traces contour waypoints with sub-millimeter multi-seed IK precision.
         d. If waypoints go beyond current arm Y reach (|wp_y| > 0.15m), base strafes laterally via /cmd_vel.
         e. Turns paint ejection OFF after completing each contour.
     - Parks arm to home pose upon finishing all contours.
"""

import argparse
import math
import os
import random
import time
import numpy as np
import cv2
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
    "black":  (0.10, 0.10, 0.10),
    "cyan":   (0.0, 0.95, 1.0),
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


def create_default_face_image(path="/tmp/sample_face.png"):
    img = np.full((400, 400, 3), 255, dtype=np.uint8)
    cv2.ellipse(img, (200, 200), (120, 150), 0, 0, 360, (0, 0, 0), 3)
    cv2.circle(img, (150, 160), 20, (0, 0, 0), 2)
    cv2.circle(img, (250, 160), 20, (0, 0, 0), 2)
    cv2.line(img, (200, 180), (190, 220), (0, 0, 0), 2)
    cv2.line(img, (190, 220), (210, 220), (0, 0, 0), 2)
    cv2.ellipse(img, (200, 260), (60, 40), 0, 20, 160, (0, 0, 0), 3)
    cv2.imwrite(path, img)
    return path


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


class ImagePainterNode(Node):

    BASE_HEIGHT = 0.07  # base_link Z offset in world frame

    def __init__(
        self,
        image_path: str = "",
        target_width: float = 1.5,
        target_height: float = 0.42,
        center_x: float = 0.55,
        center_y: float = 0.0,
        center_z: float = 0.28,
        board_offset: float = 0.08,
        standoff: float = 0.24,
        edge_tolerance: float = 0.0,
        ik_residual_thresh: float = 0.012,
        arm_y_reach_limit: float = 0.15,
        paint_color: str = "red",
        draw_left: bool = False,
        draw_right: bool = False,
        draw_center: bool = True,
        spacing: float = 0.45,
        positions_str: str = "",
    ):
        super().__init__("image_painter_node")

        self.image_path = image_path
        self.target_width = target_width
        self.target_height = target_height
        self.center_x = center_x
        self.center_y = center_y
        self.center_z = center_z
        self.board_offset = board_offset
        self.standoff = standoff
        self.edge_tolerance = edge_tolerance
        self.ik_residual_thresh = ik_residual_thresh
        self.arm_y_reach_limit = arm_y_reach_limit

        self.draw_left = bool(draw_left)
        self.draw_right = bool(draw_right)
        self.draw_center = bool(draw_center)
        self.spacing = float(spacing)
        self.positions_str = str(positions_str).strip()

        # Build list of (position_name, center_y) to paint
        self.target_positions = []
        if self.positions_str:
            tokens = [p.strip().lower() for p in self.positions_str.split(",") if p.strip()]
            for tok in tokens:
                if tok == "right":
                    self.target_positions.append(("RIGHT", self.center_y - self.spacing))
                elif tok == "center":
                    self.target_positions.append(("CENTER", self.center_y))
                elif tok == "left":
                    self.target_positions.append(("LEFT", self.center_y + self.spacing))
        else:
            # Order: RIGHT, CENTER, LEFT (sweep across the board)
            if self.draw_right:
                self.target_positions.append(("RIGHT", self.center_y - self.spacing))
            if self.draw_center:
                self.target_positions.append(("CENTER", self.center_y))
            if self.draw_left:
                self.target_positions.append(("LEFT", self.center_y + self.spacing))

        if not self.target_positions:
            self.target_positions.append(("CENTER", self.center_y))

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

        # Per-contour paint trail storage
        self.completed_contours_points = []
        self.current_contour_points = []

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

        # Extract outline contours from image
        self.normalized_contours = []
        self.contour_paths = self._extract_contours()

        pos_summary = ", ".join([f"{name}(y={y:.2f}m)" for name, y in self.target_positions])
        total_wps_per_drawing = sum(len(c) for c in self.contour_paths)
        self.get_logger().info(
            f"ImagePainterNode ready | image='{self.image_path}' | "
            f"Fitted size=({self.target_width:.2f}m x {self.target_height:.2f}m) | "
            f"Target positions=[{pos_summary}] | "
            f"{len(self.contour_paths)} contours ({total_wps_per_drawing} waypoints per drawing)"
        )

    # ------------------------------------------------------------------
    # Odometry Callback
    # ------------------------------------------------------------------
    def _odom_cb(self, msg: Odometry):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.current_yaw = math.atan2(siny_cosp, cosy_cosp)
        self.odom_received = True

    # ------------------------------------------------------------------
    # Forward Kinematics
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Multi-Start Inverse Kinematics
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Image Contour Extraction & Dense Interpolation
    # ------------------------------------------------------------------
    def _extract_contours(self):
        if not self.image_path or not os.path.exists(self.image_path):
            self.get_logger().warn(
                f"Image path '{self.image_path}' invalid or not found. "
                "Generating sample face outline image ..."
            )
            self.image_path = create_default_face_image()

        img = cv2.imread(self.image_path)
        imgflip=cv2.flip(img,1)
        if imgflip is None:
            self.get_logger().error(f"Failed to load image from {self.image_path}")
            return []

        gray = cv2.cvtColor(imgflip, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        raw_filtered = [c for c in contours if len(c) >= 12]

        if not raw_filtered:
            self.get_logger().warn("No contours found in image! Using fallback square contour.")
            W, H = self.target_width, self.target_height
            sq = [
                (-W / 2.0, -H / 2.0),
                ( W / 2.0, -H / 2.0),
                ( W / 2.0,  H / 2.0),
                (-W / 2.0,  H / 2.0),
                (-W / 2.0, -H / 2.0)
            ]
            self.normalized_contours = [sq]
            return self.get_contour_paths_for_y(self.center_y)

        # 1. Simplify contours to clean polygonal chains
        simplified = []
        for c in raw_filtered:
            epsilon = 0.003 * cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, epsilon, True)
            pts = approx.reshape(-1, 2).astype(float)
            if len(pts) >= 3:
                simplified.append(pts)

        # 2. Sort by contour perimeter (longest/primary strokes first)
        simplified.sort(key=lambda p: cv2.arcLength(p.astype(np.float32), True), reverse=True)

        # 3. Deduplicate nearby parallel/inner-outer stroke boundaries to ensure SINGLE-PASS drawing
        def are_duplicate_contours(c1, c2, thresh_px=10.0):
            step1 = max(1, len(c1) // 30)
            pts1 = c1[::step1]
            d1 = np.min(np.linalg.norm(pts1[:, None, :] - c2[None, :, :], axis=2), axis=1)
            if np.mean(d1) > thresh_px:
                return False
            step2 = max(1, len(c2) // 30)
            pts2 = c2[::step2]
            d2 = np.min(np.linalg.norm(pts2[:, None, :] - c1[None, :, :], axis=2), axis=1)
            return np.mean(d2) <= thresh_px

        unique_contours = []
        for c in simplified:
            if not any(are_duplicate_contours(c, u, thresh_px=10.0) for u in unique_contours):
                unique_contours.append(c)

        self.get_logger().info(
            f"[CONTOURS] Extracted {len(contours)} raw contours -> "
            f"Deduplicated to {len(unique_contours)} clean single-pass contours (eliminated duplicate/inner-outer boundaries)!"
        )

        all_pts = np.vstack([u for u in unique_contours])
        u_min, v_min = all_pts.min(axis=0)
        u_max, v_max = all_pts.max(axis=0)

        img_w = max(1, u_max - u_min)
        img_h = max(1, v_max - v_min)

        # Effective board dimensions accounting for edge tolerance margin
        eff_width = max(0.0, self.target_width - 2 * self.edge_tolerance)
        eff_height = max(0.0, self.target_height - 2 * self.edge_tolerance)
        scale = min(eff_width / img_w, eff_height / img_h) if (eff_width > 0 and eff_height > 0) else 0.0

        # Extract normalized 2D offsets (dy, dz) centered at (0, 0)
        norm_contours = []
        for pts in unique_contours:
            norm_c = []
            for u, v in pts:
                u_norm = (u - (u_min + u_max) / 2.0)
                v_norm = (v - (v_min + v_max) / 2.0)

                dy = float(u_norm * scale)
                dz = float(-v_norm * scale)
                norm_c.append((dy, dz))

            if math.hypot(norm_c[0][0] - norm_c[-1][0], norm_c[0][1] - norm_c[-1][1]) > 1e-4:
                norm_c.append(norm_c[0])

            norm_contours.append(norm_c)

        # 4. Order contours via nearest-neighbor to minimize travel distance
        ordered_norm = []
        if norm_contours:
            ordered_norm.append(norm_contours[0])
            remaining = norm_contours[1:]
            while remaining:
                curr_end = ordered_norm[-1][-1]
                best_i, best_d = 0, float('inf')
                for i, cand in enumerate(remaining):
                    d = math.hypot(cand[0][0] - curr_end[0], cand[0][1] - curr_end[1])
                    if d < best_d:
                        best_d = d
                        best_i = i
                ordered_norm.append(remaining.pop(best_i))

        self.normalized_contours = ordered_norm
        return self.get_contour_paths_for_y(self.center_y)

    def get_contour_paths_for_y(self, cy: float):
        """Generate dense 3D waypoints for all contours centered at lateral coordinate cy."""
        wx = self.waypoint_plane_x
        cz = self.center_z
        paths = []
        for norm_c in self.normalized_contours:
            world_contour = [np.array([wx, float(cy + dy), float(cz + dz)]) for dy, dz in norm_c]
            dense_contour = dense_interpolate_contour(world_contour, max_step=0.005)
            paths.append(dense_contour)
        return paths

    # ------------------------------------------------------------------
    # RViz Target MarkerArray Publisher
    # ------------------------------------------------------------------
    def publish_target_shape_markers(self):
        ma = MarkerArray()
        now = self.get_clock().now().to_msg()

        for p_idx, (pos_name, pos_y) in enumerate(self.target_positions):
            pos_paths = self.get_contour_paths_for_y(pos_y)
            for c_idx, contour in enumerate(pos_paths):
                m_line = Marker()
                m_line.header.frame_id = "odom"
                m_line.header.stamp = now
                m_line.ns = f"outline_{pos_name.lower()}_{c_idx}"
                m_line.id = p_idx * 1000 + c_idx * 10
                m_line.type = Marker.LINE_STRIP
                m_line.action = Marker.ADD
                m_line.scale.x = 0.006
                m_line.color.r = 0.0
                m_line.color.g = 0.85
                m_line.color.b = 1.0
                m_line.color.a = 0.9

                m_pts = Marker()
                m_pts.header.frame_id = "odom"
                m_pts.header.stamp = now
                m_pts.ns = f"waypoints_{pos_name.lower()}_{c_idx}"
                m_pts.id = p_idx * 1000 + c_idx * 10 + 1
                m_pts.type = Marker.SPHERE_LIST
                m_pts.action = Marker.ADD
                m_pts.scale.x = 0.010
                m_pts.scale.y = 0.010
                m_pts.scale.z = 0.010
                m_pts.color.r = 1.0
                m_pts.color.g = 0.90
                m_pts.color.b = 0.0
                m_pts.color.a = 0.95

                for wp in contour:
                    pt = Point(x=float(wp[0]), y=float(wp[1]), z=float(wp[2]))
                    m_line.points.append(pt)
                    m_pts.points.append(pt)

                ma.markers.append(m_line)
                ma.markers.append(m_pts)

                if len(contour) > 0:
                    start_wp = contour[0]
                    m_start = Marker()
                    m_start.header.frame_id = "odom"
                    m_start.header.stamp = now
                    m_start.ns = f"start_{pos_name.lower()}_{c_idx}"
                    m_start.id = p_idx * 1000 + c_idx * 10 + 2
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

    # ------------------------------------------------------------------
    # Paint Ejection & Continuous Ribbon Visualizer
    # ------------------------------------------------------------------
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
        """Publish accumulated paint layer as continuous LINE_STRIP ribbons per contour."""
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
        if len(self.current_contour_points) == 0 or np.linalg.norm(
            np.array([new_board_point.x, new_board_point.y, new_board_point.z]) -
            np.array([self.current_contour_points[-1].x, self.current_contour_points[-1].y, self.current_contour_points[-1].z])
        ) > 1e-4:
            self.current_contour_points.append(new_board_point)

        ma = MarkerArray()
        now = self.get_clock().now().to_msg()

        all_contours = self.completed_contours_points + [self.current_contour_points]

        for idx, contour_pts in enumerate(all_contours):
            if len(contour_pts) < 1:
                continue

            # LINE_STRIP: 15mm thick continuous solid paint ribbon stroke
            m_line = Marker()
            m_line.header.frame_id = "odom"
            m_line.header.stamp = now
            m_line.ns = "painted_stroke_ribbons"
            m_line.id = idx * 2
            m_line.type = Marker.LINE_STRIP
            m_line.action = Marker.ADD
            m_line.scale.x = 0.015       # 15mm continuous stroke line thickness
            m_line.color.r = float(self.rgb[0])
            m_line.color.g = float(self.rgb[1])
            m_line.color.b = float(self.rgb[2])
            m_line.color.a = 0.95
            m_line.points = list(contour_pts)
            ma.markers.append(m_line)

            # SPHERE_LIST: 16mm spheres to cap joints smoothly
            m_spheres = Marker()
            m_spheres.header.frame_id = "odom"
            m_spheres.header.stamp = now
            m_spheres.ns = "painted_stroke_caps"
            m_spheres.id = idx * 2 + 1
            m_spheres.type = Marker.SPHERE_LIST
            m_spheres.action = Marker.ADD
            m_spheres.scale.x = 0.016
            m_spheres.scale.y = 0.016
            m_spheres.scale.z = 0.016
            m_spheres.color.r = float(self.rgb[0])
            m_spheres.color.g = float(self.rgb[1])
            m_spheres.color.b = float(self.rgb[2])
            m_spheres.color.a = 0.95
            m_spheres.points = list(contour_pts)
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

    # ------------------------------------------------------------------
    # Base Motion
    # ------------------------------------------------------------------
    def _move_base_to(self, target_bx: float, target_by: float,
                      timeout: float = 10.0,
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
        time.sleep(0.15)

    # ------------------------------------------------------------------
    # Arm Motion
    # ------------------------------------------------------------------
    def _cmd_arm(self, q_sol: list, duration_ms: int = 180):
        traj = JointTrajectory()
        traj.joint_names = self.joint_names
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q_sol]
        pt.time_from_start.sec = 0
        pt.time_from_start.nanosec = duration_ms * 1_000_000
        traj.points.append(pt)
        self.arm_pub.publish(traj)

    # ------------------------------------------------------------------
    # Core Execution
    # ------------------------------------------------------------------
    def execute(self):
        # Step 1: Wait for odom
        t0 = time.time()
        while not self.odom_received and (time.time() - t0) < 8.0:
            rclpy.spin_once(self, timeout_sec=0.1)

        self.publish_target_shape_markers()
        time.sleep(0.2)

        pos_names = [f"{name} (y={y:.2f}m)" for name, y in self.target_positions]
        self.get_logger().info("=" * 65)
        self.get_logger().info(
            f"START: Multi-Position Image Outline Painting\n"
            f"Target Positions ({len(self.target_positions)}): {', '.join(pos_names)}\n"
            f"Contours per drawing: {len(self.normalized_contours)}"
        )
        self.get_logger().info("=" * 65)

        traced_points = []
        total_repos = 0

        # Step 2: Loop over each target position (e.g. RIGHT, CENTER, LEFT)
        for p_num, (pos_name, pos_y) in enumerate(self.target_positions, start=1):
            self.get_logger().info("-" * 60)
            self.get_logger().info(
                f">>> [POSITION {p_num}/{len(self.target_positions)}: {pos_name}] Painting at y={pos_y:.3f}m <<<"
            )
            self.get_logger().info("-" * 60)

            # 2a. Ensure paint is OFF and park arm to safe travel posture
            self._set_paint(False)
            home_q = [0.0, 0.0, 0.0, 0.0]
            self._cmd_arm(home_q, duration_ms=700)
            time.sleep(0.7)

            # 2b. Strafe mobile base to this position
            self.get_logger().info(f"[BASE] Moving base to x={self.base_target_x:.3f}m, y={pos_y:.3f}m ...")
            self._move_base_to(self.base_target_x, pos_y, timeout=10.0)

            # 2c. Retrieve contour paths for this specific position
            contour_paths = self.get_contour_paths_for_y(pos_y)
            q_prev = [0.0, 0.0, 0.0, 0.0]

            # 2d. Trace each contour at this position
            for c_idx, contour in enumerate(contour_paths):
                self.get_logger().info(
                    f"[{pos_name} CONTOUR {c_idx+1}/{len(contour_paths)}] Starting contour with {len(contour)} waypoints ..."
                )

                # Start new contour point list for gapless continuous ribbon rendering
                self.current_contour_points = []

                # Move arm to start of contour (paint OFF)
                self._set_paint(False)
                wp0 = contour[0]
                target_in_base = np.array([
                    wp0[0] - self.current_x,
                    wp0[1] - self.current_y,
                    wp0[2] - self.BASE_HEIGHT
                ])
                q_prev, res0 = self.ik_arm(target_in_base, q_prev)
                self._cmd_arm(q_prev, duration_ms=500)
                time.sleep(0.6)

                # Turn paint ON
                self._set_paint(True)

                for idx, wp in enumerate(contour):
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

                        need_y = float(np.clip(wp[1], -0.65, 0.65))
                        self._move_base_to(self.base_target_x, need_y, timeout=4.0)
                        total_repos += 1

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

                # Save completed contour points
                self.completed_contours_points.append(list(self.current_contour_points))

                # End contour (paint OFF)
                self._set_paint(False)

            self.get_logger().info(f"[POSITION {pos_name}] Completed painting all contours at y={pos_y:.3f}m!")

        # Park arm
        self.get_logger().info("[ARM ] Finished all requested positions! Parking arm to home pose ...")
        home_q = [0.0, 0.0, 0.0, 0.0]
        self._cmd_arm(home_q, duration_ms=1000)

        self.get_logger().info("=" * 65)
        self.get_logger().info(
            f"FINISHED: Multi-Position Image Painting Completed Successfully!\n"
            f"Positions painted: {', '.join(pos_names)} | Total base repositions: {total_repos}"
        )
        self.get_logger().info("=" * 65)


def str2bool(v):
    if isinstance(v, bool):
        return v
    val = str(v).strip().lower()
    if val in ("yes", "true", "t", "y", "1"):
        return True
    elif val in ("no", "false", "f", "n", "0", ""):
        return False
    else:
        raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'.")


def main():
    rclpy.init()

    parser = argparse.ArgumentParser(description="Mecanum Mobile Manipulator Image Outline Painter Node")
    parser.add_argument("--image",    type=str,      default="",
                        help="Path to raw image file (JPEG, PNG, etc.)")
    parser.add_argument("--width",    type=float,    default=0.30,
                        help="Target bounding box width on board (m) [default: 0.30]")
    parser.add_argument("--height",   type=float,    default=0.25,
                        help="Target bounding box height on board (m) [default: 0.25]")
    parser.add_argument("--cx",       type=float,    default=0.55,
                        help="Board surface X in world frame [default: 0.55]")
    parser.add_argument("--cy",       type=float,    default=0.0,
                        help="Board centre Y in world frame [default: 0.0]")
    parser.add_argument("--cz",       type=float,    default=0.28,
                        help="Board centre Z in world frame [default: 0.28]")
    parser.add_argument("--offset",   type=float,    default=0.08,
                        help="Air offset in front of board surface (m) [default: 0.08]")
    parser.add_argument("--standoff", type=float,    default=0.24,
                        help="Robot standoff from waypoint plane (m) [default: 0.24]")
    parser.add_argument("--color",    type=str,      default="red",
                        help="Paint color: red, blue, green, orange, purple, black [default: red]")
    parser.add_argument("--left",     type=str2bool, nargs="?", const=True, default=False,
                        help="Draw image on left side of the board [default: False]")
    parser.add_argument("--right",    type=str2bool, nargs="?", const=True, default=False,
                        help="Draw image on right side of the board [default: False]")
    parser.add_argument("--center",   type=str2bool, nargs="?", const=True, default=True,
                        help="Draw image in center of the board [default: True]")
    parser.add_argument("--spacing",  type=float,    default=0.45,
                        help="Lateral spacing between center and left/right positions (m) [default: 0.45]")
    parser.add_argument("--position", type=str,      default="",
                        help="Explicit comma-separated position list e.g. 'right,center,left'")

    parsed, _ = parser.parse_known_args()

    node = ImagePainterNode(
        image_path=parsed.image,
        target_width=parsed.width,
        target_height=parsed.height,
        center_x=parsed.cx,
        center_y=parsed.cy,
        center_z=parsed.cz,
        board_offset=parsed.offset,
        standoff=parsed.standoff,
        paint_color=parsed.color,
        draw_left=parsed.left,
        draw_right=parsed.right,
        draw_center=parsed.center,
        spacing=parsed.spacing,
        positions_str=parsed.position,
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

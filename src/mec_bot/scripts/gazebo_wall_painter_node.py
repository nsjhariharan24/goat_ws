#!/usr/bin/env python3
"""
Gazebo Sim Wall Painter Visualizer Node for Mecanum Mobile Manipulator
================================================-----------------------
Spawns permanent, thick, vibrant paint strokes directly onto the paint board surface
in Gazebo Sim (gz-sim) using the native Gazebo entity factory creation service.

Topics:
  - Subscribes: /wall_art/paint_hit (std_msgs/Float64MultiArray: [x, y, z, r, g, b])
  - Subscribes: /paint_ejection (std_msgs/Bool)
"""

import math
import os
import queue
import shutil
import subprocess
import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float64MultiArray


class GazeboWallPainterNode(Node):

    def __init__(self):
        super().__init__("gazebo_wall_painter_node")

        self.declare_parameter("world_name", "closed_room")
        self.declare_parameter("board_surface_x", 0.536)     # 4mm in front of front board surface (x=0.54m)
        self.declare_parameter("stroke_radius", 0.0015)       # 12mm radius (24mm stroke thickness)
        self.declare_parameter("disc_thickness", 0.00012)       # 6mm disc thickness on board surface
        self.declare_parameter("connect_distance", 0.035)     # Max dist to connect hits into stroke
        self.declare_parameter("batch_size", 250)             # 16 hits per batch for fast rendering
        self.declare_parameter("min_render_spacing", 0.002)  # 3mm min spacing between hits

        self.world = str(self.get_parameter("world_name").value)
        self.wall_x = float(self.get_parameter("board_surface_x").value)
        self.stroke_radius = float(self.get_parameter("stroke_radius").value)
        self.disc_thickness = float(self.get_parameter("disc_thickness").value)
        self.connect_distance = float(self.get_parameter("connect_distance").value)
        self.batch_size = max(4, int(self.get_parameter("batch_size").value))
        self.min_render_spacing = float(self.get_parameter("min_render_spacing").value)

        # Detect ign or gz CLI executable (PREFER ign for Ignition Gazebo Fortress)
        self.cli = shutil.which("ign") or shutil.which("gz")
        self.gz_mode = bool(self.cli and os.path.basename(self.cli) == "gz")
        prefix = "gz.msgs" if self.gz_mode else "ignition.msgs"
        self.factory_type = prefix + ".EntityFactory"
        self.bool_type = prefix + ".Boolean"

        self._items = queue.Queue()
        self._stop = threading.Event()
        self._batch_index = 0
        self._prev = None

        # Background worker thread for non-blocking Gazebo service calls
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

        # ROS 2 Subscriptions
        self.create_subscription(Float64MultiArray, "/wall_art/paint_hit", self._hit_cb, 500)
        self.create_subscription(Bool, "/paint_ejection", self._paint_ejection_cb, 50)

        if self.cli:
            self.get_logger().info(
                f"GAZEBO WALL PAINTER READY: world='{self.world}' | board_x={self.wall_x:.3f}m | "
                f"stroke diameter={2 * self.stroke_radius * 1000:.0f}mm | CLI={self.cli}"
            )
        else:
            self.get_logger().warning("gz / ign CLI not found; native Gazebo visual paint disabled.")

    def _paint_ejection_cb(self, msg: Bool):
        # Reset previous point so separate contours don't connect across empty air
        if not bool(msg.data):
            self._prev = None

    @staticmethod
    def _clamp(v):
        return max(0.0, min(1.0, float(v)))

    def _hit_cb(self, msg: Float64MultiArray):
        if len(msg.data) < 6:
            return
        _x, y, z, r, g, b = [float(v) for v in msg.data[:6]]
        c = (self._clamp(r), self._clamp(g), self._clamp(b))
        point = (float(y), float(z), c)

        if self._prev is not None:
            py, pz, pc = self._prev
            dist = math.hypot(y - py, z - pz)
            if dist < self.min_render_spacing:
                return
            if dist <= self.connect_distance:
                self._items.put(("segment", (py, pz, y, z, c)))

        self._items.put(("disc", point))
        self._prev = point

    @staticmethod
    def _material(r, g, b):
        er, eg, eb = min(1.0, r * 0.40), min(1.0, g * 0.40), min(1.0, b * 0.40)
        return f"""<material>
          <ambient>{r:.5f} {g:.5f} {b:.5f} 1</ambient>
          <diffuse>{r:.5f} {g:.5f} {b:.5f} 1</diffuse>
          <emissive>{er:.5f} {eg:.5f} {eb:.5f} 1</emissive>
        </material>"""

    def _visual_for_disc(self, idx, y, z, c):
        r, g, b = c
        # Cylinder axis is Z; rotate 90 deg around Y so it lies flat on the vertical board facing -X
        return f"""<visual name="disc_{idx}">
          <pose>{self.wall_x:.6f} {y:.6f} {z:.6f} 0 1.57079632679 0</pose>
          <geometry><cylinder><radius>{self.stroke_radius:.6f}</radius><length>{self.disc_thickness:.6f}</length></cylinder></geometry>
          {self._material(r, g, b)}
        </visual>"""

    def _visual_for_segment(self, idx, y0, z0, y1, z1, c):
        dy, dz = y1 - y0, z1 - z0
        length = math.hypot(dy, dz)
        if length < 1e-5:
            return ""
        my, mz = 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        roll = math.atan2(-dy, dz)
        r, g, b = c
        return f"""<visual name="stroke_{idx}">
          <pose>{self.wall_x:.6f} {my:.6f} {mz:.6f} {roll:.8f} 0 0</pose>
          <geometry><cylinder><radius>{self.stroke_radius:.6f}</radius><length>{length:.6f}</length></cylinder></geometry>
          {self._material(r, g, b)}
        </visual>"""

    def _batch_sdf(self, name, items):
        visuals = []
        for i, item in enumerate(items):
            if item[0] == "disc":
                y, z, c = item[1]
                visuals.append(self._visual_for_disc(i, y, z, c))
            else:
                y0, z0, y1, z1, c = item[1]
                visuals.append(self._visual_for_segment(i, y0, z0, y1, z1, c))
        return f"""<?xml version="1.0"?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="paint_link">{"".join(visuals)}</link>
  </model>
</sdf>"""

    @staticmethod
    def _escape_proto_string(s):
        return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")

    def _create_batch(self, items):
        if not self.cli or not items:
            return
        self._batch_index += 1
        name = f"paint_stroke_{self._batch_index:04d}"
        sdf = self._batch_sdf(name, items)
        payload = f'sdf: "{self._escape_proto_string(sdf)}" name: "{name}" allow_renaming: true'
        cmd = [
            self.cli, "service", "-s", f"/world/{self.world}/create",
            "--reqtype", self.factory_type, "--reptype", self.bool_type,
            "--timeout", "3000", "-r", payload,
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=False, env=os.environ.copy())
            if result.returncode != 0:
                self.get_logger().warning(f"Paint batch spawn warning ({self.cli}): " + (result.stderr or result.stdout or "")[:200])
            else:
                self.get_logger().info(f"[GAZEBO PAINT] Batch {self._batch_index:04d} spawned successfully on board!")
        except Exception as exc:
            self.get_logger().warning(f"Gazebo paint service error: {exc}")

    def _worker_loop(self):
        while not self._stop.is_set():
            try:
                first = self._items.get(timeout=0.2)
            except queue.Empty:
                continue
            batch = [first]
            deadline = time.monotonic() + 0.20
            while len(batch) < self.batch_size and time.monotonic() < deadline:
                try:
                    batch.append(self._items.get(timeout=0.02))
                except queue.Empty:
                    pass
            try:
                self._create_batch(batch)
            except Exception as exc:
                self.get_logger().warning(f"Worker batch error: {exc}")

    def destroy_node(self):
        self._stop.set()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = GazeboWallPainterNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

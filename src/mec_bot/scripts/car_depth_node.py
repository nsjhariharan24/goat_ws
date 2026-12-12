#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Float32MultiArray
from geometry_msgs.msg import PointStamped

from cv_bridge import CvBridge

import numpy as np
import tf2_ros
from tf2_geometry_msgs import do_transform_point


class CarDepthNode(Node):

    def __init__(self):
        super().__init__('car_depth_node')

        self.bridge = CvBridge()

        # ==================================================
        # Subscribers
        # ==================================================

        self.detection_sub = self.create_subscription(
            Float32MultiArray,
            '/car_detection',
            self.detection_callback,
            10
        )

        self.depth_sub = self.create_subscription(
            Image,
            '/camera/depth_image',
            self.depth_callback,
            10
        )

        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            '/camera/camera_info',
            self.camera_info_callback,
            10
        )

        # ==================================================
        # Publisher
        # ==================================================

        self.position_pub = self.create_publisher(
            PointStamped,
            '/car_position',
            10
        )

        # ==================================================
        # TF2
        # ==================================================

        self.tf_buffer = tf2_ros.Buffer()

        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self
        )

        # ==================================================
        # Camera intrinsics
        # ==================================================

        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None

        # ==================================================
        # Latest detection
        # ==================================================

        self.car_detected = False

        self.car_u = None
        self.car_v = None
        self.car_confidence = 0.0

        self.last_detection_time = None

        # ==================================================
        # Depth frame information
        # ==================================================

        self.latest_depth = None
        self.latest_depth_frame = None

        # Keep track of which depth frame was processed
        self.last_processed_depth_stamp = None

        # ==================================================
        # Detection counter for synchronization
        # ==================================================

        self.detection_counter = 0
        self.last_processed_detection_counter = 0

        # ==================================================
        # Measurement filtering
        # ==================================================

        self.measurements = []

        self.required_measurements = 7

        self.car_locked = False

        self.locked_position = None

        # ==================================================
        # Detection timeout
        # ==================================================

        self.detection_timeout = 1.0

        self.timer = self.create_timer(
            0.2,
            self.check_detection_timeout
        )

        self.get_logger().info(
            'Car depth + TF2 node started'
        )

    # ======================================================
    # CAMERA INFO
    # ======================================================

    def camera_info_callback(self, msg):

        self.fx = msg.k[0]
        self.fy = msg.k[4]

        self.cx = msg.k[2]
        self.cy = msg.k[5]

    # ======================================================
    # YOLO DETECTION
    # ======================================================

    def detection_callback(self, msg):

        if len(msg.data) < 4:
            return

        detected = msg.data[0]

        center_x = msg.data[1]
        center_y = msg.data[2]
        confidence = msg.data[3]

        # --------------------------------------------------
        # No car
        # --------------------------------------------------

        if detected < 0.5:

            return

        # --------------------------------------------------
        # Car detected
        # --------------------------------------------------

        self.car_detected = True

        self.car_u = int(round(center_x))
        self.car_v = int(round(center_y))

        self.car_confidence = confidence

        self.last_detection_time = self.get_clock().now()
        self.detection_counter += 1

        # Do NOT calculate depth here.
        #
        # We calculate depth only when a NEW depth frame
        # arrives matching this detection.
        # --------------------------------------------------

    # ======================================================
    # DEPTH CALLBACK
    # ======================================================

    def depth_callback(self, msg):

        try:

            depth = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='passthrough'
            )

        except Exception as e:

            self.get_logger().error(
                f'Depth conversion error: {e}'
            )

            return

        self.latest_depth = depth

        self.latest_depth_frame = msg.header.frame_id

        # --------------------------------------------------
        # If no car is currently detected, nothing to do
        # --------------------------------------------------

        if not self.car_detected:
            return

        # --------------------------------------------------
        # If already locked, nothing to do
        # --------------------------------------------------

        if self.car_locked:
            return

        # --------------------------------------------------
        # Camera parameters must be available
        # --------------------------------------------------

        if self.fx is None:
            return

        # --------------------------------------------------
        # Make sure there is a NEW YOLO detection to process
        # --------------------------------------------------

        if self.last_processed_detection_counter == self.detection_counter:
            return

        self.last_processed_detection_counter = self.detection_counter

        # --------------------------------------------------
        # Pixel location & Patch Depth Sampling
        # --------------------------------------------------

        u = self.car_u
        v = self.car_v

        if u is None or v is None:
            return

        height, width = depth.shape[:2]

        if u < 0 or u >= width or v < 0 or v >= height:
            return

        is_mm = ('16U' in getattr(msg, 'encoding', '')) or (depth.dtype == np.uint16)

        win_size = 3
        u_min = max(0, u - win_size)
        u_max = min(width, u + win_size + 1)
        v_min = max(0, v - win_size)
        v_max = min(height, v + win_size + 1)

        patch = depth[v_min:v_max, u_min:u_max].astype(np.float32)

        if is_mm:
            patch = patch / 1000.0

        valid_mask = np.isfinite(patch) & (patch > 0.1) & (patch < 10.0)

        if not np.any(valid_mask):
            return

        depth_value = float(np.median(patch[valid_mask]))

        # --------------------------------------------------
        # Camera coordinates
        #
        # X = right
        # Y = down
        # Z = forward
        # --------------------------------------------------

        Z = depth_value

        X = (
            (u - self.cx)
            * Z
            / self.fx
        )

        Y = (
            (v - self.cy)
            * Z
            / self.fy
        )

        # --------------------------------------------------
        # Create camera point
        # --------------------------------------------------

        camera_point = PointStamped()

        camera_point.header.frame_id = (
            self.latest_depth_frame
        )

        camera_point.header.stamp = (
            msg.header.stamp
        )

        camera_point.point.x = X
        camera_point.point.y = Y
        camera_point.point.z = Z

        # --------------------------------------------------
        # Transform camera -> map
        # --------------------------------------------------

        try:

            transform = self.tf_buffer.lookup_transform(
                'map',
                self.latest_depth_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(
                    seconds=0.5
                )
            )

            map_point = do_transform_point(
                camera_point,
                transform
            )

        except Exception as e:

            self.get_logger().warn(
                f'TF transform failed: {e}'
            )

            return

        map_x = map_point.point.x
        map_y = map_point.point.y
        map_z = map_point.point.z

        # --------------------------------------------------
        # Time continuity check (reset if gap > 0.8s)
        # --------------------------------------------------
        now = self.get_clock().now()
        if hasattr(self, 'last_measurement_time') and self.last_measurement_time is not None:
            time_gap = (now - self.last_measurement_time).nanoseconds / 1e9
            if time_gap > 0.8:
                self.measurements.clear()
        self.last_measurement_time = now

        # ==================================================
        # Store measurement
        # ==================================================

        self.measurements.append(
            (map_x, map_y, map_z)
        )

        count = len(self.measurements)

        self.get_logger().info(
            f'CAR MEASUREMENT '
            f'{count}/{self.required_measurements} | '
            f'map=('
            f'{map_x:.3f}, '
            f'{map_y:.3f}, '
            f'{map_z:.3f})'
        )

        # ==================================================
        # Seven measurements complete
        # ==================================================

        if count >= self.required_measurements:

            self.lock_car_position()

    # ======================================================
    # LOCK CAR POSITION
    # ======================================================

    def lock_car_position(self):

        if self.car_locked:
            return

        data = np.array(
            self.measurements
        )

        # --------------------------------------------------
        # Spatial Cluster / Variance Filter (reject scattered noise)
        # --------------------------------------------------
        std_dev = np.std(data, axis=0)

        if np.max(std_dev[:2]) > 0.25:

            self.get_logger().warn(
                f'CAR MEASUREMENTS DISCARDED (scattered noise): '
                f'std_x={std_dev[0]:.2f}m, std_y={std_dev[1]:.2f}m'
            )

            self.measurements.clear()

            return

        # --------------------------------------------------
        # Median filtering
        # --------------------------------------------------

        median_position = np.median(
            data,
            axis=0
        )

        x = float(median_position[0])
        y = float(median_position[1])
        z = float(median_position[2])

        self.locked_position = (
            x,
            y,
            z
        )

        self.car_locked = True

        # ==================================================
        # Publish PointStamped
        # ==================================================

        msg = PointStamped()

        msg.header.frame_id = 'map'

        msg.header.stamp = (
            self.get_clock().now().to_msg()
        )

        msg.point.x = x
        msg.point.y = y
        msg.point.z = z

        self.position_pub.publish(msg)

        # ==================================================
        # Print result
        # ==================================================

        self.get_logger().info(
            '============================================'
        )

        self.get_logger().info(
            'CAR POSITION LOCKED'
        )

        self.get_logger().info(
            f'MAP X = {x:.3f} m'
        )

        self.get_logger().info(
            f'MAP Y = {y:.3f} m'
        )

        self.get_logger().info(
            f'MAP Z = {z:.3f} m'
        )

        self.get_logger().info(
            f'Used {len(self.measurements)} measurements'
        )

        self.get_logger().info(
            'Published /car_position'
        )

        self.get_logger().info(
            '============================================'
        )

    # ======================================================
    # DETECTION TIMEOUT
    # ======================================================

    def check_detection_timeout(self):

        if self.last_detection_time is None:
            return

        if self.car_locked:
            return

        elapsed = (
            self.get_clock().now()
            - self.last_detection_time
        ).nanoseconds / 1e9

        if elapsed > self.detection_timeout:

            if self.measurements:

                self.measurements.clear()

                self.get_logger().info(
                    'Car detection lost. '
                    'Ready for new detection.'
                )

            self.car_detected = False

            self.last_detection_time = None

            self.car_u = None
            self.car_v = None

            # Allow fresh depth frames for next detection
            self.last_processed_depth_stamp = None


def main(args=None):

    rclpy.init(args=args)

    node = CarDepthNode()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':
    main()
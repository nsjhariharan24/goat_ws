#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

from cv_bridge import CvBridge
from ultralytics import YOLO

import cv2
import numpy as np


class YOLOCarDetector(Node):

    def __init__(self):
        super().__init__('yolo_car_detector')

        # =========================================================
        # PARAMETERS
        # =========================================================

        self.declare_parameter(
            'model_path',
            '/home/hari/pw_ws/src/mec_bot/models/best.pt'
        )

        self.declare_parameter(
            'image_topic',
            '/camera/image'
        )

        self.declare_parameter(
            'confidence',
            0.70
        )

        self.declare_parameter(
            'target_class_id',
            0
        )

        self.declare_parameter(
            'save_image_path',
            '/home/hari/pw_ws/src/mec_bot/data/latest_detection.jpg'
        )

        model_path = self.get_parameter(
            'model_path'
        ).value

        image_topic = self.get_parameter(
            'image_topic'
        ).value

        self.confidence = float(
            self.get_parameter('confidence').value
        )

        self.target_class_id = int(
            self.get_parameter('target_class_id').value
        )

        self.save_image_path = str(
            self.get_parameter('save_image_path').value
        )

        # =========================================================
        # LOAD YOLO
        # =========================================================

        self.get_logger().info(
            f'Loading YOLO model: {model_path}'
        )

        try:
            self.model = YOLO(model_path)

            self.get_logger().info(
                'YOLO model loaded successfully.'
            )

        except Exception as e:

            self.get_logger().error(
                f'Failed to load YOLO model: {e}'
            )

            raise

        # =========================================================
        # CV BRIDGE
        # =========================================================

        self.bridge = CvBridge()

        # =========================================================
        # CAMERA SUBSCRIBER
        # =========================================================

        self.image_sub = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            10
        )

        # =========================================================
        # DETECTION PUBLISHER
        #
        # [detected, center_x, center_y, confidence]
        # =========================================================

        self.detection_pub = self.create_publisher(
            Float32MultiArray,
            '/car_detection',
            10
        )

        # =========================================================
        # ANNOTATED IMAGE PUBLISHER
        # =========================================================

        self.image_pub = self.create_publisher(
            Image,
            '/car_detection_image',
            10
        )

        # =========================================================
        # LOGGING
        # =========================================================

        self.get_logger().info(
            f'Subscribed to: {image_topic}'
        )

        self.get_logger().info(
            'Publishing detections on: /car_detection'
        )

        self.get_logger().info(
            'Publishing annotated image on: '
            '/car_detection_image'
        )

    # =============================================================
    # IMAGE CALLBACK
    # =============================================================

    def image_callback(self, msg):

        # ---------------------------------------------------------
        # ROS IMAGE -> OPENCV
        # ---------------------------------------------------------

        try:

            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

        except Exception as e:

            self.get_logger().error(
                f'Image conversion failed: {e}'
            )

            return

        # ---------------------------------------------------------
        # Make sure image is valid BGR uint8
        # ---------------------------------------------------------

        if frame is None:

            self.get_logger().error(
                'Received empty image.'
            )

            return

        # Make a copy for drawing
        annotated_frame = frame.copy()

        # ---------------------------------------------------------
        # Force correct image format for output
        # ---------------------------------------------------------

        if len(annotated_frame.shape) == 2:

            annotated_frame = cv2.cvtColor(
                annotated_frame,
                cv2.COLOR_GRAY2BGR
            )

        elif annotated_frame.shape[2] == 4:

            annotated_frame = cv2.cvtColor(
                annotated_frame,
                cv2.COLOR_BGRA2BGR
            )

        # Convert to uint8 if necessary
        if annotated_frame.dtype != np.uint8:

            annotated_frame = cv2.convertScaleAbs(
                annotated_frame
            )

        # =========================================================
        # YOLO INFERENCE
        # =========================================================

        try:

            import torch
            device_arg = 0 if torch.cuda.is_available() else 'cpu'

        except Exception:

            device_arg = 'cpu'

        try:

            results = self.model.predict(
                source=frame,
                conf=self.confidence,
                device=device_arg,
                verbose=False
            )

        except Exception as e:

            self.get_logger().error(
                f'YOLO inference failed: {e}'
            )

            return

        # =========================================================
        # FIND BEST CAR
        # =========================================================

        best_detection = None
        best_confidence = 0.0
        best_box = None

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(
                    box.cls[0].item()
                )

                confidence = float(
                    box.conf[0].item()
                )

                # Only car class
                if class_id != self.target_class_id:
                    continue

                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = xyxy

                box_w = x2 - x1
                box_h = y2 - y1

                # Ignore small false positive boxes
                if box_w < 20.0 or box_h < 20.0:
                    continue

                # Select highest confidence
                if confidence > best_confidence:

                    center_x = (
                        x1 + x2
                    ) / 2.0

                    center_y = (
                        y1 + y2
                    ) / 2.0

                    best_confidence = confidence

                    best_detection = (
                        center_x,
                        center_y,
                        confidence
                    )

                    best_box = (
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2)
                    )

        # =========================================================
        # CAR DETECTED
        # =========================================================

        if best_detection is not None:

            cx, cy, confidence = best_detection

            x1, y1, x2, y2 = best_box

            # -----------------------------------------------------
            # Bounding box
            # -----------------------------------------------------

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            # -----------------------------------------------------
            # Center point
            # -----------------------------------------------------

            cv2.circle(
                annotated_frame,
                (int(cx), int(cy)),
                7,
                (0, 0, 255),
                -1
            )

            # -----------------------------------------------------
            # Label
            # -----------------------------------------------------

            label = (
                f'CAR {confidence:.2f}'
            )

            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 10, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # -----------------------------------------------------
            # Center coordinates
            # -----------------------------------------------------

            center_text = (
                f'Center: ({cx:.0f}, {cy:.0f})'
            )

            text_y = y2 + 30

            if text_y > annotated_frame.shape[0] - 10:
                text_y = annotated_frame.shape[0] - 10

            cv2.putText(
                annotated_frame,
                center_text,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            # -----------------------------------------------------
            # Log & Save Image
            # -----------------------------------------------------

            self.get_logger().info(
                f'CAR DETECTED | '
                f'center=({cx:.1f},{cy:.1f}) '
                f'confidence={confidence:.2f}',
                throttle_duration_sec=1.0
            )

            try:
                import os
                save_dir = os.path.dirname(self.save_image_path)
                if save_dir and not os.path.exists(save_dir):
                    os.makedirs(save_dir, exist_ok=True)

                cv2.imwrite(self.save_image_path, annotated_frame)

                self.get_logger().info(
                    f'Saved detection image to: {self.save_image_path}',
                    throttle_duration_sec=3.0
                )
            except Exception as e:
                self.get_logger().error(
                    f'Failed to save detection image: {e}'
                )

            # -----------------------------------------------------
            # Publish detection
            # -----------------------------------------------------

            detection_msg = Float32MultiArray()

            detection_msg.data = [
                1.0,
                float(cx),
                float(cy),
                float(confidence)
            ]

            self.detection_pub.publish(
                detection_msg
            )

        # =========================================================
        # NO CAR
        # =========================================================

        else:

            detection_msg = Float32MultiArray()

            detection_msg.data = [
                0.0,
                0.0,
                0.0,
                0.0
            ]

            self.detection_pub.publish(
                detection_msg
            )

            # -----------------------------------------------------
            # Display status
            # -----------------------------------------------------

            cv2.putText(
                annotated_frame,
                'NO CAR DETECTED',
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        # =========================================================
        # PUBLISH ANNOTATED IMAGE
        #
        # IMPORTANT:
        # We DON'T use cv2_to_imgmsg() here.
        # We construct the ROS Image manually.
        # =========================================================

        try:

            # Make sure memory layout is continuous
            annotated_frame = np.ascontiguousarray(
                annotated_frame,
                dtype=np.uint8
            )

            height, width, channels = (
                annotated_frame.shape
            )

            image_msg = Image()

            image_msg.header = msg.header

            image_msg.height = height
            image_msg.width = width

            image_msg.encoding = 'bgr8'

            image_msg.is_bigendian = 0

            image_msg.step = width * 3

            image_msg.data = (
                annotated_frame.tobytes()
            )

            self.image_pub.publish(
                image_msg
            )

        except Exception as e:

            self.get_logger().error(
                f'Annotated image publishing failed: '
                f'{type(e).__name__}: {repr(e)}'
            )


# =================================================================
# MAIN
# =================================================================

def main(args=None):

    rclpy.init(args=args)

    node = YOLOCarDetector()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':

    main()
    
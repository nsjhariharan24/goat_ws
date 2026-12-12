#!/usr/bin/env python3

"""
ROS 2 Autonomous Waypoint Navigation Node with YOLO Car Detection
-----------------------------------------------------------------

Flow:

1. Listen to /map.
2. Wait for map -> base_footprint TF.
3. Generate safe FPS search waypoints.
4. Order waypoints using Greedy TSP.
5. Navigate through search waypoints using Nav2.
6. Receive locked car position from /car_position.
7. Cancel current search waypoint.
8. Publish permanent target_car TF.
9. Calculate a safe stand-off pose 0.7 m from the car.
10. Navigate to the stand-off pose facing the car.
11. Enter CAR_REACHED state.

Car detection pipeline:

YOLO
  ↓
/car_detection
  ↓
car_depth_node
  ↓
7 measurements
  ↓
/car_position
  ↓
THIS NODE
"""

import math
from enum import Enum
from typing import List, Optional

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup

from rclpy.qos import (
    QoSProfile,
    QoSDurabilityPolicy,
    QoSReliabilityPolicy,
    QoSHistoryPolicy
)

from nav_msgs.msg import OccupancyGrid

from geometry_msgs.msg import (
    PoseStamped,
    Quaternion,
    TransformStamped,
    PointStamped
)

from visualization_msgs.msg import Marker, MarkerArray

from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus

import tf2_ros
from tf2_ros import TransformException, StaticTransformBroadcaster


# ==========================================================
# STATES
# ==========================================================

class State(Enum):

    WAITING_FOR_MAP = 1

    WAITING_FOR_TF = 2

    GENERATING_WAYPOINTS = 3

    NAVIGATING = 4

    APPROACHING_CAR = 5

    CAR_REACHED = 6


# ==========================================================
# YAW -> QUATERNION
# ==========================================================

def yaw_to_quaternion(yaw: float) -> Quaternion:

    q = Quaternion()

    q.x = 0.0
    q.y = 0.0

    q.z = math.sin(yaw / 2.0)

    q.w = math.cos(yaw / 2.0)

    return q


# ==========================================================
# AUTONOMOUS SEARCH NODE
# ==========================================================

class AutonomousSearchNode(Node):

    def __init__(self):

        super().__init__('autonomous_search_node')

        # ==================================================
        # PARAMETERS
        # ==================================================

        self.declare_parameter(
            'map_topic',
            '/map'
        )

        self.declare_parameter(
            'nav2_action',
            'navigate_to_pose'
        )

        self.declare_parameter(
            'robot_base_frame',
            'base_footprint'
        )

        self.declare_parameter(
            'map_frame',
            'map'
        )

        self.declare_parameter(
            'safety_margin_m',
            0.45
        )

        self.declare_parameter(
            'waypoint_spacing_m',
            1.5
        )

        self.declare_parameter(
            'waypoint_mode',
            'random'
        )

        self.declare_parameter(
            'num_waypoints',
            15
        )

        self.declare_parameter(
            'min_waypoint_distance_m',
            1.2
        )

        self.declare_parameter(
            'autostart_search',
            True
        )

        # ==================================================
        # CAR APPROACH PARAMETERS
        # ==================================================

        self.declare_parameter(
            'enable_object_detection',
            True
        )

        self.declare_parameter(
            'permanent_car_frame',
            'target_car'
        )

        self.declare_parameter(
            'approach_distance_m',
            0.7
        )

        # ==================================================
        # GET PARAMETERS
        # ==================================================

        self.map_topic = self.get_parameter(
            'map_topic'
        ).value

        self.nav2_action = self.get_parameter(
            'nav2_action'
        ).value

        self.robot_base_frame = self.get_parameter(
            'robot_base_frame'
        ).value

        self.map_frame = self.get_parameter(
            'map_frame'
        ).value

        self.safety_margin_m = float(
            self.get_parameter(
                'safety_margin_m'
            ).value
        )

        self.waypoint_spacing_m = float(
            self.get_parameter(
                'waypoint_spacing_m'
            ).value
        )

        self.waypoint_mode = str(
            self.get_parameter(
                'waypoint_mode'
            ).value
        ).lower()

        self.num_waypoints = int(
            self.get_parameter(
                'num_waypoints'
            ).value
        )

        self.min_waypoint_distance_m = float(
            self.get_parameter(
                'min_waypoint_distance_m'
            ).value
        )

        self.autostart_search = bool(
            self.get_parameter(
                'autostart_search'
            ).value
        )

        self.enable_object_detection = bool(
            self.get_parameter(
                'enable_object_detection'
            ).value
        )

        self.permanent_car_frame = str(
            self.get_parameter(
                'permanent_car_frame'
            ).value
        )

        self.approach_distance_m = float(
            self.get_parameter(
                'approach_distance_m'
            ).value
        )

        # ==================================================
        # CALLBACK GROUP
        # ==================================================

        self.cb_group = ReentrantCallbackGroup()

        # ==================================================
        # STATE VARIABLES
        # ==================================================

        self.state = State.WAITING_FOR_MAP

        self.map_data = None

        self.waypoints: List[PoseStamped] = []

        self.current_waypoint_idx = 0

        self.current_goal_handle = None

        self.is_navigating = False

        # ==================================================
        # CAR STATE
        # ==================================================

        self.car_detected = False

        self.car_pose_map: Optional[tuple] = None

        # True while we are waiting for the old waypoint
        # goal to finish cancellation before sending the
        # car approach goal.
        self.car_approach_pending = False

        # ==================================================
        # TF
        # ==================================================

        self.tf_buffer = tf2_ros.Buffer()

        self.tf_listener = tf2_ros.TransformListener(
            self.tf_buffer,
            self
        )

        self.static_tf_broadcaster = (
            StaticTransformBroadcaster(self)
        )

        # ==================================================
        # NAV2 ACTION CLIENT
        # ==================================================

        self.nav2_client = ActionClient(
            self,
            NavigateToPose,
            self.nav2_action,
            callback_group=self.cb_group
        )

        # ==================================================
        # WAYPOINT MARKER
        # ==================================================

        self.marker_pub = self.create_publisher(
            MarkerArray,
            '/search_waypoints',
            10
        )

        # ==================================================
        # CAR MARKER
        # ==================================================

        self.car_marker_pub = self.create_publisher(
            Marker,
            '/target_car_marker',
            10
        )

        # ==================================================
        # NEW CAR POSITION SUBSCRIBER
        #
        # Published by car_depth_node
        #
        # Message:
        # geometry_msgs/PointStamped
        #
        # frame_id = map
        # ==================================================

        self.car_position_sub = self.create_subscription(
            PointStamped,
            '/car_position',
            self.car_position_callback,
            10,
            callback_group=self.cb_group
        )

        # ==================================================
        # MAP QoS
        # ==================================================

        map_qos = QoSProfile(

            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,

            reliability=QoSReliabilityPolicy.RELIABLE,

            history=QoSHistoryPolicy.KEEP_LAST,

            depth=1
        )

        # ==================================================
        # MAP SUBSCRIBER
        # ==================================================

        self.map_sub = self.create_subscription(
            OccupancyGrid,
            self.map_topic,
            self.map_callback,
            map_qos,
            callback_group=self.cb_group
        )

        # ==================================================
        # CONTROL TIMER
        # ==================================================

        self.timer = self.create_timer(
            1.0,
            self.control_loop,
            callback_group=self.cb_group
        )

        # ==================================================
        # STARTUP MESSAGE
        # ==================================================

        self.get_logger().info(
            "============================================"
        )

        self.get_logger().info(
            "Autonomous Search Node Started"
        )

        self.get_logger().info(
            f"Waypoint Mode: {self.waypoint_mode}"
        )

        self.get_logger().info(
            f"Number of Waypoints: {self.num_waypoints}"
        )

        self.get_logger().info(
            f"Car Position Topic: /car_position"
        )

        self.get_logger().info(
            f"Car TF Frame: {self.permanent_car_frame}"
        )

        self.get_logger().info(
            f"Approach Distance: "
            f"{self.approach_distance_m:.2f} m"
        )

        self.get_logger().info(
            f"Waiting for map on '{self.map_topic}'..."
        )

        self.get_logger().info(
            "============================================"
        )

    # ======================================================
    # CAR POSITION CALLBACK
    # ======================================================

    def car_position_callback(
        self,
        msg: PointStamped
    ):
        """
        Receive the locked car position from car_depth_node.

        /car_position is expected to already be in the
        'map' frame.
        """

        # ----------------------------------------------
        # Detection disabled
        # ----------------------------------------------

        if not self.enable_object_detection:

            return

        # ----------------------------------------------
        # Ignore if already reached
        # ----------------------------------------------

        if self.state == State.CAR_REACHED:

            return

        # ----------------------------------------------
        # Ignore duplicate car position
        # ----------------------------------------------

        if self.car_detected:

            return

        # ----------------------------------------------
        # Check frame
        # ----------------------------------------------

        if msg.header.frame_id != self.map_frame:

            self.get_logger().warn(
                f"Received /car_position in frame "
                f"'{msg.header.frame_id}', expected "
                f"'{self.map_frame}'. Ignoring."
            )

            return

        # ----------------------------------------------
        # Extract position
        # ----------------------------------------------

        car_x = float(msg.point.x)

        car_y = float(msg.point.y)

        car_z = float(msg.point.z)

        # ----------------------------------------------
        # Lock position
        # ----------------------------------------------

        self.car_pose_map = (
            car_x,
            car_y,
            car_z
        )

        self.car_detected = True

        # ----------------------------------------------
        # Print
        # ----------------------------------------------

        self.get_logger().info(
            "============================================"
        )

        self.get_logger().info(
            "CAR POSITION RECEIVED"
        )

        self.get_logger().info(
            "Source: YOLO + D455 Depth + TF2"
        )

        self.get_logger().info(
            f"MAP X = {car_x:.3f} m"
        )

        self.get_logger().info(
            f"MAP Y = {car_y:.3f} m"
        )

        self.get_logger().info(
            f"MAP Z = {car_z:.3f} m"
        )

        self.get_logger().info(
            "============================================"
        )

        # ----------------------------------------------
        # Publish RViz marker
        # ----------------------------------------------

        self.publish_car_marker(
            car_x,
            car_y,
            car_z
        )

        # ----------------------------------------------
        # Start approach
        # ----------------------------------------------

        self.trigger_car_approach()

    # ======================================================
    # CAR MARKER
    # ======================================================

    def publish_car_marker(
        self,
        x: float,
        y: float,
        z: float
    ):

        marker = Marker()

        marker.header.frame_id = self.map_frame

        marker.header.stamp = (
            self.get_clock().now().to_msg()
        )

        marker.ns = "detected_car"

        marker.id = 999

        marker.type = Marker.SPHERE

        marker.action = Marker.ADD

        marker.pose.position.x = x

        marker.pose.position.y = y

        # Put marker slightly above ground
        marker.pose.position.z = z + 0.3

        marker.pose.orientation.w = 1.0

        marker.scale.x = 0.6

        marker.scale.y = 0.6

        marker.scale.z = 0.6

        marker.color.r = 1.0

        marker.color.g = 0.0

        marker.color.b = 0.0

        marker.color.a = 0.95

        self.car_marker_pub.publish(
            marker
        )

    # ======================================================
    # TRIGGER CAR APPROACH
    # ======================================================

    def trigger_car_approach(self):
        """
        Stop search navigation and prepare a car approach.

        If a search goal is active:
            cancel it first.

        Once cancellation is complete:
            calculate approach pose
            send Nav2 goal.
        """

        if self.car_pose_map is None:

            return

        # ----------------------------------------------
        # Already approaching/reached
        # ----------------------------------------------

        if self.state in [
            State.APPROACHING_CAR,
            State.CAR_REACHED
        ]:

            return

        # ----------------------------------------------
        # Change state immediately
        # ----------------------------------------------

        self.state = State.APPROACHING_CAR

        # ----------------------------------------------
        # Active Nav2 search goal
        # ----------------------------------------------

        if (
            self.current_goal_handle is not None
            and self.is_navigating
        ):

            self.get_logger().info(
                "============================================"
            )

            self.get_logger().info(
                "CAR DETECTED DURING SEARCH"
            )

            self.get_logger().info(
                "Cancelling current search waypoint..."
            )

            self.get_logger().info(
                "============================================"
            )

            self.car_approach_pending = True

            try:

                cancel_future = (
                    self.current_goal_handle
                    .cancel_goal_async()
                )

                cancel_future.add_done_callback(
                    self.cancel_search_goal_callback
                )

            except Exception as e:

                self.get_logger().warn(
                    f"Error cancelling search goal: {e}"
                )

                self.is_navigating = False

                self.current_goal_handle = None

                self.car_approach_pending = False

                self.send_car_approach_goal()

            return

        # ----------------------------------------------
        # No active goal
        # ----------------------------------------------

        self.is_navigating = False

        self.current_goal_handle = None

        self.send_car_approach_goal()

    # ======================================================
    # CANCEL SEARCH GOAL CALLBACK
    # ======================================================

    def cancel_search_goal_callback(
        self,
        future
    ):

        try:

            cancel_response = future.result()

            self.get_logger().info(
                "Search waypoint cancellation completed."
            )

        except Exception as e:

            self.get_logger().warn(
                f"Search goal cancellation error: {e}"
            )

        self.is_navigating = False

        self.current_goal_handle = None

        self.car_approach_pending = False

        # ----------------------------------------------
        # Now calculate and send car approach
        # ----------------------------------------------

        if (
            self.car_detected
            and self.car_pose_map is not None
            and self.state == State.APPROACHING_CAR
        ):

            self.send_car_approach_goal()

    # ======================================================
    # CALCULATE + SEND CAR APPROACH
    # ======================================================

    def send_car_approach_goal(self):
        """
        Calculate a 0.7 m stand-off pose from the car
        and send it to Nav2.
        """

        if self.car_pose_map is None:

            return

        if self.state != State.APPROACHING_CAR:

            return

        car_x, car_y, car_z = (
            self.car_pose_map
        )

        # ----------------------------------------------
        # Get current robot position
        # ----------------------------------------------

        try:

            t = self.tf_buffer.lookup_transform(

                self.map_frame,

                self.robot_base_frame,

                rclpy.time.Time(),

                timeout=rclpy.duration.Duration(
                    seconds=1.0
                )
            )

            robot_x = (
                t.transform.translation.x
            )

            robot_y = (
                t.transform.translation.y
            )

        except TransformException as e:

            self.get_logger().warn(
                "Could not get robot pose for "
                f"approach calculation: {e}"
            )

            # Try again on next control cycle
            return

        # ----------------------------------------------
        # Vector from car to robot
        # ----------------------------------------------

        dx = robot_x - car_x

        dy = robot_y - car_y

        dist = math.hypot(
            dx,
            dy
        )

        # ----------------------------------------------
        # Safety check
        # ----------------------------------------------

        if dist < 0.01:

            ux = 1.0
            uy = 0.0

        else:

            ux = dx / dist
            uy = dy / dist

        # ----------------------------------------------
        # Stand-off position
        #
        # Car
        #   ↑
        #   |
        # 0.7 m
        #   |
        # Robot
        # ----------------------------------------------

        approach_x = (
            car_x
            + ux * self.approach_distance_m
        )

        approach_y = (
            car_y
            + uy * self.approach_distance_m
        )

        # ----------------------------------------------
        # Orientation toward car
        # ----------------------------------------------

        facing_yaw = math.atan2(
            car_y - approach_y,
            car_x - approach_x
        )

        # ----------------------------------------------
        # Create goal
        # ----------------------------------------------

        approach_pose = PoseStamped()

        approach_pose.header.frame_id = (
            self.map_frame
        )

        approach_pose.header.stamp = (
            self.get_clock().now().to_msg()
        )

        approach_pose.pose.position.x = (
            approach_x
        )

        approach_pose.pose.position.y = (
            approach_y
        )

        approach_pose.pose.position.z = 0.0

        approach_pose.pose.orientation = (
            yaw_to_quaternion(facing_yaw)
        )

        # ----------------------------------------------
        # Log
        # ----------------------------------------------

        self.get_logger().info(
            "============================================"
        )

        self.get_logger().info(
            "CAR APPROACH"
        )

        self.get_logger().info(
            f"Car position: "
            f"[{car_x:.3f}, {car_y:.3f}]"
        )

        self.get_logger().info(
            f"Robot position: "
            f"[{robot_x:.3f}, {robot_y:.3f}]"
        )

        self.get_logger().info(
            f"Approach position: "
            f"[{approach_x:.3f}, {approach_y:.3f}]"
        )

        self.get_logger().info(
            f"Stand-off distance: "
            f"{self.approach_distance_m:.2f} m"
        )

        self.get_logger().info(
            f"Facing yaw: "
            f"{math.degrees(facing_yaw):.1f} deg"
        )

        self.get_logger().info(
            "============================================"
        )

        # ----------------------------------------------
        # Send
        # ----------------------------------------------

        self.send_nav2_goal(
            approach_pose
        )

    # ======================================================
    # PUBLISH PERMANENT CAR TF
    # ======================================================

    def publish_car_tf(self):

        if self.car_pose_map is None:

            return

        car_x, car_y, car_z = (
            self.car_pose_map
        )

        static_tf = TransformStamped()

        static_tf.header.stamp = (
            self.get_clock().now().to_msg()
        )

        static_tf.header.frame_id = (
            self.map_frame
        )

        static_tf.child_frame_id = (
            self.permanent_car_frame
        )

        static_tf.transform.translation.x = (
            car_x
        )

        static_tf.transform.translation.y = (
            car_y
        )

        static_tf.transform.translation.z = (
            car_z
        )

        static_tf.transform.rotation.x = 0.0

        static_tf.transform.rotation.y = 0.0

        static_tf.transform.rotation.z = 0.0

        static_tf.transform.rotation.w = 1.0

        self.static_tf_broadcaster.sendTransform(
            static_tf
        )

    # ======================================================
    # MAP CALLBACK
    # ======================================================

    def map_callback(
        self,
        msg: OccupancyGrid
    ):

        if self.map_data is None:

            self.map_data = msg

            self.get_logger().info(
                f"Received /map! "
                f"Grid shape: "
                f"{msg.info.width}x"
                f"{msg.info.height}, "
                f"resolution: "
                f"{msg.info.resolution:.3f} m/cell"
            )

    # ======================================================
    # GENERATE SEARCH WAYPOINTS
    # ======================================================

    def generate_search_waypoints(self):

        if self.map_data is None:

            return

        self.state = State.GENERATING_WAYPOINTS

        self.get_logger().info(
            "Generating safe free-space waypoints "
            f"for visual coverage "
            f"(Mode: {self.waypoint_mode})..."
        )

        # ----------------------------------------------
        # Occupancy grid
        # ----------------------------------------------

        grid = np.array(
            self.map_data.data,
            dtype=np.int8
        ).reshape(
            (
                self.map_data.info.height,
                self.map_data.info.width
            )
        )

        res = self.map_data.info.resolution

        origin_x = (
            self.map_data.info.origin.position.x
        )

        origin_y = (
            self.map_data.info.origin.position.y
        )

        # ----------------------------------------------
        # Safety margin
        # ----------------------------------------------

        margin_cells = int(
            math.ceil(
                self.safety_margin_m / res
            )
        )

        # ----------------------------------------------
        # Occupied + unknown cells
        # ----------------------------------------------

        obstacle_mask = (
            grid != 0
        )

        # ----------------------------------------------
        # Dilate obstacles
        # ----------------------------------------------

        dilated_obstacles = np.zeros_like(
            obstacle_mask,
            dtype=bool
        )

        for dy in range(
            -margin_cells,
            margin_cells + 1
        ):

            for dx in range(
                -margin_cells,
                margin_cells + 1
            ):

                if (
                    dx * dx
                    + dy * dy
                    <= margin_cells * margin_cells
                ):

                    shifted = np.roll(
                        obstacle_mask,
                        (dy, dx),
                        axis=(0, 1)
                    )

                    dilated_obstacles |= (
                        shifted
                    )

        # ----------------------------------------------
        # Find free cells
        # ----------------------------------------------

        height, width = grid.shape

        free_cells = []

        for r in range(
            margin_cells,
            height - margin_cells
        ):

            for c in range(
                margin_cells,
                width - margin_cells
            ):

                if (
                    grid[r, c] == 0
                    and not dilated_obstacles[r, c]
                ):

                    wx = (
                        origin_x
                        + (c + 0.5) * res
                    )

                    wy = (
                        origin_y
                        + (r + 0.5) * res
                    )

                    free_cells.append(
                        (wx, wy)
                    )

        # ----------------------------------------------
        # Fallback
        # ----------------------------------------------

        if not free_cells:

            self.get_logger().warn(
                "No cells in free space with "
                "current safety margin. "
                "Falling back to raw free space..."
            )

            for r in range(
                1,
                height - 1
            ):

                for c in range(
                    1,
                    width - 1
                ):

                    if grid[r, c] == 0:

                        wx = (
                            origin_x
                            + (c + 0.5) * res
                        )

                        wy = (
                            origin_y
                            + (r + 0.5) * res
                        )

                        free_cells.append(
                            (wx, wy)
                        )

        # ----------------------------------------------
        # No free cells
        # ----------------------------------------------

        if not free_cells:

            self.get_logger().error(
                "Map contains zero free cells! "
                "Cannot generate waypoints."
            )

            return

        # ----------------------------------------------
        # Current robot position
        # ----------------------------------------------

        robot_x = 0.0

        robot_y = 0.0

        try:

            t = self.tf_buffer.lookup_transform(

                self.map_frame,

                self.robot_base_frame,

                rclpy.time.Time(),

                timeout=rclpy.duration.Duration(
                    seconds=1.0
                )
            )

            robot_x = (
                t.transform.translation.x
            )

            robot_y = (
                t.transform.translation.y
            )

            self.get_logger().info(
                f"Current robot position in map: "
                f"[{robot_x:.2f}, {robot_y:.2f}]"
            )

        except TransformException as e:

            self.get_logger().warn(
                f"Could not transform "
                f"'{self.robot_base_frame}' "
                f"to '{self.map_frame}': {e}"
            )

        selected_coords = []

        # ==================================================
        # FPS MODE
        # ==================================================

        if self.waypoint_mode in [
            'random',
            'coverage',
            'fps'
        ]:

            cells_arr = np.array(
                free_cells
            )

            robot_pt = np.array(
                [
                    robot_x,
                    robot_y
                ]
            )

            min_dists = np.hypot(

                cells_arr[:, 0]
                - robot_pt[0],

                cells_arr[:, 1]
                - robot_pt[1]
            )

            # First farthest point
            first_idx = np.argmax(
                min_dists
            )

            selected_coords.append(
                tuple(
                    cells_arr[first_idx]
                )
            )

            d1 = np.hypot(

                cells_arr[:, 0]
                - cells_arr[first_idx, 0],

                cells_arr[:, 1]
                - cells_arr[first_idx, 1]
            )

            min_dists = np.minimum(
                min_dists,
                d1
            )

            # ------------------------------------------
            # Continue FPS
            # ------------------------------------------

            while (
                len(selected_coords)
                < self.num_waypoints
                and len(selected_coords)
                < len(free_cells)
            ):

                valid_mask = (
                    min_dists
                    >= self.min_waypoint_distance_m
                )

                if np.any(valid_mask):

                    masked_dists = np.where(
                        valid_mask,
                        min_dists,
                        -1.0
                    )

                    next_idx = np.argmax(
                        masked_dists
                    )

                else:

                    next_idx = np.argmax(
                        min_dists
                    )

                if (
                    min_dists[next_idx]
                    <= 0.05
                ):

                    break

                next_pt = tuple(
                    cells_arr[next_idx]
                )

                selected_coords.append(
                    next_pt
                )

                d_next = np.hypot(

                    cells_arr[:, 0]
                    - next_pt[0],

                    cells_arr[:, 1]
                    - next_pt[1]
                )

                min_dists = np.minimum(
                    min_dists,
                    d_next
                )

            self.get_logger().info(
                f"Generated "
                f"{len(selected_coords)} "
                f"Farthest-Point Sampling "
                f"(FPS) waypoints for "
                f"uniform visual search."
            )

        # ==================================================
        # GRID MODE
        # ==================================================

        else:

            step_cells = max(
                1,
                int(
                    round(
                        self.waypoint_spacing_m
                        / res
                    )
                )
            )

            grid_coords = []

            for r in range(
                margin_cells,
                height - margin_cells,
                step_cells
            ):

                for c in range(
                    margin_cells,
                    width - margin_cells,
                    step_cells
                ):

                    if (
                        grid[r, c] == 0
                        and not dilated_obstacles[r, c]
                    ):

                        wx = (
                            origin_x
                            + (c + 0.5) * res
                        )

                        wy = (
                            origin_y
                            + (r + 0.5) * res
                        )

                        grid_coords.append(
                            (wx, wy)
                        )

            selected_coords = grid_coords

            self.get_logger().info(
                f"Generated "
                f"{len(selected_coords)} "
                f"grid safe search waypoints."
            )

        # ==================================================
        # GREEDY TSP ORDERING
        # ==================================================

        ordered_pts = []

        curr_x = robot_x

        curr_y = robot_y

        pts_remaining = list(
            selected_coords
        )

        while pts_remaining:

            best_idx = min(

                range(
                    len(pts_remaining)
                ),

                key=lambda i:
                math.hypot(

                    pts_remaining[i][0]
                    - curr_x,

                    pts_remaining[i][1]
                    - curr_y
                )
            )

            best_pt = pts_remaining.pop(
                best_idx
            )

            ordered_pts.append(
                best_pt
            )

            curr_x = best_pt[0]

            curr_y = best_pt[1]

        # ==================================================
        # BUILD POSES
        # ==================================================

        self.waypoints = []

        for i in range(
            len(ordered_pts)
        ):

            wx, wy = ordered_pts[i]

            if (
                i
                < len(ordered_pts) - 1
            ):

                nx, ny = ordered_pts[
                    i + 1
                ]

                yaw = math.atan2(
                    ny - wy,
                    nx - wx
                )

            else:

                yaw = math.atan2(
                    0.0 - wy,
                    0.0 - wx
                )

            pose = PoseStamped()

            pose.header.frame_id = (
                self.map_frame
            )

            pose.header.stamp = (
                self.get_clock()
                .now()
                .to_msg()
            )

            pose.pose.position.x = wx

            pose.pose.position.y = wy

            pose.pose.position.z = 0.0

            pose.pose.orientation = (
                yaw_to_quaternion(yaw)
            )

            self.waypoints.append(
                pose
            )

        self.current_waypoint_idx = 0

        self.publish_waypoint_markers()

        self.state = State.NAVIGATING

        self.get_logger().info(
            "Search waypoint generation complete."
        )

    # ======================================================
    # WAYPOINT MARKERS
    # ======================================================

    def publish_waypoint_markers(self):

        marker_array = MarkerArray()

        for idx, pose in enumerate(
            self.waypoints
        ):

            marker = Marker()

            marker.header.frame_id = (
                self.map_frame
            )

            marker.header.stamp = (
                self.get_clock()
                .now()
                .to_msg()
            )

            marker.ns = (
                "search_waypoints"
            )

            marker.id = idx

            marker.type = Marker.ARROW

            marker.action = Marker.ADD

            marker.pose = pose.pose

            marker.scale.x = 0.45

            marker.scale.y = 0.1

            marker.scale.z = 0.1

            marker.color.r = 0.0

            marker.color.g = 1.0

            marker.color.b = 0.2

            marker.color.a = 0.95

            marker_array.markers.append(
                marker
            )

        self.marker_pub.publish(
            marker_array
        )

    # ======================================================
    # CONTROL LOOP
    # ======================================================

    def control_loop(self):

        # ==================================================
        # WAITING FOR MAP
        # ==================================================

        if self.state == State.WAITING_FOR_MAP:

            if self.map_data is not None:

                self.get_logger().info(
                    "Map received! "
                    "Checking robot TF transform "
                    "('map' -> 'base_footprint')..."
                )

                self.state = (
                    State.WAITING_FOR_TF
                )

            return

        # ==================================================
        # WAITING FOR TF
        # ==================================================

        if self.state == State.WAITING_FOR_TF:

            try:

                if self.tf_buffer.can_transform(

                    self.map_frame,

                    self.robot_base_frame,

                    rclpy.time.Time()
                ):

                    self.get_logger().info(
                        "Robot TF localization active! "
                        "Generating search waypoints..."
                    )

                    self.generate_search_waypoints()

                else:

                    self.get_logger().info(
                        "Waiting for "
                        "'map' -> 'base_footprint' "
                        "transform..."
                    )

            except Exception as e:

                self.get_logger().warn(
                    f"TF check error: {e}"
                )

            return

        # ==================================================
        # REPUBLISH WAYPOINT MARKERS
        # ==================================================

        if self.waypoints:

            self.publish_waypoint_markers()

        # ==================================================
        # REPUBLISH CAR MARKER + TF
        # ==================================================

        if self.car_pose_map is not None:

            self.publish_car_marker(

                self.car_pose_map[0],

                self.car_pose_map[1],

                self.car_pose_map[2]
            )

            self.publish_car_tf()

        # ==================================================
        # CAR APPROACH STATE
        # ==================================================

        if self.state == State.APPROACHING_CAR:

            # If approach has not been sent yet because
            # we were waiting for search goal cancellation,
            # wait here.
            if self.car_approach_pending:

                return

            # If no active navigation and car is detected,
            # try sending the approach goal.
            if (
                self.car_detected
                and not self.is_navigating
                and self.car_pose_map is not None
            ):

                self.send_car_approach_goal()

            return

        # ==================================================
        # CAR REACHED
        # ==================================================

        if self.state == State.CAR_REACHED:

            return

        # ==================================================
        # NAVIGATING SEARCH WAYPOINTS
        # ==================================================

        if (
            self.state == State.NAVIGATING
            and not self.is_navigating
            and not self.car_detected
            and self.autostart_search
        ):

            if (
                self.current_waypoint_idx
                < len(self.waypoints)
            ):

                target_pose = (
                    self.waypoints[
                        self.current_waypoint_idx
                    ]
                )

                self.current_waypoint_idx += 1

                self.get_logger().info(

                    f"Dispatching Search "
                    f"Waypoint "
                    f"{self.current_waypoint_idx}/"
                    f"{len(self.waypoints)}: "
                    f"["
                    f"{target_pose.pose.position.x:.2f}, "
                    f"{target_pose.pose.position.y:.2f}"
                    f"]"
                )

                self.send_nav2_goal(
                    target_pose
                )

            else:

                self.get_logger().info(
                    "All waypoints visited! "
                    "Generating new set of "
                    "search waypoints..."
                )

                self.generate_search_waypoints()

    # ======================================================
    # SEND NAV2 GOAL
    # ======================================================

    def send_nav2_goal(
        self,
        pose: PoseStamped
    ):

        if not self.nav2_client.wait_for_server(
            timeout_sec=3.0
        ):

            self.get_logger().error(
                "Nav2 action server "
                "'navigate_to_pose' is NOT available! "
                "Is Nav2 running?"
            )

            self.is_navigating = False

            return

        goal_msg = NavigateToPose.Goal()

        goal_msg.pose = pose

        self.is_navigating = True

        send_goal_future = (
            self.nav2_client.send_goal_async(

                goal_msg,

                feedback_callback=(
                    self.feedback_callback
                )
            )
        )

        send_goal_future.add_done_callback(
            self.goal_response_callback
        )

    # ======================================================
    # NAV2 GOAL RESPONSE
    # ======================================================

    def goal_response_callback(
        self,
        future
    ):

        try:

            goal_handle = future.result()

            if not goal_handle.accepted:

                self.get_logger().warn(
                    "Goal was rejected by "
                    "Nav2 action server."
                )

                self.is_navigating = False

                # If this was the car approach goal,
                # remain in APPROACHING_CAR so control_loop
                # can retry.
                return

            self.current_goal_handle = (
                goal_handle
            )

            self.get_logger().info(
                "Goal accepted by Nav2. "
                "Navigating..."
            )

            # ------------------------------------------------
            # Important race-condition protection
            #
            # Car can be detected while a search goal is
            # still waiting for Nav2 to accept it.
            #
            # If that happened, immediately cancel this
            # newly accepted search goal.
            # ------------------------------------------------

            if (
                self.car_detected
                and self.state
                == State.APPROACHING_CAR
                and self.car_approach_pending
            ):

                self.get_logger().info(
                    "A search goal was accepted after "
                    "car detection. Cancelling it now..."
                )

                cancel_future = (
                    goal_handle.cancel_goal_async()
                )

                cancel_future.add_done_callback(
                    self.cancel_search_goal_callback
                )

                return

            # ------------------------------------------------
            # Normal result handling
            # ------------------------------------------------

            get_result_future = (
                goal_handle.get_result_async()
            )

            get_result_future.add_done_callback(
                self.goal_result_callback
            )

        except Exception as e:

            self.get_logger().error(
                f"Error handling goal response: {e}"
            )

            self.is_navigating = False

    # ======================================================
    # NAV2 FEEDBACK
    # ======================================================

    def feedback_callback(
        self,
        feedback_msg
    ):

        # Feedback can be used later for progress monitoring.
        pass

    # ======================================================
    # NAV2 GOAL RESULT
    # ======================================================

    def goal_result_callback(
        self,
        future
    ):

        try:

            result = future.result()

            status = result.status

            # ----------------------------------------------
            # Save current state before clearing handle
            # ----------------------------------------------

            current_state = self.state

            self.is_navigating = False

            self.current_goal_handle = None

            # ==================================================
            # CAR APPROACH RESULT
            # ==================================================

            if (
                current_state
                == State.APPROACHING_CAR
            ):

                if (
                    status
                    == GoalStatus.STATUS_SUCCEEDED
                ):

                    self.state = (
                        State.CAR_REACHED
                    )

                    self.get_logger().info(
                        "============================================"
                    )

                    self.get_logger().info(
                        "SUCCESS!"
                    )

                    self.get_logger().info(
                        "ROBOT REACHED THE CAR"
                    )

                    self.get_logger().info(
                        f"STOPPED AT APPROX "
                        f"{self.approach_distance_m:.2f} m"
                    )

                    self.get_logger().info(
                        "CAR_REACHED STATE"
                    )

                    self.get_logger().info(
                        "============================================"
                    )

                elif (
                    status
                    == GoalStatus.STATUS_CANCELED
                ):

                    self.get_logger().warn(
                        "Car approach goal was cancelled."
                    )

                else:

                    self.get_logger().warn(
                        "Car approach goal ended "
                        f"with status code: {status}"
                    )

                return

            # ==================================================
            # SEARCH WAYPOINT RESULT
            # ==================================================

            if (
                status
                == GoalStatus.STATUS_SUCCEEDED
            ):

                self.get_logger().info(
                    f"Waypoint "
                    f"{self.current_waypoint_idx} "
                    f"REACHED successfully!"
                )

            elif (
                status
                == GoalStatus.STATUS_CANCELED
            ):

                self.get_logger().info(
                    "Search waypoint cancelled."
                )

            else:

                self.get_logger().warn(
                    f"Waypoint goal ended "
                    f"with status code: {status}"
                )

        except Exception as e:

            self.get_logger().error(
                f"Error handling goal result: {e}"
            )

            self.is_navigating = False

            self.current_goal_handle = None


# ==========================================================
# MAIN
# ==========================================================

def main(args=None):

    rclpy.init(
        args=args
    )

    node = AutonomousSearchNode()

    executor = (
        rclpy.executors.MultiThreadedExecutor()
    )

    executor.add_node(
        node
    )

    try:

        executor.spin()

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':

    main()
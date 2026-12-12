
#!/usr/bin/env python3

from launch.actions import reset_launch_configurations
import rclpy
from rclpy.node import Node

import math
import threading
import time
import tkinter as tk
import queue

from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped

from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus


class RestaurantNavigation(Node):

    def __init__(self, root):

        super().__init__('restaurant_navigation')

        # Tkinter root window (created on main thread)
        self.root = root

        # Thread-safe communication between ROS and GUI
        self.gui_queue = queue.Queue()

        self.popup = None
        self.countdown_label = None
        self.busy = False
        self.returning_to_kitchen = False

        # Nav2 action client
        self.nav_client = ActionClient(
            self,
            NavigateToPose,
            'navigate_to_pose'
        )

        # Subscribe to restaurant orders
        self.subscription = self.create_subscription(
            String,
            '/restaurant/order',
            self.order_callback,
            10
        )

        # Waypoint coordinates (x, y, yaw)
        self.locations = {

            'home': (0.00, 0.00, 0.0000),

            'kitchen': (1.50, 1.50, 0.7854),

            'table1': (-1.50, -1.50, -2.3562),

            'table2': (1.50, -1.50, -0.7854),

            'table3': (-1.50, 1.50, 2.3562)
        }

        # Navigation variables
        self.sequence = []
        self.current_step = 0
        self.busy = False

        # Confirmation variables
        self.waiting_confirmation = False
        self.confirmation_event = None
        self.confirmation_deadline = None

        # Check confirmation every 0.1 seconds
        self.confirmation_timer = self.create_timer(
            0.1,
            self.check_confirmation
        )

        self.get_logger().info(
            "Restaurant Navigation System Ready"
        )

    # -----------------------------------------
    # 1. RECEIVE ORDER
    # -----------------------------------------

    def order_callback(self, msg):

        if self.busy:
            self.get_logger().warning(
                "Robot is busy. Order ignored."
            )
            return

        table = msg.data

        if table not in [
            'table1',
            'table2',
            'table3'
        ]:
            self.get_logger().error(
                "Invalid table order"
            )
            return

        self.get_logger().info(
            f"New order received for {table}"
        )

        self.sequence = [
            'kitchen',
            table,
            'home'
        ]

        self.current_step = 0
        self.busy = True

        self.get_logger().info(
            "Starting food delivery..."
        )

        self.navigate_next()

    # -----------------------------------------
    # 2. NAVIGATE TO NEXT LOCATION
    # -----------------------------------------

    def navigate_next(self):

        if self.current_step >= len(self.sequence):

            self.get_logger().info(
                "Food delivery completed!"
            )

            self.get_logger().info(
                "Robot returned to HOME."
            )

            self.busy = False
            return

        location = self.sequence[self.current_step]

        self.get_logger().info(
            f"Moving to {location}"
        )

        if not self.nav_client.server_is_ready():

            self.get_logger().info(
                "Waiting for Nav2 action server..."
            )

            self.nav_client.wait_for_server()

        x, y, yaw = self.locations[location]

        goal = NavigateToPose.Goal()

        goal.pose = PoseStamped()

        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = (
            self.get_clock().now().to_msg()
        )

        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y
        goal.pose.pose.position.z = 0.0

        # Convert yaw to quaternion
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        future = self.nav_client.send_goal_async(goal)

        future.add_done_callback(
            self.goal_response_callback
        )

    # -----------------------------------------
    # 3. CHECK GOAL ACCEPTANCE
    # -----------------------------------------

    def goal_response_callback(self, future):

        goal_handle = future.result()

        if not goal_handle.accepted:

            self.get_logger().error(
                "Navigation goal rejected!"
            )

            self.busy = False
            return

        self.get_logger().info(
            "Navigation goal accepted."
        )

        result_future = goal_handle.get_result_async()

        result_future.add_done_callback(
            self.navigation_result_callback
        )

    # -----------------------------------------
    # 4. NAVIGATION RESULT
    # -----------------------------------------

    def navigation_result_callback(self, future):

        result = future.result()

        if result.status != GoalStatus.STATUS_SUCCEEDED:

            self.get_logger().error(
                "Navigation failed!"
            )

            self.busy = False
            return

        location = self.sequence[self.current_step]

        self.get_logger().info(
            f"Successfully reached {location}"
        )

        # HOME does not require confirmation
        if location == 'home':

            self.current_step += 1
            self.navigate_next()
            return
        # Returning to kitchen after table confirmation timeout
        if location == 'kitchen' and self.returning_to_kitchen:

            self.get_logger().info(
                "Reached KITCHEN. Returning to HOME without confirmation."
            )

            self.returning_to_kitchen = False

            self.current_step += 1
            self.navigate_next()
            return

        # Kitchen and customer table require confirmation
        self.show_confirmation(location)

    # -----------------------------------------
    # 5. REQUEST CONFIRMATION GUI
    # -----------------------------------------

    def show_confirmation(self, location):

        self.waiting_confirmation = True

        self.confirmation_event = threading.Event()

        self.confirmation_deadline = time.monotonic() + 10.0

        self.get_logger().info(
            f"Waiting for confirmation at {location}"
        )

        # Send GUI request to Tkinter main thread
        self.gui_queue.put((
            'show',
            location,
            self.confirmation_event,
            self.confirmation_deadline
        ))

    # -----------------------------------------
    # 6. CREATE POPUP ON MAIN THREAD
    # -----------------------------------------

    def create_confirmation_popup(
        self,
        location,
        event,
        deadline
    ):

        # Close any previous popup
        self.close_confirmation_popup()

        self.popup = tk.Toplevel(self.root)

        self.popup.title("French Door Cafe")
        self.popup.geometry("350x200")
        self.popup.resizable(False, False)

        self.popup.attributes('-topmost', True)

        title = tk.Label(
            self.popup,
            text=f"Confirmation Required\n\nLocation: {location.upper()}",
            font=("Arial", 14, "bold")
        )

        title.pack(pady=15)

        self.countdown_label = tk.Label(
            self.popup,
            text="Time remaining: 10 seconds",
            font=("Arial", 11)
        )

        self.countdown_label.pack(pady=5)

        confirm_button = tk.Button(
            self.popup,
            text="CONFIRM",
            font=("Arial", 14, "bold"),
            bg="green",
            fg="white",
            width=15,
            height=2,
            command=lambda: self.confirm_task(event, deadline)
        )

        confirm_button.pack(pady=10)

        # Prevent closing without confirmation
        self.popup.protocol(
            "WM_DELETE_WINDOW",
            lambda: None
        )

        self.popup.lift()

        def update_countdown():

            if self.popup is None:
                return

            remaining = max(
                0,
                math.ceil(deadline - time.monotonic())
            )

            self.countdown_label.config(
                text=f"Time remaining: {remaining} seconds"
            )

            if remaining > 0:
                self.popup.after(
                    200,
                    update_countdown
                )

        update_countdown()

    # -----------------------------------------
    # 7. CONFIRM BUTTON
    # -----------------------------------------

    def confirm_task(self, event, deadline):

        # Accept confirmation only within 10 seconds
        if time.monotonic() < deadline:

            event.set()

            self.close_confirmation_popup()

    # -----------------------------------------
    # 8. CLOSE POPUP (GUI THREAD)
    # -----------------------------------------

    def close_confirmation_popup(self):

        if self.popup is not None:

            self.popup.destroy()

            self.popup = None
            self.countdown_label = None

    # -----------------------------------------
    # 9. PROCESS GUI QUEUE (MAIN THREAD)
    # -----------------------------------------

    def process_gui_queue(self):

        try:

            while True:

                command = self.gui_queue.get_nowait()

                if command[0] == 'show':

                    _, location, event, deadline = command

                    self.create_confirmation_popup(
                        location,
                        event,
                        deadline
                    )

                elif command[0] == 'close':

                    self.close_confirmation_popup()

        except queue.Empty:
            pass

        # Check queue again after 100 ms
        if self.root.winfo_exists():

            self.root.after(
                100,
                self.process_gui_queue
            )

    # -----------------------------------------
    # 10. CHECK CONFIRMATION / TIMEOUT
    # -----------------------------------------

    def check_confirmation(self):

        if not self.waiting_confirmation:
            return

        now = time.monotonic()

        # Confirmation received within 10 seconds
        if (
            self.confirmation_event.is_set()
            and now < self.confirmation_deadline
        ):

            self.waiting_confirmation = False

            self.gui_queue.put(('close',))

            location = self.sequence[self.current_step]

            self.get_logger().info(
                f"Confirmation received at {location}"
            )

            self.current_step += 1

            self.navigate_next()

            return

        # Timeout
        if now >= self.confirmation_deadline:

            self.waiting_confirmation = False

            location = self.sequence[self.current_step]

            self.get_logger().warning(
                f"Confirmation timeout at {location}!"
            )

            self.gui_queue.put(('close',))

            # Handle timeout based on current location
            if location == 'kitchen':

                # Scenario 3(a): Kitchen timeout -> HOME
                self.get_logger().warning(
                    "Kitchen confirmation timeout. Returning HOME."
                )

                self.returning_to_kitchen = False
                self.sequence = ['home']

            else:

                # Scenario 3(b): Table timeout -> KITCHEN -> HOME
                self.get_logger().warning(
                    "Table confirmation timeout. Returning to KITCHEN first."
                )

                self.returning_to_kitchen = True
                self.sequence = ['kitchen', 'home']

            self.current_step = 0

            self.navigate_next()


# -----------------------------------------
# MAIN FUNCTION
# -----------------------------------------

def main(args=None):

    rclpy.init(args=args)

    # Create Tkinter on the MAIN THREAD
    root = tk.Tk()
    root.withdraw()

    node = RestaurantNavigation(root)

    # Run ROS 2 in a background thread
    ros_thread = threading.Thread(
        target=rclpy.spin,
        args=(node,),
        daemon=True
    )

    ros_thread.start()

    # Process GUI queue on the MAIN THREAD
    root.after(
        100,
        node.process_gui_queue
    )

    try:

        root.mainloop()

    except KeyboardInterrupt:
        pass

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

        root.destroy()


if __name__ == '__main__':
    main()

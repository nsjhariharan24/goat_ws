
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
        self.popup_cancel_button = None

        # Persistent order-control popup (available during navigation)
        self.control_popup = None
        self.control_cancel_button = None
        self.table_cancel_buttons = {}
        self.table_cancel_queue = queue.Queue()

        self.ordered_tables = []
        self.cancelled_tables = set()
        self.table_cancel_in_progress = None

        self.busy = False
        self.returning_to_kitchen = False

        # Nav2 cancellation state
        self.active_goal_handle = None
        self.active_location = None
        self.goal_request_pending = False
        self.cancel_request_event = threading.Event()
        self.cancel_in_progress = False
        self.cancel_return_sequence = []
        self.cancel_returning_to_kitchen = False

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

            # Same physical waypoint, used for the final kitchen return
            # so it does not trigger the initial kitchen confirmation.
            'return_kitchen': (1.50, 1.50, 0.7854),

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

        # Accept one or more tables, for example:
        # "table1" or "table1,table3"
        tables = [table.strip().lower() for table in msg.data.split(',')]

        valid_tables = {'table1', 'table2', 'table3'}

        if (
            not tables
            or any(table not in valid_tables for table in tables)
            or len(tables) != len(set(tables))
        ):
            self.get_logger().error(
                "Invalid table order. Use table1, table2, and/or table3 "
                "separated by commas, without duplicates."
            )
            return

        self.ordered_tables = list(tables)
        self.cancelled_tables.clear()
        self.table_cancel_in_progress = None

        self.get_logger().info(
            f"New order received for: {', '.join(tables)}"
        )

        # Visit the kitchen, deliver to each selected table in the order
        # received, then return to the kitchen before going home.
        self.sequence = ['kitchen'] + tables + ['return_kitchen', 'home']

        self.current_step = 0
        self.busy = True
        self.returning_to_kitchen = False
        self.cancel_request_event.clear()
        self.cancel_in_progress = False

        # Show Cancel control while the robot is travelling
        self.gui_queue.put(('show_control',))

        self.get_logger().info(
            "Starting food delivery..."
        )

        self.navigate_next()

    # -----------------------------------------
    # 2. NAVIGATE TO NEXT LOCATION
    # -----------------------------------------

    def navigate_next(self):

        # Skip any table whose delivery was cancelled before reaching it.
        while self.current_step < len(self.sequence):
            next_location = self.sequence[self.current_step]
            if (
                next_location in self.ordered_tables
                and next_location in self.cancelled_tables
            ):
                self.get_logger().info(
                    f"Skipping {next_location}: its order was cancelled."
                )
                self.current_step += 1
            else:
                break

        if self.current_step >= len(self.sequence):

            self.get_logger().info(
                "Food delivery completed!"
            )

            self.get_logger().info(
                "Robot returned to HOME."
            )

            self.busy = False
            self.active_goal_handle = None
            self.active_location = None
            self.goal_request_pending = False
            self.gui_queue.put(('close_control',))
            return

        location = self.sequence[self.current_step]
        self.active_location = location
        self.active_goal_handle = None
        self.goal_request_pending = True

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
        self.goal_request_pending = False

        if not goal_handle.accepted:

            self.get_logger().error(
                "Navigation goal rejected!"
            )

            self.busy = False
            self.active_goal_handle = None
            self.cancel_request_event.clear()
            self.gui_queue.put(('close_control',))
            return

        self.active_goal_handle = goal_handle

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

        # A table-specific cancellation skips only that table and continues
        # with the remaining destinations.
        if self.table_cancel_in_progress is not None:
            cancelled_table = self.table_cancel_in_progress
            self.table_cancel_in_progress = None
            self.active_goal_handle = None
            self.goal_request_pending = False
            self.waiting_confirmation = False
            self.gui_queue.put(('close',))

            if (
                self.current_step < len(self.sequence)
                and self.sequence[self.current_step] == cancelled_table
            ):
                self.current_step += 1

            self.get_logger().warning(
                f"{cancelled_table} delivery cancelled. Continuing to the next table."
            )
            self.navigate_next()
            return

        # If whole-order cancellation was requested, wait for the old goal to finish
        # before sending the return-to-kitchen/home navigation goal.
        if self.cancel_in_progress:

            self.get_logger().warning(
                "Navigation goal stopped. Starting cancellation return route."
            )

            self.active_goal_handle = None
            self.goal_request_pending = False
            self.cancel_in_progress = False

            self.sequence = list(self.cancel_return_sequence)
            self.returning_to_kitchen = self.cancel_returning_to_kitchen
            self.current_step = 0

            self.navigate_next()
            return

        self.active_goal_handle = None
        self.goal_request_pending = False

        if result.status != GoalStatus.STATUS_SUCCEEDED:

            self.get_logger().error(
                "Navigation failed!"
            )

            self.busy = False
            self.active_location = None
            self.gui_queue.put(('close_control',))
            return

        location = self.sequence[self.current_step]

        self.get_logger().info(
            f"Successfully reached {location}"
        )

        # HOME and the final kitchen return do not require confirmation.
        if location in ['home', 'return_kitchen']:

            self.current_step += 1
            self.navigate_next()
            return

        # Returning to kitchen after table timeout or cancellation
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
        self.popup.geometry("350x250")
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

        confirm_button.pack(pady=8)

        cancel_button = tk.Button(
            self.popup,
            text="CANCEL ORDER",
            font=("Arial", 11, "bold"),
            bg="red",
            fg="white",
            width=15,
            command=self.request_cancel
        )

        cancel_button.pack(pady=5)
        self.popup_cancel_button = cancel_button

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
            self.popup_cancel_button = None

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

                elif command[0] == 'show_control':

                    self.create_control_popup()

                elif command[0] == 'close_control':

                    self.close_control_popup()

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

    # -----------------------------------------
    # 9A. PERSISTENT ORDER CONTROL POPUP
    # -----------------------------------------

    def create_control_popup(self):

        if self.control_popup is not None:
            return

        self.control_popup = tk.Toplevel(self.root)
        self.control_popup.title("Restaurant Order Control")
        self.control_popup.geometry("340x300")
        self.control_popup.resizable(False, False)
        self.control_popup.attributes('-topmost', True)

        label = tk.Label(
            self.control_popup,
            text="Cancel an individual table order",
            font=("Arial", 12, "bold")
        )
        label.pack(pady=10)

        self.table_cancel_buttons = {}
        for table_number in (1, 2, 3):
            table_name = f"table{table_number}"
            button = tk.Button(
                self.control_popup,
                text=f"CANCEL TABLE {table_number}",
                font=("Arial", 10, "bold"),
                bg="orange",
                fg="black",
                width=22,
                command=lambda selected=table_name: self.request_table_cancel(selected)
            )
            if table_name not in self.ordered_tables:
                button.config(state=tk.DISABLED, text=f"TABLE {table_number} NOT ORDERED")
            button.pack(pady=3)
            self.table_cancel_buttons[table_name] = button

        self.control_cancel_button = tk.Button(
            self.control_popup,
            text="CANCEL ENTIRE ORDER",
            font=("Arial", 10, "bold"),
            bg="red",
            fg="white",
            width=22,
            command=self.request_cancel
        )
        self.control_cancel_button.pack(pady=10)

        self.control_popup.protocol(
            "WM_DELETE_WINDOW",
            lambda: None
        )
        self.control_popup.lift()

    def close_control_popup(self):

        if self.control_popup is not None:
            self.control_popup.destroy()
            self.control_popup = None
            self.control_cancel_button = None
            self.table_cancel_buttons = {}

    # -----------------------------------------
    # 9B. CANCEL BUTTON HANDLER (GUI THREAD)
    # -----------------------------------------

    def request_cancel(self):

        if not self.busy or self.cancel_in_progress:
            return

        self.get_logger().info(
            "Cancel requested by user."
        )

        # Disable buttons to prevent repeated cancel requests
        if self.control_cancel_button is not None:
            self.control_cancel_button.config(state=tk.DISABLED)

        if self.popup_cancel_button is not None:
            self.popup_cancel_button.config(state=tk.DISABLED)

        self.cancel_request_event.set()

    # -----------------------------------------
    # 9C. PROCESS NAV2 CANCELLATION (ROS THREAD)
    # -----------------------------------------

    def request_table_cancel(self, table):

        # Called by Tkinter. Queue the request for the ROS timer thread.
        if not self.busy:
            return

        button = self.table_cancel_buttons.get(table)
        if button is not None:
            button.config(state=tk.DISABLED, text=f"TABLE {table[-1]} CANCELLED")

        self.table_cancel_queue.put(table)

    def process_table_cancel_requests(self):

        # First collect table-specific requests from the Tkinter thread.
        while True:
            try:
                table = self.table_cancel_queue.get_nowait()
            except queue.Empty:
                break

            if table not in self.ordered_tables:
                self.get_logger().warning(
                    f"{table} is not part of the current order."
                )
                continue

            if table in self.cancelled_tables:
                continue

            table_index = self.sequence.index(table) if table in self.sequence else -1
            if table_index < self.current_step:
                self.get_logger().warning(
                    f"{table} has already been processed; cancellation ignored."
                )
                continue

            self.cancelled_tables.add(table)
            self.get_logger().warning(
                f"Cancellation requested for {table}."
            )

        # Handle a cancellation even if its Nav2 goal response arrived after
        # the GUI request. This check runs on every ROS timer tick.
        table = self.active_location
        if table not in self.cancelled_tables or self.table_cancel_in_progress is not None:
            return

        if table not in self.ordered_tables:
            return

        # The goal request has been sent but Nav2 has not replied yet.
        if self.goal_request_pending:
            return

        # The robot is currently travelling to the cancelled table.
        if self.active_goal_handle is not None:
            self.table_cancel_in_progress = table
            cancel_future = self.active_goal_handle.cancel_goal_async()
            cancel_future.add_done_callback(self.cancel_response_callback)
            self.get_logger().warning(
                f"Stopping navigation to cancelled {table}."
            )
            return

        # The robot has arrived and is waiting for confirmation, or is between
        # the navigation result and confirmation popup. Skip this table.
        if self.current_step < len(self.sequence) and self.sequence[self.current_step] == table:
            self.waiting_confirmation = False
            self.gui_queue.put(('close',))
            self.current_step += 1
            self.get_logger().info(
                f"Skipping cancelled {table}; continuing to the next destination."
            )
            self.navigate_next()

    def process_cancel_request(self):

        if not self.cancel_request_event.is_set():
            return

        if not self.busy or self.cancel_in_progress:
            return

        location = self.active_location

        if location is None:
            return

        # Decide the return route from the destination being approached
        if location == 'kitchen':
            self.cancel_return_sequence = ['home']
            self.cancel_returning_to_kitchen = False

        elif location in ['table1', 'table2', 'table3']:
            self.cancel_return_sequence = ['kitchen', 'home']
            self.cancel_returning_to_kitchen = True

        else:
            self.cancel_return_sequence = ['home']
            self.cancel_returning_to_kitchen = False

        # Close confirmation popup and stop its timeout processing
        self.waiting_confirmation = False
        self.gui_queue.put(('close',))

        # If Nav2 is still processing the goal request, wait until its
        # response arrives. This timer will check again shortly.
        if self.goal_request_pending:
            return

        self.cancel_request_event.clear()

        # Robot is at a confirmation point; there is no active goal to cancel.
        if self.active_goal_handle is None:

            self.get_logger().warning(
                f"Order cancelled at {location}. Starting return route."
            )

            self.sequence = list(self.cancel_return_sequence)
            self.returning_to_kitchen = self.cancel_returning_to_kitchen
            self.current_step = 0
            self.navigate_next()
            return

        # Robot is travelling: cancel the active Nav2 goal first.
        self.cancel_in_progress = True

        self.get_logger().warning(
            f"Cancelling navigation to {location}."
        )

        cancel_future = self.active_goal_handle.cancel_goal_async()
        cancel_future.add_done_callback(self.cancel_response_callback)

    def cancel_response_callback(self, future):

        try:
            response = future.result()

            if response.goals_canceling:
                self.get_logger().info(
                    "Nav2 accepted the cancellation request."
                )
            else:
                self.get_logger().warning(
                    "Nav2 did not accept the cancellation request; "
                    "waiting for the active goal result."
                )

        except Exception as exc:
            self.get_logger().error(
                f"Cancellation request failed: {exc}"
            )

    def check_confirmation(self):

        # Process per-table cancellation and whole-order cancellation
        # even while the robot is travelling.
        self.process_table_cancel_requests()
        self.process_cancel_request()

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

            # If the kitchen is not confirmed, preserve the existing
            # behaviour and return directly HOME.
            if location == 'kitchen':

                self.get_logger().warning(
                    "Kitchen confirmation timeout. Returning HOME."
                )

                self.returning_to_kitchen = False
                self.sequence = ['home']
                self.current_step = 0

            else:
                # A table timeout skips only that table. Continue with the
                # remaining selected tables; the route already ends with
                # return_kitchen -> home.
                self.get_logger().warning(
                    f"No confirmation at {location}. Skipping this table and continuing."
                )

                self.current_step += 1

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
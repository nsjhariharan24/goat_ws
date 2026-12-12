#!/usr/bin/env python3
from enum import Enum
import threading
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from goat_task.srv import Table


class DeliveryState(Enum):
    IDLE = 0
    TO_KITCHEN = 1
    TO_TABLE = 2
    TO_HOME = 3


class InputDecisionNode(Node):
    def __init__(self):
        super().__init__("input_decision_node")

        self.valid_tables = {1, 2, 3}
        self.state = DeliveryState.IDLE
        self.current_table = None

        self.srv = self.create_service(Table, "/assign_table", self.assign_table_cb)
        self.goal_pub = self.create_publisher(String, "/nav_goal_waypoint", 10)
        self.status_sub = self.create_subscription(
            String, "/nav_goal_status", self.nav_status_cb, 10
        )

        self.get_logger().info("Input + Decision node ready (tables: 1, 2, 3).")

        # Background thread for interactive terminal input
        self._input_thread = threading.Thread(target=self._input_loop, daemon=True)
        self._input_thread.start()

    def _go_to(self, waypoint: str):
        msg = String()
        msg.data = waypoint
        self.goal_pub.publish(msg)
        self.get_logger().info(f"[{self.state.name}] -> {waypoint}")

    def assign_table_number(self, table_num: int):
        if table_num not in self.valid_tables:
            return False, f"Invalid table {table_num}. Choose 1, 2, or 3."

        if self.state != DeliveryState.IDLE:
            return False, f"Busy ({self.state.name}, table {self.current_table})."

        self.current_table = table_num
        self.state = DeliveryState.TO_KITCHEN
        self._go_to("kitchen")
        return True, f"Table {table_num} assigned: home -> kitchen -> table_{table_num} -> home"

    def assign_table_cb(self, request, response):
        accepted, message = self.assign_table_number(request.table_number)
        response.accepted = accepted
        response.message = message
        return response

    def nav_status_cb(self, msg: String):
        status = msg.data.strip().upper()

        if status != "SUCCEEDED":
            self.get_logger().warn(f"Nav {status} in {self.state.name}; returning home.")
            self.state = DeliveryState.TO_HOME
            self._go_to("home")
            return

        if self.state == DeliveryState.TO_KITCHEN:
            self.state = DeliveryState.TO_TABLE
            self._go_to(f"table_{self.current_table}")
        elif self.state == DeliveryState.TO_TABLE:
            self.state = DeliveryState.TO_HOME
            self._go_to("home")
        elif self.state == DeliveryState.TO_HOME:
            self.get_logger().info(f"Completed delivery for table {self.current_table}.")
            self.current_table = None
            self.state = DeliveryState.IDLE

    def _input_loop(self):
        while rclpy.ok():
            try:
                raw = input("Enter table (1, 2, or 3; 'q' to quit): ").strip()
            except EOFError:
                break

            if not raw:
                continue
            if raw.lower() == "q":
                self.get_logger().info("Shutting down Input + Decision node...")
                rclpy.shutdown()
                break
            if raw not in ("1", "2", "3"):
                print("Please enter 1, 2, or 3.")
                continue

            accepted, message = self.assign_table_number(int(raw))
            print(f"[{'ACCEPTED' if accepted else 'REJECTED'}] {message}")


def main(args=None):
    rclpy.init(args=args)
    node = InputDecisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
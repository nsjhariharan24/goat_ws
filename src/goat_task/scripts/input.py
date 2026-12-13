#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class OrderInput(Node):

    def __init__(self):
        super().__init__('order_input')

        self.publisher = self.create_publisher(
            String,
            '/restaurant/order',
            10
        )

        self.get_logger().info("Restaurant Order System Started")

    def parse_table_selection(self, choice):
        """Validate comma-separated table numbers and return table names."""
        choices = [item.strip() for item in choice.split(',')]

        if not choices or any(item not in ('1', '2', '3') for item in choices):
            return None

        if len(choices) != len(set(choices)):
            return None

        return [f"table{number}" for number in choices]

    def get_order(self):

        while rclpy.ok():

            print("\n------ FRENCH DOOR CAFE ------")
            print("Available Tables:")
            print("1. Table 1")
            print("2. Table 2")
            print("3. Table 3")
            print("Enter multiple tables separated by commas (example: 1,3)")
            print("0. Exit")

            choice = input("\nEnter table number(s): ").strip()

            if choice == '0':
                print("Exiting order system...")
                break

            tables = self.parse_table_selection(choice)

            if tables is None:
                print("Invalid selection. Enter 1, 2, and/or 3 separated by commas.")
                continue

            # Publish all selected tables as one order message.
            msg = String()
            msg.data = ','.join(tables)

            self.publisher.publish(msg)

            print(f"Order received for: {', '.join(tables)}")
            print("Sending order to robot...")

    def destroy_node(self):
        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = OrderInput()

    try:
        node.get_order()

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
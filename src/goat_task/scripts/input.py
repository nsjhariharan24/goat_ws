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

    def get_order(self):

        while rclpy.ok():

            print("\n------ FRENCH DOOR CAFE ------")
            print("Available Tables:")
            print("1. Table 1")
            print("2. Table 2")
            print("3. Table 3")
            print("0. Exit")

            choice = input("\nEnter table number: ").strip()

            # Decision making

            if choice == '0':
                print("Exiting order system...")
                break

            elif choice == '1':
                table = "table1"

            elif choice == '2':
                table = "table2"

            elif choice == '3':
                table = "table3"

            else:
                print("Invalid table number. Try again.")
                continue

            # Publish selected table

            msg = String()
            msg.data = table

            self.publisher.publish(msg)

            print(f"Order received for {table}")
            print("Sending order to robot...")


def main(args=None):

    rclpy.init(args=args)

    node = OrderInput()

    try:
        node.get_order()

    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

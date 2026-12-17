# Autonomous Butler – Restaurant Food Delivery Robot

## 1. Project Overview

The French Door Café has assigned us the task of developing an **Autonomous Butler Robot** to assist with restaurant food delivery.

The robot autonomously navigates between the kitchen and three customer tables to deliver food orders. It uses ROS 2 navigation to move between predefined locations and a user interface to receive orders and manage deliveries.

The objective is to demonstrate an autonomous mobile robot capable of handling multiple table orders, navigating through the restaurant environment, and returning to its home position after completing its tasks.

## 2. Simulation Demonstration

### Robot Simulation

The following GIF demonstrates the autonomous robot navigating through the restaurant environment and executing its food delivery workflow.

![Autonomous Butler Robot Simulation](media/goat_simulation.gif)

**Full Simulation Video:** [Watch Goat Robot Simulation](media/goat_simulation.webm)

---

## 3. Task Description

Develop an autonomous restaurant delivery robot with:

- One kitchen location.
- Three customer tables (Table 1, Table 2, and Table 3).
- A predefined home position.
- Multiple-table order handling.
- Navigation between the kitchen and selected tables.
- Confirmation-based delivery management.
- Individual table cancellation during navigation.

## 4. Robot Workflow

### Normal Delivery Workflow

1. The robot starts at its home position.
2. The user enters one or multiple table numbers through the terminal.
3. The robot moves from Home to Kitchen to collect the orders.
4. After kitchen confirmation, it navigates to the selected tables.
5. At each table, delivery confirmation is requested.
6. After completing the deliveries, the robot returns to the Kitchen.
7. Finally, the robot navigates back to Home.

**Navigation sequence:**

`Home → Kitchen → Confirmation → Selected Tables → Kitchen → Home`

### Multiple Table Orders

The robot supports different combinations of table orders.

For example:

- `1` – Table 1
- `1,2` – Table 1 and Table 2
- `1,3` – Table 1 and Table 3
- `2,3` – Table 2 and Table 3
- `1,2,3` – All three tables
- `3,1,2` – Visits tables in the entered order.

### Delivery Management

- If a table does not provide confirmation within the specified time, the robot skips that table and continues to the next selected table.
- Individual table cancellation is available through the GUI.
- If a particular table is cancelled, the robot skips that destination and continues delivering to the remaining tables.
- After the final selected table, the robot returns to the Kitchen and then Home.

## 5. Technologies Used

- **ROS 2 Humble** – Robot communication and application framework.
- **Ignition Gazebo** – Robot and restaurant environment simulation.
- **RViz2** – Navigation visualization.
- **Nav2** – Autonomous navigation and goal execution.
- **Python** – Order processing and navigation logic.
- **Tkinter** – Graphical user interface for confirmation and order cancellation.

## 6. How to Run the Project

### Prerequisites

- Ubuntu 22.04
- ROS 2 Humble
- Ignition Gazebo
- Nav2
- Required ROS 2 packages and dependencies.

### Terminal 1 – Launch Simulation

Launch the Gazebo world and navigation map in RViz2:

```bash
ros2 launch mec_bot gazebo.launch.py
```

### Terminal 2 – Start the Order Input System

```bash
ros2 run goat_task input.py
```

Enter the required table numbers when prompted.

Example:

```text
------ FRENCH DOOR CAFE ------
Available Tables:
1. Table 1
2. Table 2
3. Table 3
0. Exit

Enter table number: 1,2,3
```

### Terminal 3 – Start Robot Navigation

```bash
ros2 run goat_task nav.py
```

The robot receives the order and starts executing the navigation sequence.

## 7. Project Objective

To develop and simulate an autonomous mobile robot that can perform restaurant food delivery tasks using ROS 2, Nav2, and Ignition Gazebo, with multiple-table order handling and interactive delivery management.

---

**Project:** Autonomous Butler – Restaurant Food Delivery Robot  
**Environment:** ROS 2 Humble | Ignition Gazebo | RViz2  
**Navigation:** Nav2

# Hola The Explorer | Team 4722

Our ROS 2 workspace for the e-Yantra Robotics Competition 2026–27, from Task 1A through Task 3B. This private repository is for Team 4722 only. Do not redistribute the competition materials, code, or recordings without e-Yantra’s permission.

## Workspace

| Location | Purpose |
| --- | --- |
| `src/hb_description/` | MuJoCo simulation launch files, bridge binaries, and payload services |
| `src/shape_interface/` | ROS 2 message and service definitions for shape detection and pixel-to-world conversion |
| `src/task_1a/`–`src/task_3b/` | Task packages covering camera-based shape detection, wheel kinematics, path planning, path following, and coordinated payload transport |

## Task 3B: Three-robot payload transport

Three simulated holonomic robots work together to move the purple Gamma payload to the centre hexagon. The planner processes the overhead camera view and robot odometry to build a grid and find approach routes with A*. Separate coordination logic schedules the approaches and synchronizes docking. The followers use odometry to track waypoints and call ROS 2 services to attach and release the payload together.

This is a MuJoCo simulation. It uses custom ROS 2 nodes rather than Nav2 or SLAM. The simulation recording is evidence of a delivery in one run; it does not establish first-attempt docking reliability or hardware performance.

## Simulation demo

[Watch the Task 3B multi-robot coordination demo on YouTube](https://youtu.be/HsN22bK2dSw). For Team 4722 review only.

## Build and run

From the repository root on a machine with ROS 2 Humble and the project’s simulation dependencies installed:

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

Run these in separate terminals, sourcing Humble and `install/setup.bash` in each. Start the simulator first and wait for the overhead stream and robot odometry before starting the planner.

```bash
ros2 launch hb_description task3b.launch.py
ros2 run task_3b path_planner
ros2 run task_3b path_follower
```

A clean build and simulation run on a second machine have not yet been verified.

"""Template launch: Isaac ROS Visual SLAM + Nav2.

This is a starter template and may require topic/frame remap adjustments.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            Node(
                package="isaac_ros_visual_slam",
                executable="visual_slam_node",
                name="visual_slam",
                output="screen",
                parameters=[{"use_sim_time": use_sim_time}],
                remappings=[
                    ("image_0", "/camera/front/rgb/image_raw"),
                    ("camera_info_0", "/camera/front/rgb/camera_info"),
                    ("imu", "/imu/data"),
                ],
            ),
            Node(
                package="nav2_controller",
                executable="controller_server",
                name="controller_server",
                output="screen",
                parameters=[{"use_sim_time": use_sim_time}],
            ),
            Node(
                package="nav2_planner",
                executable="planner_server",
                name="planner_server",
                output="screen",
                parameters=[{"use_sim_time": use_sim_time}],
            ),
            Node(
                package="nav2_bt_navigator",
                executable="bt_navigator",
                name="bt_navigator",
                output="screen",
                parameters=[{"use_sim_time": use_sim_time}],
            ),
        ]
    )

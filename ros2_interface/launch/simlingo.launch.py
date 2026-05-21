"""
Launch SimLingo ROS2 node.

Usage:
  ros2 launch simlingo_ros2 simlingo.launch.py \
      model_checkpoint:=/path/to/epoch=X/checkpoints/last.ckpt \
      model_config:=/path/to/.hydra/config.yaml \
      vehicle_role:=hero
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'model_checkpoint',
            description='Absolute path to SimLingo .ckpt checkpoint file',
        ),
        DeclareLaunchArgument(
            'model_config',
            description='Absolute path to hydra config.yaml (in .hydra/ folder)',
        ),
        DeclareLaunchArgument(
            'vehicle_role', default_value='hero',
            description='CARLA ego vehicle role name',
        ),
        DeclareLaunchArgument(
            'route_mode', default_value='target_point',
            description='target_point | command',
        ),
        DeclareLaunchArgument(
            'use_cot', default_value='false',
            description='Use chain-of-thought prompt',
        ),
        DeclareLaunchArgument(
            'use_ukf', default_value='true',
            description='Enable Unscented Kalman Filter on ego state',
        ),
        DeclareLaunchArgument(
            'device', default_value='cuda',
            description='PyTorch device (cuda or cpu)',
        ),

        Node(
            package='simlingo_ros2',
            executable='simlingo_node',
            name='simlingo_node',
            output='screen',
            parameters=[{
                'model_checkpoint': LaunchConfiguration('model_checkpoint'),
                'model_config':     LaunchConfiguration('model_config'),
                'vehicle_role':     LaunchConfiguration('vehicle_role'),
                'route_mode':       LaunchConfiguration('route_mode'),
                'use_cot':          LaunchConfiguration('use_cot'),
                'use_ukf':          LaunchConfiguration('use_ukf'),
                'device':           LaunchConfiguration('device'),
            }],
        ),
    ])

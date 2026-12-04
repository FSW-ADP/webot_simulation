import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.substitutions import LaunchConfiguration
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions.path_join_substitution import PathJoinSubstitution
from webots_ros2_driver.webots_controller import WebotsController
from webots_ros2_driver.webots_launcher import WebotsLauncher
from launch_ros.actions import Node


PACKAGE_NAME = 'webots_simulation'

def tesla_driver(robot_name, namespace, control_mode):
    package_dir = get_package_share_directory(PACKAGE_NAME)
    urdf_path = os.path.join(package_dir, 'resource', 'tesla_webots_multi.urdf')
    with open(urdf_path, 'r') as urdf_file:
        robot_description = (urdf_file.read()
                             .replace('__NS__', namespace)
                             .replace('__CONTROL_MODE__', control_mode))
    return WebotsController(
        robot_name=robot_name,
        namespace=namespace,
        parameters=[
            {'robot_description': robot_description},
            {'use_sim_time': False},
        ],
        respawn=True,
    )

def generate_launch_description():
    package_dir = get_package_share_directory(PACKAGE_NAME)

    webots = WebotsLauncher(
        world=PathJoinSubstitution([
            package_dir,
            'worlds',
            'parkplatz.wbt',
        ]),
        ros2_supervisor=True,
    )

    #lidar_livox_robot_urdf1 = os.path.join(package_dir, 'resource', 'lidar_livox_robot1.urdf')

    # control_mode:=pedals (default): the car takes throttle/brake, like the real vehicle
    #                                  (start the ADS with vehicle_control_long)
    # control_mode:=ackermann:         the car follows the motion_planner speed directly
    control_mode_arg = DeclareLaunchArgument(
        'control_mode', default_value='pedals', choices=['pedals', 'ackermann'],
        description='Longitudinal input of the simulated car')

    def teslas(context):
        control_mode = context.perform_substitution(LaunchConfiguration('control_mode'))
        return [
            tesla_driver('tesla_1', 'CAR1HGCM82633A006666', control_mode),
            #tesla_driver('tesla_2', 'CAR1HGCM82633A001337', control_mode),
        ]
    
    #lidar_livox_driver1 = WebotsController(
    #    robot_name='livox1',
    #    # namespace # set this in the urdf of the lidar because of the tf frame ...
    #    parameters=[
    #        {'robot_description': lidar_livox_robot_urdf1},
    #        {'use_sim_time': False},
    #        # --- HIER DAS QoS OVERRIDE EINFÜGEN ---
    #        {
    #            'qos_overrides./livox/lidar/point_cloud.publisher.reliability': 'best_effort',
    #            'qos_overrides./livox/lidar/point_cloud.publisher.depth': 1,
    #            'qos_overrides./livox/lidar/point_cloud.publisher.history': 'keep_last'
    #        }
    #    # --------------------------------------
    #    ],
    #    remappings=[
    #    ('/livox/lidar/point_cloud', '/sim/lidar1'),
    #    ],
    #    respawn=True,
    #)

    return LaunchDescription([
        control_mode_arg,
        webots,
        OpaqueFunction(function=teslas),
        #lidar_livox_driver1,
        RegisterEventHandler(
            OnProcessExit(
                target_action=webots,
                on_exit=[EmitEvent(event=Shutdown())],
            )
        ),
    ])

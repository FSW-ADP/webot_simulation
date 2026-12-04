"""Webots Tesla controller with ROS 2 command, reference, and prior topics.

The plugin is loaded by `webots_ros2_driver` through `tesla_webots.urdf`.
One process is started per Tesla. The ROS namespace is the Webots robot
`name` (override with a `<namespace>` tag on the plugin), so two cars do not
share a node or command topics. Command and state topics are relative to
that namespace.
"""

import math

import numpy as np
import rclpy
from rclpy.clock import Clock
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Point
from geometry_msgs.msg import PointStamped
from geometry_msgs.msg import Pose
from geometry_msgs.msg import PoseArray
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import Quaternion
from car_msgs.msg import (BrakeCMDStamped, EnableDisableCMDStamped, SteeringCMDStamped,
                          ThrottleCMDStamped, VehicleStateStamped)
from pygeodesy.ltp import LocalCartesian
from sensor_msgs.msg import NavSatFix, NavSatStatus
from std_msgs.msg import Float32, Float64
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray

KMH_PER_MPS = 3.6
# Latitude/longitude/altitude of the Webots world origin, used for gps/fix.
# The lanelet map lanelet2maps/maps/demo_area.osm is built around this (arbitrary) origin so
# that its local coordinates equal the Webots world coordinates of the parkplatz world.
# It must match routing.origin_* in config/base_params.yaml of the simCar_adpDemo repo.
GPS_ORIGIN_LAT = 34.3446384
GPS_ORIGIN_LON = 162.0511251
GPS_ORIGIN_ALT = 0.0
# Webots wbu_driver_set_steering_angle: "positive: turn right, negative: turn
# left" (webots/vehicle/driver.h) — inverted from the ROS/AckermannDrive
# convention where positive steering turns left (CCW). All steering values in
# this module use the ROS convention; convert only at the Webots API boundary.
WEBOTS_STEERING_SIGN = 1.0
# Measured from the Webots TeslaModel3 proto (see README "Vehicle geometry").
WHEELBASE_M = 2.94
# The Webots Car origin (where sensorsSlotCenter mounts the GPS/IMU) is the
# rear-axle center; the body footprint center sits this far ahead of it.
VEHICLE_CENTER_FORWARD_OFFSET_M = 1.37
VEHICLE_LENGTH_M = 4.5
VEHICLE_WIDTH_M = 1.8
VEHICLE_HEIGHT_M = 1.47
# Simple longitudinal model (see _apply_vehicle_command): acceleration at full throttle,
# deceleration at full brake, and the constant slow-down when rolling without pedals.
MAX_ACCELERATION_M_SS = 4.0
MAX_DECELERATION_M_SS = 9.0
ROLLING_DECELERATION_M_SS = 0.3


class TeslaDriver:
    """Webots plugin entry point called once per simulation step."""

    def init(self, webots_node, properties):
        """Initialize Webots devices, ROS publishers/subscribers, and auto mode."""
        self.__robot = webots_node.robot
        self.__namespace = self.__resolve_namespace(properties)
        # Longitudinal input, set with <controlMode> in the URDF (launch argument control_mode):
        #   pedals    - throttle/brake fractions, like the real vehicle (vehicle_control_long runs)
        #   ackermann - follow the speed in ackermann directly (no vehicle_control_long needed)
        self.__control_mode = (properties or {}).get('controlMode', 'pedals').strip() or 'pedals'
        if self.__control_mode not in ('pedals', 'ackermann'):
            raise ValueError(f'controlMode must be "pedals" or "ackermann", not "{self.__control_mode}"')
        self.__target_speed_kmph = 0.0
        self.__manual_command_received = False
        self.__brake_enabled = False
        self.__throttle_enabled = False
        self.__steering_enabled = False
        self.__gps_speed_kmph = 0.0
        # Pedal commands as fractions 0..1, like the real vehicle interface receives them
        # (throttle/brake from vehicle_control_long).
        self.__throttle_fraction = 0.0
        self.__brake_fraction = 0.0

        # Without a steering command the car follows
        # a sinusoidal path around the strip centerline: a sinusoidal path around the strip centerline:
        # y_ref = A * sin(2*pi*(x - x0)/wavelength), tracked with feedforward
        # curvature steering plus weak cross-track/heading feedback.
        self.__path_amplitude_m = 0.5
        self.__path_wavelength_m = 20.0
        self.__path_origin_x = None
        self.__path_error_gain = 0.08
        self.__path_yaw_gain = 0.6
        self.__path_max_feedback_rad = 0.15
        self.__path_max_steering_rad = 0.35
        self.__commanded_steering_angle_rad = 0.0
        self.__timestep = int(self.__robot.getBasicTimeStep())
        self.__target_steering_rad = 0.0
        # Speed of the simple longitudinal model in _apply_vehicle_command [m/s]
        self.__model_speed_mps = 0.0

        # get telemetry like de4?
        self.__left_steer_sensor = self.__robot.getDevice('left_steer_sensor')
        self.__right_steer_sensor = self.__robot.getDevice('right_steer_sensor')
        self.__left_rear_wheel = self.__robot.getDevice('left_rear_wheel')
        self.__right_rear_wheel = self.__robot.getDevice('right_rear_wheel')

        # additional telemetry for simulation and testing
        # The Webots GPS returns the local x/y/z world position (east/north/up, metres).
        # It is converted to latitude/longitude for gps/fix below.
        self.__gps = self.__get_optional_device('gps')
        self.__inertial_unit = self.__get_optional_device('inertial unit')

        self.__missing_reference_warning_printed = False
        self.__last_motion_position = None
        self.__last_motion_time_sec = None
        self.__last_motion_yaw = None

        if not rclpy.ok():
            rclpy.init(args=None)
        self.__node = rclpy.create_node('tesla_node', namespace=self.__namespace)
        self.__node.get_logger().info(
            f'TeslaDriver bound to Webots robot "{self.__robot.getName()}" in namespace "/{self.__namespace}"'
        )
        reference_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.__reference_marker_publisher = self.__node.create_publisher(
            MarkerArray,
            'simulation_reference_markers',
            reference_qos,
        )
        self.__reference_pose_publisher = self.__node.create_publisher(
            PoseArray,
            'simulation_reference_pose',
            reference_qos,
        )
        self.__reference_pose_stamped_publisher = self.__node.create_publisher(
            PoseStamped,
            'simulation_reference_pose_stamped',
            reference_qos,
        )
        self.__reference_point_publisher = self.__node.create_publisher(
            PointStamped,
            'simulation_reference_point',
            reference_qos,
        )
        self.__motion_prior_publisher = self.__node.create_publisher(
            AckermannDriveStamped,
            'simulation_motion_prior',
            reference_qos,
        )
        # Continuously repeated commands are received "best effort": such a subscription accepts
        # both reliable and best-effort publishers. path_control_mpc publishes steering_angle
        # best effort, which a reliable subscription silently never receives.
        command_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        if self.__control_mode == 'pedals':
            # Same command interface as the real vehicle: throttle and brake pedal fractions
            # (from vehicle_control_long) and the steering wheel angle (from path_control_mpc).
            self.__node.create_subscription(
                ThrottleCMDStamped,
                'throttle',
                self.__cmd_throttle_callback,
                command_qos,
            )
            self.__node.create_subscription(
                BrakeCMDStamped,
                'brake',
                self.__cmd_brake_callback,
                command_qos,
            )
        else:
            self.__node.create_subscription(
                AckermannDriveStamped,
                'ackermann',
                self.__cmd_ackermann_callback,
                command_qos,
            )
        self.__node.get_logger().info(f'Longitudinal control mode: {self.__control_mode}')
        self.__node.create_subscription(
            SteeringCMDStamped,
            'steering_angle',
            self.__cmd_steering_callback,
            command_qos,
        )
        # enable_disable is a one-shot command (GUI start/stop button), so it must not be
        # dropped: reliable, unlike the continuously repeated commands above.
        self.__node.create_subscription(
            EnableDisableCMDStamped,
            'enable_disable',
            self.__enable_disable_callback,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE),
        )
        self.__node.create_subscription(
            Float32,
            'gps/speed',
            self.__gps_speed_callback,
            reference_qos,
        )
        self.__vehicle_state_pub = self.__node.create_publisher(
            VehicleStateStamped,
            'vehicle_state',
            reference_qos,
        )
        # GPS-style topics the ADP nodes expect (previously published by the local2gps package).
        # The local Webots position is turned into latitude/longitude with the same local
        # tangent-plane conversion the planners use to turn it back (GeographicLib LocalCartesian).
        # The origin can be changed with the parameters routing.origin_lat/lon/alt.
        origin_lat = self.__node.declare_parameter('routing.origin_lat', GPS_ORIGIN_LAT).value
        origin_lon = self.__node.declare_parameter('routing.origin_lon', GPS_ORIGIN_LON).value
        origin_alt = self.__node.declare_parameter('routing.origin_alt', GPS_ORIGIN_ALT).value
        self.__local_cartesian = LocalCartesian(origin_lat, origin_lon, origin_alt)
        self.__gps_fix_pub = self.__node.create_publisher(NavSatFix, 'gps/fix', 10)
        self.__gps_heading_pub = self.__node.create_publisher(Float64, 'gps/heading', 10)
        self.__gps_velocity_pub = self.__node.create_publisher(Float64, 'gps/velocity', 10)

    def __resolve_namespace(self, properties):
        """Prefer an explicit plugin property, otherwise the unique Webots robot name."""
        namespace = ''
        if properties:
            namespace = properties.get('namespace') or properties.get('rosNamespace') or ''
        if not namespace:
            namespace = self.__robot.getName() or 'vehicle'
        return str(namespace).strip().strip('/')

    def __get_optional_device(self, name):
        try:
            device = self.__robot.getDevice(name)
        except (AttributeError, ValueError):
            return None
        if device is None:
            return None
        try:
            device.enable(self.__timestep)
        except AttributeError:
            return None
        return device

    def __cmd_throttle_callback(self, message: ThrottleCMDStamped):
        self.__throttle_fraction = min(max(message.throttle.throttle_percentage.data, 0.0), 1.0)

    def __cmd_brake_callback(self, message: BrakeCMDStamped):
        self.__brake_fraction = min(max(message.brake.brake_percentage.data, 0.0), 1.0)

    def __cmd_ackermann_callback(self, message: AckermannDriveStamped):
        # motion_planner sends drive.speed in km/h (its log: "to car - Speed_km_h") and adds
        # 0.5 km/h for the real vehicle's speed controller, which Webots doesn't need.
        self.__target_speed_kmph = max(message.drive.speed - 0.5, 0.0)

    def __cmd_steering_callback(self, message: SteeringCMDStamped):
        self.__manual_command_received = True
        steering_wheel_deg = message.steering.steering_angle.data
        self.__target_steering_rad = steering_wheel_deg / 13.9 / 180.0 * math.pi

    def __enable_disable_callback(self, message: EnableDisableCMDStamped):
        self.__brake_enabled = message.enable_disable.enable_brake.data
        self.__throttle_enabled = message.enable_disable.enable_throttle.data
        self.__steering_enabled = message.enable_disable.enable_steering.data

    def __gps_speed_callback(self, message: Float32):
        self.__gps_speed_kmph = message.data * 3.6

    def _apply_vehicle_command(self, steering_angle_rad: float) -> None:
        self.__commanded_steering_angle_rad = float(steering_angle_rad)

        if self.__control_mode == 'ackermann':
            self.__apply_ackermann_speed()
        else:
            self.__apply_pedals()

        if self.__steering_enabled:
            self.__robot.setSteeringAngle(WEBOTS_STEERING_SIGN * self.__commanded_steering_angle_rad)

    def __apply_ackermann_speed(self) -> None:
        """Follows the ackermann speed directly; throttle/brake enables limit speeding up/down."""
        current = self.__gps_speed_kmph
        target_cmd = self.__target_speed_kmph
        if not (self.__throttle_enabled or self.__brake_enabled):
            target = 0.0  # nothing enabled: stand still
        elif target_cmd <= 0.1:
            target = 0.0  # standstill requested: always apply
        else:
            target = current  # otherwise hold the speed
            if target_cmd > current and self.__throttle_enabled:
                target = target_cmd
            elif target_cmd < current and self.__brake_enabled:
                target = target_cmd
        self.__robot.setCruisingSpeed(float(target))

    def __apply_pedals(self) -> None:
        if not (self.__throttle_enabled or self.__brake_enabled):
            # Nothing enabled (no driver in the loop): hold the car still.
            throttle, brake = 0.0, 1.0
        else:
            throttle = self.__throttle_fraction if self.__throttle_enabled else 0.0
            brake = self.__brake_fraction if self.__brake_enabled else 0.0
        # Simple longitudinal model: pedals -> acceleration -> speed, applied with
        # setCruisingSpeed. Webots' own torque mode (setThrottle/setBrakeIntensity) does not
        # work here: webots_ros2_driver advances the simulation with the generic robot step,
        # so the car library never computes engine torque and the car does not move.
        dt = self.__timestep / 1000.0
        acceleration = (throttle * MAX_ACCELERATION_M_SS
                        - brake * MAX_DECELERATION_M_SS
                        - ROLLING_DECELERATION_M_SS)
        self.__model_speed_mps = max(0.0, self.__model_speed_mps + acceleration * dt)
        self.__robot.setCruisingSpeed(self.__model_speed_mps * KMH_PER_MPS)

    def _publish_vehicle_state(self) -> None:
        """Process ROS callbacks and publish reference/state telemetry."""
        rclpy.spin_once(self.__node, timeout_sec=0)
        self.__publish_simulation_reference_marker()
        self.__publish_telemetry()

    def __publish_motion_prior(self, position, yaw, stamp):
        now_sec = self.__robot.getTime()
        measured_forward_speed = 0.0
        if (
                self.__last_motion_position is not None
                and self.__last_motion_time_sec is not None
                and self.__last_motion_yaw is not None
        ):
            dt = now_sec - self.__last_motion_time_sec
            if dt > 1e-6:
                delta = np.asarray(position[:2], dtype=float) - self.__last_motion_position[:2]
                heading = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
                measured_forward_speed = float(np.dot(delta, heading) / dt)

        self.__last_motion_position = np.asarray(position[:2], dtype=float)
        self.__last_motion_time_sec = now_sec
        self.__last_motion_yaw = yaw

        message = AckermannDriveStamped()
        message.header.frame_id = self.__namespace
        message.header.stamp = stamp
        message.drive.speed = measured_forward_speed
        message.drive.steering_angle = self.__commanded_steering_angle_rad
        self.__motion_prior_publisher.publish(message)

    def __publish_simulation_reference_marker(self):
        if self.__gps is None or self.__inertial_unit is None:
            if not self.__missing_reference_warning_printed:
                self.__node.get_logger().warn(
                    'Vehicle GPS or inertial unit is unavailable; simulation reference is unavailable.'
                )
                self.__missing_reference_warning_printed = True
            return

        position = self.__gps.getValues()
        roll_pitch_yaw = self.__inertial_unit.getRollPitchYaw()
        if position is None or roll_pitch_yaw is None:
            if not self.__missing_reference_warning_printed:
                self.__node.get_logger().warn(
                    'Vehicle GPS or inertial unit did not return a pose.'
                )
                self.__missing_reference_warning_printed = True
            return
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(roll_pitch_yaw)):
            if not self.__missing_reference_warning_printed:
                self.__node.get_logger().warn(
                    f'Vehicle sensor pose is non-finite: position={position}, rpy={roll_pitch_yaw}'
                )
                self.__missing_reference_warning_printed = True
            return

        yaw = float(roll_pitch_yaw[2])
        if not math.isfinite(yaw):
            if not self.__missing_reference_warning_printed:
                self.__node.get_logger().warn(
                    f'Vehicle yaw is non-finite from rpy={roll_pitch_yaw}'
                )
                self.__missing_reference_warning_printed = True
            return

        # Compass-style heading in degrees, same formula local2gps used:
        # Webots yaw is counter-clockwise from east, compass heading is clockwise from north.
        heading_msg = Float64()
        heading_msg.data = -math.degrees(yaw) + 90.0
        self.__gps_heading_pub.publish(heading_msg)

        stamp = self.__node.get_clock().now().to_msg()

        # gps/fix at the GPS mount point (rear-axle center), like a real GPS antenna.
        geo = self.__local_cartesian.reverse(float(position[0]), float(position[1]), float(position[2]))
        fix_msg = NavSatFix()
        fix_msg.header.stamp = stamp
        fix_msg.header.frame_id = 'gps'
        fix_msg.status.status = NavSatStatus.STATUS_FIX
        fix_msg.status.service = NavSatStatus.SERVICE_GPS
        fix_msg.latitude = geo.lat
        fix_msg.longitude = geo.lon
        fix_msg.altitude = geo.height
        fix_msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_UNKNOWN
        self.__gps_fix_pub.publish(fix_msg)
        # The GPS sits at the rear-axle center (Car origin); shift to the
        # footprint center so every reference topic and the motion prior
        # describe the same point the tracker estimates.
        position = [
            float(position[0]) + VEHICLE_CENTER_FORWARD_OFFSET_M * math.cos(yaw),
            float(position[1]) + VEHICLE_CENTER_FORWARD_OFFSET_M * math.sin(yaw),
            float(position[2]),
        ]
        self.__publish_motion_prior(position, yaw, stamp)

        pose_array = PoseArray()
        pose_array.header.frame_id = 'world'
        pose_array.header.stamp = stamp
        pose = Pose()
        pose.position.x = float(position[0])
        pose.position.y = float(position[1])
        pose.position.z = float(position[2])
        pose.orientation = Quaternion(
            x=0.0,
            y=0.0,
            z=float(math.sin(yaw * 0.5)),
            w=float(math.cos(yaw * 0.5)),
        )
        pose_array.poses.append(pose)
        self.__reference_pose_publisher.publish(pose_array)

        pose_stamped = PoseStamped()
        pose_stamped.header = pose_array.header
        pose_stamped.pose = pose
        self.__reference_pose_stamped_publisher.publish(pose_stamped)

        point = PointStamped()
        point.header = pose_array.header
        point.point.x = pose.position.x
        point.point.y = pose.position.y
        point.point.z = pose.position.z
        self.__reference_point_publisher.publish(point)

        markers = MarkerArray()

        body = Marker()
        body.header.frame_id = 'world'
        body.header.stamp = stamp
        body.ns = f'{self.__namespace}_reference_body'
        body.id = 0
        body.type = Marker.CUBE
        body.action = Marker.ADD
        body.pose.position.x = position[0]
        body.pose.position.y = position[1]
        body.pose.position.z = VEHICLE_HEIGHT_M * 0.5
        body.pose.orientation.z = math.sin(yaw * 0.5)
        body.pose.orientation.w = math.cos(yaw * 0.5)
        body.scale.x = VEHICLE_LENGTH_M
        body.scale.y = VEHICLE_WIDTH_M
        body.scale.z = VEHICLE_HEIGHT_M
        body.color.r = 1.0
        body.color.g = 0.0
        body.color.b = 0.0
        body.color.a = 0.35
        markers.markers.append(body)

        footprint = Marker()
        footprint.header = body.header
        footprint.ns = f'{self.__namespace}_reference'
        footprint.id = 1
        footprint.type = Marker.LINE_STRIP
        footprint.action = Marker.ADD
        footprint.pose.orientation.w = 1.0
        footprint.scale.x = 0.12
        footprint.color.r = 1.0
        footprint.color.g = 0.0
        footprint.color.b = 0.0
        footprint.color.a = 1.0

        half_length = VEHICLE_LENGTH_M * 0.5
        half_width = VEHICLE_WIDTH_M * 0.5
        corners = [
            (-half_length, -half_width),
            (half_length, -half_width),
            (half_length, half_width),
            (-half_length, half_width),
            (-half_length, -half_width),
        ]
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        for local_x, local_y in corners:
            point = Point()
            point.x = position[0] + cos_yaw * local_x - sin_yaw * local_y
            point.y = position[1] + sin_yaw * local_x + cos_yaw * local_y
            point.z = 0.12
            footprint.points.append(point)
        markers.markers.append(footprint)

        label = Marker()
        label.header = footprint.header
        label.ns = f'{self.__namespace}_reference_label'
        label.id = 2
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = position[0]
        label.pose.position.y = position[1]
        label.pose.position.z = 2.0
        label.pose.orientation.w = 1.0
        label.scale.z = 0.55
        label.color.r = 1.0
        label.color.g = 0.1
        label.color.b = 0.1
        label.color.a = 1.0
        label.text = self.__namespace
        markers.markers.append(label)

        self.__reference_marker_publisher.publish(markers)

    def __publish_telemetry(self):
        # todo add disable / enable (simulate drivekit) within this node?
        # if enable disable commands arrive, they change the state within this node and will make the car stop and ignore
        # incomming commands

        vehicle_state = VehicleStateStamped()
        # todo this is all wrong. wheel.getVelocity() only gives target speed, not actual speed. getting sensor value is needed and then calculate
        # speed from distance over time with last callback ... but just lets use the gps/speed for now ... but where does that even come from? ...
        # todo 0.357 was calculated from sensordata and gps speed. wheel.getVelocity() probably gives us rad/s so we need wheel radius to calculate.
        # so one wheel is 71.4 cm?
        # vehicle_state.wheels.lf_speed.data = self.__left_rear_wheel.getVelocity() * 0.357  # use same value from rears ...
        # vehicle_state.wheels.rf_speed.data = self.__right_rear_wheel.getVelocity() * 0.357  # use same value from rears ...
        # vehicle_state.wheels.lr_speed.data = self.__left_rear_wheel.getVelocity() * 0.357
        # vehicle_state.wheels.rr_speed.data = self.__right_rear_wheel.getVelocity() * 0.357

        # todo add speed from gps
        vehicle_state.vehicle_state.wheels.lf_speed.data = self.__gps_speed_kmph
        vehicle_state.vehicle_state.wheels.rf_speed.data = self.__gps_speed_kmph
        vehicle_state.vehicle_state.wheels.lr_speed.data = self.__gps_speed_kmph
        vehicle_state.vehicle_state.wheels.rr_speed.data = self.__gps_speed_kmph

        vehicle_state.vehicle_state.drivekit.steering_enabled.data = self.__steering_enabled
        vehicle_state.vehicle_state.drivekit.throttle_enabled.data = self.__throttle_enabled
        vehicle_state.vehicle_state.drivekit.brake_enabled.data = self.__brake_enabled

        # todo probably not correct translation
        front_wheels_angle = ((self.__left_steer_sensor.getValue() + self.__right_steer_sensor.getValue()) / 2.0) * (180.0 / math.pi) * 13.9

        vehicle_state.vehicle_state.steering_wheel.steering_wheel_angle.data = front_wheels_angle * 0.978932556  # todo 0.978932556 was calculated by comparing input steer vs output steer
        vehicle_state.header.stamp = Clock().now().to_msg()

        self.__vehicle_state_pub.publish(vehicle_state)

        # Speed in km/h, same value local2gps published (it averaged the wheel speeds above).
        velocity_msg = Float64()
        velocity_msg.data = self.__gps_speed_kmph
        self.__gps_velocity_pub.publish(velocity_msg)

    def step(self):
        """Process ROS callbacks, publish reference data, and apply vehicle control."""
        self._publish_vehicle_state()
        if not self.__manual_command_received:
            self._apply_vehicle_command(self.__sinusoidal_path_steering())
            return
        self._apply_vehicle_command(self.__target_steering_rad)

    def __sinusoidal_path_steering(self) -> float:
        """ROS-convention steering that tracks y = A*sin(k*(x - x0))."""
        if self.__gps is None or self.__inertial_unit is None:
            return 0.0
        position = self.__gps.getValues()
        roll_pitch_yaw = self.__inertial_unit.getRollPitchYaw()
        if position is None or roll_pitch_yaw is None:
            return 0.0
        x = float(position[0])
        y = float(position[1])
        yaw = float(roll_pitch_yaw[2])
        if not all(math.isfinite(value) for value in (x, y, yaw)):
            return 0.0
        if self.__path_origin_x is None:
            self.__path_origin_x = x

        k = 2.0 * math.pi / self.__path_wavelength_m
        phase = k * (x - self.__path_origin_x)
        y_ref = self.__path_amplitude_m * math.sin(phase)
        slope = self.__path_amplitude_m * k * math.cos(phase)
        yaw_ref = math.atan(slope)
        curvature = (
                -self.__path_amplitude_m * k * k * math.sin(phase)
                / (1.0 + slope * slope) ** 1.5
        )

        feedforward = math.atan(WHEELBASE_M * curvature)
        cross_track_error = y - y_ref
        yaw_error = math.atan2(math.sin(yaw - yaw_ref), math.cos(yaw - yaw_ref))
        feedback = -self.__path_error_gain * cross_track_error - self.__path_yaw_gain * yaw_error
        feedback = max(-self.__path_max_feedback_rad, min(self.__path_max_feedback_rad, feedback))
        steering = feedforward + feedback
        return max(-self.__path_max_steering_rad, min(self.__path_max_steering_rad, steering))

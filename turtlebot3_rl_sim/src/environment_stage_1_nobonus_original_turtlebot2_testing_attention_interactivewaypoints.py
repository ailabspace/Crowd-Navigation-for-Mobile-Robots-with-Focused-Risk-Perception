#!/usr/bin/env python
#################################################################################
# Copyright 2018 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#################################################################################

# Authors: Gilbert #
# Added: Risk Perception of the Moving Crowd (by Hafiq Anas) #

import rospy
import numpy as np
import math
import time
import random
import threading
from math import pi
from geometry_msgs.msg import Twist, Pose
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_srvs.srv import Empty
from tf.transformations import euler_from_quaternion
from geometry_msgs.msg import Point
from geometry_msgs.msg import PointStamped
from visualization_msgs.msg import Marker
from gazebo_msgs.msg import ModelState, ModelStates, ContactsState
from gazebo_msgs.srv import GetWorldProperties, SetModelState
from std_msgs.msg import Float32MultiArray, Bool, Int32
from geometry_msgs.msg import PoseWithCovarianceStamped
from geometry_msgs.msg import PoseStamped
from tf.transformations import quaternion_from_euler

from collections import deque
from uuid import uuid4
from copy import deepcopy
from itertools import chain
import utils
import rospy


class Env:
    def __init__(self, action_dim=2, max_step=200):
        self.collision_count = 0
        self.position = Pose()
        self.pub_cmd_vel = rospy.Publisher('cmd_vel', Twist, queue_size=1)
        self.sub_odom = rospy.Subscriber('odom', Odometry, self.get_odometry)
        self.reset_proxy = rospy.ServiceProxy('gazebo/reset_simulation', Empty)
        self.reset_world = rospy.ServiceProxy('gazebo/reset_world', Empty)
        self.unpause_proxy = rospy.ServiceProxy('gazebo/unpause_physics', Empty)
        self.pause_proxy = rospy.ServiceProxy('gazebo/pause_physics', Empty)
        self.action_dim = action_dim
        # Keys CTRL + c will stop script
        rospy.on_shutdown(self.shutdown)

        # Added
        self.k_obstacle_count = 8
        self.num_obstacles = 40 # 12 - testing, 40 - training (total spawned in Gazebo)
        self.active_obstacles = 40  # curriculum: updated each episode
        self.obstacle_present_step_counts = 0
        self.ego_score_collision_prob = 0.0
        self.vel_cmd = 0.0
        self.orientation = 0.0
        self.previous_yaw = 3.14
        self.robot_yaw = 3.14
        self.linear_twist = 0.0
        self.angular_twist = 0.0
        self.previous_heading = 0.0
        self.previous_distance = 0.0
        self.episode_success = False
        self.episode_failure = False
        self.social_safety_violation_count = 0
        self.ego_safety_violation_count = 0
        self.starting_point = Point()
        self.starting_point.x = rospy.get_param("/turtlebot3/starting_pose/x")
        self.starting_point.y = rospy.get_param("/turtlebot3/starting_pose/y")
        self.starting_point.z = rospy.get_param("/turtlebot3/starting_pose/z")

        self.original_desired_point = Point()
        self.original_desired_point.x = rospy.get_param("/turtlebot3/desired_pose/x")
        self.original_desired_point.y = rospy.get_param("/turtlebot3/desired_pose/y")
        self.original_desired_point.z = rospy.get_param("/turtlebot3/desired_pose/z")

        self.waypoint_desired_point = Point()
        self.waypoint_desired_point.x = self.original_desired_point.x
        self.waypoint_desired_point.y = self.original_desired_point.y
        self.waypoint_desired_point.z = self.original_desired_point.z

        self.linear_forward_speed = rospy.get_param('/turtlebot3/linear_forward_speed')
        self.linear_turn_speed = rospy.get_param('/turtlebot3/linear_turn_speed')
        self.angular_speed = rospy.get_param('/turtlebot3/angular_speed')
        self.scan_ranges = rospy.get_param('/turtlebot3/scan_ranges')
        self.max_scan_range = rospy.get_param('/turtlebot3/max_scan_range')
        self.min_scan_range = rospy.get_param('/turtlebot3/min_scan_range')
        self.max_steps = max_step
        self.done = False

        # Current scans
        self.current_scans = [self.max_scan_range] * 359

        # Get ground truth or computed collision prob from simulator
        self.obstacles_cp = []
        self.obstacles_dto = []
        self.cp_obstacles_pose_vel = []
        rospy.Subscriber('/obstacles_cp_gt', Float32MultiArray, self.get_collision_prob_list)
        rospy.Subscriber('/obstacles_pose_vel_gt', Float32MultiArray, self.get_cp_obs_pose_vel)

        # Use GT because it is more accurate for evaluation
        rospy.Subscriber('/obstacles_dto_gt', Float32MultiArray, self.get_dto_list)
        #rospy.Subscriber('/obstacles_cp_gt', Float32MultiArray, self.get_collision_prob_list)

        #rospy.Subscriber('/obstacles_pose_vel', Float32MultiArray, self.get_cp_obs_pose_vel)
        #rospy.Subscriber('/obstacles_dto', Float32MultiArray, self.get_dto_list)

        # Collision detection with Gazebo bumpers
        rospy.Subscriber('/bumper_states', ContactsState, self.get_contact_state)
        self.collision_status = False
        
        # Reward shaping based on moving obstacle region and proximity
        self.collision_prob = 0.0 # None
        self.closest_obstacle_pose = None
        self.closest_obstacle_vel = None
        self.closest_obstacle_pose_vel = None
        self.reachable_goal_window = 0 # Radian

        # Waypoint
        self.last_checkpoint_position = None
        self.waypoint_counter = 0

        # Record total distance and average speed for evaluation
        self.prev_x = None
        self.prev_y = None
        self.total_distance = 0.0
        self.start_time = None
        self.last_time = None

        # Temporary (delete)
        self.step_reward_count = 0
        self.dtg_reward_count = 0
        self.htg_reward_count = 0
        self.dtg_penalty_count = 0
        self.htg_penalty_count = 0
        self.forward_action_reward_count = 0
        self.left_turn_action_reward_count = 0
        self.right_turn_action_reward_count = 0
        self.weak_left_turn_action_reward_count = 0
        self.weak_right_turn_action_reward_count = 0
        self.strong_left_turn_action_reward_count = 0
        self.strong_right_turn_action_reward_count = 0
        self.rotate_in_place_action_reward_count = 0
        self.stop_action_reward_count = 0
        self.social_nav_reward_count = 0
        self.last_action = "FORWARD"

        self.total_x_travelled = 0
        self.total_y_travelled = 0

        # Navigation smootherning reward
        self.speed_deque = deque([0.0])
        self.heading_deque = deque([3.14])
        self.linear_velocity = 0.0
        self.angular_velocity = 0.0

        # RVIZ visualization markers for goal and sub goals
        self.goal_pub = rospy.Publisher('/goal_point', Float32MultiArray, queue_size=1)
        self.subgoal_pub = rospy.Publisher('/subgoal_point', Float32MultiArray, queue_size=1)

        # Goal region gazebo visualization
        self.pub_model = rospy.Publisher('gazebo/set_model_state', ModelState, queue_size=1)
        self.pub_active_obstacles = rospy.Publisher('/active_obstacle_count', Int32, queue_size=1)

        # Interactive waypoint: detect when local_goal_box or global_goal_box is manually moved in Gazebo
        self._commanded_local_goal_world = None   # last world coords we sent to Gazebo for local_goal_box
        self._commanded_global_goal_world = None  # last world coords we sent to Gazebo for global_goal_box
        self._interactive_waypoint = False        # True when user has manually dragged local_goal_box
        self._autogen_moving_local = False        # True while autogen move is in-flight (suppresses false interactive detection)
        self._potential_interactive_count = 0     # consecutive off-target callbacks; latch only after N to filter transient mismatches
        self._autogen_moving_global = False       # True while a set_model_position teleport of global_goal_box is in-flight
        self._potential_interactive_global_count = 0  # hysteresis counter for global-box drag detection
        self._use_offset = True                   # mirrors the offset= arg passed to get_state
        self._waypoint_lock = threading.Lock()    # guards _commanded_local_goal_world and _autogen_moving_local
        rospy.Subscriber('/gazebo/model_states', ModelStates, self.on_model_states)

        # Sway index
        self.sway_index = 0.0

        # CP penalty tracking
        self.previous_obstacles_cp = []

        # print("PUBLISH 2D POSE ESTIMATE FOR AMCL")
        # self.publish_initial_pose(self.starting_point.x, self.starting_point.y, 3.14)

        # print("PUBLISH 2D GOAL POSE FOR AMCL")
        # self.publish_goal(self.original_desired_point.x, self.original_desired_point.y, 0.0)

    def get_collision_prob_list(self, msg):
        _data = msg.data
        data = [round(x, 3) for x in _data]
        self.obstacles_cp = data

    def get_dto_list(self, msg):
        _data = msg.data
        data = [round(x, 3) for x in _data]
        self.obstacles_dto = data

    def get_cp_obs_pose_vel(self, msg):
        _flat_data = msg.data
        flat_data = [round(x, 6) for x in _flat_data]
        cols = 4

        self.cp_obstacles_pose_vel = [flat_data[i:i + cols] for i in range(0, len(flat_data), cols)]

    def get_contact_state(self, msg):
        _state = msg.states
        if len(_state) != 0:
            self.collision_status = True
    
    def set_model_position(self, model_name, pose):
        model_object = ModelState()
        model_object.model_name = model_name
        model_object.pose.position.x = pose[0]
        model_object.pose.position.y = pose[1]
        model_object.pose.position.z = pose[2]
        # Set guard flags BEFORE publishing so on_model_states never sees
        # _autogen_moving_local=False while the box is already at the new position.
        if model_name == 'local_goal_box':
            with self._waypoint_lock:
                self._autogen_moving_local = True
                self._commanded_local_goal_world = (pose[0], pose[1])
                self._potential_interactive_count = 0
        elif model_name == 'global_goal_box':
            with self._waypoint_lock:
                self._autogen_moving_global = True
                self._commanded_global_goal_world = (pose[0], pose[1])
                self._potential_interactive_global_count = 0
        self.pub_model.publish(model_object)

    def on_model_states(self, msg):
        names = msg.name

        # --- local_goal_box ---
        if self._commanded_local_goal_world is not None and 'local_goal_box' in names:
            idx = names.index('local_goal_box')
            wx = msg.pose[idx].position.x
            wy = msg.pose[idx].position.y
            with self._waypoint_lock:
                cx, cy = self._commanded_local_goal_world
                dist = math.sqrt((wx - cx) ** 2 + (wy - cy) ** 2)
                if self._autogen_moving_local:
                    # Autogen move in flight — wait for box to arrive, suppress interactive detection
                    if dist < 0.1:
                        self._autogen_moving_local = False
                        self._potential_interactive_count = 0
                    is_interactive = False
                else:
                    # Require N consecutive off-target callbacks to filter transient
                    # Gazebo state mismatches (e.g. /gazebo/model_states reporting a
                    # stale box pose right after back-to-back set_model_state calls).
                    if dist > 0.1:
                        self._potential_interactive_count += 1
                        is_interactive = self._potential_interactive_count >= 5
                    else:
                        self._potential_interactive_count = 0
                        is_interactive = False
                    if is_interactive:
                        print("[DEBUG latch] _interactive_waypoint=True  dist=%.3f  box_world=(%.3f, %.3f)  last_cmd=(%.3f, %.3f)" % (
                            dist, wx, wy, cx, cy))
                        self._commanded_local_goal_world = (wx, wy)
                        self._interactive_waypoint = True
                        self._potential_interactive_count = 0
            if is_interactive:
                if self._use_offset:
                    self.waypoint_desired_point.x = wx - self.starting_point.x
                    self.waypoint_desired_point.y = wy - self.starting_point.y
                else:
                    self.waypoint_desired_point.x = wx
                    self.waypoint_desired_point.y = wy
                subgoal_point_msg = Float32MultiArray()
                subgoal_point_msg.data = [self.waypoint_desired_point.x, self.waypoint_desired_point.y]
                self.subgoal_pub.publish(subgoal_point_msg)
                print("[interactive local waypoint] world=(%.3f, %.3f)  waypoint_desired_point=(%.3f, %.3f)" % (
                    wx, wy, self.waypoint_desired_point.x, self.waypoint_desired_point.y))


        # --- global_goal_box ---
        if self._commanded_global_goal_world is not None and 'global_goal_box' in names:
            idx = names.index('global_goal_box')
            wx = msg.pose[idx].position.x
            wy = msg.pose[idx].position.y
            with self._waypoint_lock:
                cx, cy = self._commanded_global_goal_world
                dist = math.sqrt((wx - cx) ** 2 + (wy - cy) ** 2)
                if self._autogen_moving_global:
                    # Teleport in flight — wait for box to arrive at commanded
                    # position, suppress interactive detection. Without this,
                    # the first callback after set_model_position fires before
                    # Gazebo has moved the box, sees the stale prior pose, and
                    # latches it as a fake "user drag".
                    if dist < 0.1:
                        self._autogen_moving_global = False
                        self._potential_interactive_global_count = 0
                    is_interactive_global = False
                else:
                    if dist > 0.1:
                        self._potential_interactive_global_count += 1
                        is_interactive_global = self._potential_interactive_global_count >= 5
                    else:
                        self._potential_interactive_global_count = 0
                        is_interactive_global = False
                    if is_interactive_global:
                        self._commanded_global_goal_world = (wx, wy)
                        self._potential_interactive_global_count = 0
            if is_interactive_global:
                self.original_desired_point.x = wx
                self.original_desired_point.y = wy

                # Recompute local waypoint toward the new global goal
                robot_x = self.position.x if hasattr(self.position, 'x') else 0.0
                robot_y = self.position.y if hasattr(self.position, 'y') else 0.0
                import utils as _utils
                if self._use_offset:
                    off_robot = [robot_x - self.starting_point.x, robot_y - self.starting_point.y]
                    off_goal  = [wx - self.starting_point.x,      wy - self.starting_point.y]
                    new_wp = _utils.get_local_goal_waypoints(off_robot, off_goal, 1.0)
                    self.waypoint_desired_point.x = new_wp[0]
                    self.waypoint_desired_point.y = new_wp[1]
                    vis_wp = _utils.get_local_goal_waypoints([robot_x, robot_y], [wx, wy], 1.0)
                else:
                    new_wp = _utils.get_local_goal_waypoints([robot_x, robot_y], [wx, wy], 1.0)
                    self.waypoint_desired_point.x = new_wp[0]
                    self.waypoint_desired_point.y = new_wp[1]
                    vis_wp = new_wp

                self._interactive_waypoint = False  # re-enable autogen for new goal
                self.set_model_position('local_goal_box', [vis_wp[0], vis_wp[1], 0])

                goal_point_msg = Float32MultiArray()
                goal_point_msg.data = [wx, wy]
                self.goal_pub.publish(goal_point_msg)

                subgoal_point_msg = Float32MultiArray()
                subgoal_point_msg.data = [self.waypoint_desired_point.x, self.waypoint_desired_point.y]
                self.subgoal_pub.publish(subgoal_point_msg)

                print("[interactive global goal] world=(%.3f, %.3f)  original_desired_point=(%.3f, %.3f)  new local waypoint=(%.3f, %.3f)" % (
                    wx, wy,
                    self.original_desired_point.x, self.original_desired_point.y,
                    self.waypoint_desired_point.x, self.waypoint_desired_point.y))

    def shutdown(self):
        rospy.loginfo("Stopping TurtleBot")
        self.pub_cmd_vel.publish(Twist())
        time.sleep(1)

    def get_robot_obs_xy_diff(self, robot_pose_x, robot_pose_y, obs_pose_x, obs_pose_y):
        """
        Args:
            robot_pose_x: robot's x position
            robot_pose_y: robot's y position
            obs_pose_x: obstacle's x position
            obs_pose_y: obstacle's y position

        Returns: returns distance in x and y axis between robot and obstacle

        """
        robot_obs_x = abs(robot_pose_x - obs_pose_x)
        robot_obs_y = abs(robot_pose_y - obs_pose_y)

        return [robot_obs_x, robot_obs_y]

    def get_distance_from_point(self, pstart, p_end):
        a = np.array((pstart.x, pstart.y, pstart.z))
        b = np.array((p_end.x, p_end.y, p_end.z))

        distance = np.linalg.norm(a - b)

        return distance

    def get_distance_to_goal(self, current_position):
        distance = self.get_distance_from_point(current_position,
                                                self.waypoint_desired_point)

        return distance
    
    def get_distance_to_goal_offset(self, agent_position):
        """
        Computes Euclidean distance between agent and goal.

        :param agent_position: [x, y] of the agent (can be offset-adjusted)
        :param goal_position: [x, y] of the goal (can be offset-adjusted)
        :return: float distance
        """
        dx = self.waypoint_desired_point.x - agent_position[0]
        dy = self.waypoint_desired_point.y - agent_position[1]
        return math.hypot(dx, dy)


    def get_actual_distance_to_goal(self, current_position):
        distance = self.get_distance_from_point(current_position,
                                                self.original_desired_point)

        return distance

    def get_angle_from_point(self, current_orientation):
        current_ori_x = current_orientation.x
        current_ori_y = current_orientation.y
        current_ori_z = current_orientation.z
        current_ori_w = current_orientation.w

        orientation_list = [current_ori_x, current_ori_y, current_ori_z, current_ori_w]
        _, _, yaw = euler_from_quaternion(orientation_list)

        return yaw

    def get_heading_to_goal(self, current_position, current_orientation):
        current_pos_x = current_position.x + self.starting_point.x
        current_pos_y = current_position.y + self.starting_point.y

        yaw = self.get_angle_from_point(current_orientation)
        goal_angle = math.atan2(self.waypoint_desired_point.y - current_pos_y,
                                self.waypoint_desired_point.x - current_pos_x)

        heading = goal_angle - yaw
        if heading > pi:
            heading -= 2 * pi

        elif heading < -pi:
            heading += 2 * pi

        return heading
    
    def get_heading_to_goal_offset(self, agent_position, agent_orientation, goal_position):
        """
        Computes the heading angle between the agent's orientation and the goal direction.

        :param agent_position: [x, y] (can be offset-adjusted)
        :param agent_yaw: current orientation of the agent (in radians)
        :param goal_position: [x, y] (can be offset-adjusted)
        :return: heading angle in radians (range: -pi to pi)
        """
        dx = goal_position[0] - agent_position[0]
        dy = goal_position[1] - agent_position[1]

        agent_yaw = self.get_angle_from_point(agent_orientation)
        desired_yaw = math.atan2(dy, dx)
        heading = desired_yaw - agent_yaw

        # Normalize to [-pi, pi]
        while heading > math.pi:
            heading -= 2 * math.pi
        while heading < -math.pi:
            heading += 2 * math.pi

        return heading


    def get_odometry(self, odom):
        self.position = odom.pose.pose.position
        self.orientation = odom.pose.pose.orientation
        self.linear_twist = odom.twist.twist.linear
        self.angular_twist = odom.twist.twist.angular

        t = odom.header.stamp.to_sec()

        if self.start_time is None:
            # First odom in this episode
            self.start_time = t
            self.last_time = t
            self.prev_x = self.position.x
            self.prev_y = self.position.y
            return

        # Compute step distance
        dx = self.position.x - self.prev_x
        dy = self.position.y - self.prev_y
        dist = math.sqrt(dx * dx + dy * dy)
        self.total_distance += dist
        self.last_time = t
        self.prev_x = self.position.x
        self.prev_y = self.position.y

    def get_state(self, scan, step_counter=0, action=[0, 0], waypoint_status=True, waypoint_distance=1.0,
                  waypoint_autogen=True, offset=True):
        self._use_offset = offset
        self.waypoint_counter += 1
        # print("waypoint counter: ", self.waypoint_counter)
        """
            WAYPOINT IMPLEMENTATION STEP
        """
        if waypoint_status is True:
            if step_counter == 1 and not self._interactive_waypoint:
                # Get updated waypoints according to the Point Of Intersection at circle (Robot FOV)
                # WITH OFFSET
                if offset:
                    offset_original_agent_position = [round(self.position.x - self.starting_point.x, 3),
                                                    round(self.position.y - self.starting_point.y, 3)]
                    offset_original_desired_point = [round(self.original_desired_point.x - self.starting_point.x, 3),
                                                    round(self.original_desired_point.y - self.starting_point.y, 3)]
                    
                    goal_waypoints_offset = utils.get_local_goal_waypoints(offset_original_agent_position,
                                                                    offset_original_desired_point, waypoint_distance)
                    self.waypoint_desired_point.x = goal_waypoints_offset[0]
                    self.waypoint_desired_point.y = goal_waypoints_offset[1]

                    # For visualization purpose
                    goal_waypoints = utils.get_local_goal_waypoints([self.position.x, self.position.y],
                                                                    [self.original_desired_point.x,
                                                                    self.original_desired_point.y], waypoint_distance)
                else:
                    # Get updated waypoints according to the Point Of Intersection at circle (Robot FOV)
                    goal_waypoints = utils.get_local_goal_waypoints([self.position.x, self.position.y],
                                                                    [self.original_desired_point.x,
                                                                    self.original_desired_point.y], waypoint_distance)
                    self.waypoint_desired_point.x = goal_waypoints[0]
                    self.waypoint_desired_point.y = goal_waypoints[1]

                # Set local goal region position
                self.set_model_position('local_goal_box', [goal_waypoints[0],
                                                           goal_waypoints[1], 0])
                # Publish sub goal point
                subgoal_point_msg = Float32MultiArray()
                subgoal_point_msg.data = [self.waypoint_desired_point.x, self.waypoint_desired_point.y]
                self.subgoal_pub.publish(subgoal_point_msg)

            if waypoint_autogen is True and not self._interactive_waypoint:
                if step_counter % 40 == 0:
                    print("[DEBUG autogen FIRED] step=%d" % step_counter)
                    # Get updated waypoints according to the Point Of Intersection at circle (Robot FOV)
                    # WITH OFFSET
                    if offset:
                        offset_original_agent_position = [round(self.position.x - self.starting_point.x, 3),
                                                        round(self.position.y - self.starting_point.y, 3)]
                        offset_original_desired_point = [round(self.original_desired_point.x - self.starting_point.x, 3),
                                                        round(self.original_desired_point.y - self.starting_point.y, 3)]

                        goal_waypoints_offset = utils.get_local_goal_waypoints(offset_original_agent_position,
                                                                        offset_original_desired_point, waypoint_distance)
                        self.waypoint_desired_point.x = goal_waypoints_offset[0]
                        self.waypoint_desired_point.y = goal_waypoints_offset[1]

                        # For visualization purpose
                        goal_waypoints = utils.get_local_goal_waypoints([self.position.x, self.position.y],
                                                                        [self.original_desired_point.x,
                                                                        self.original_desired_point.y], waypoint_distance)
                    else:
                        # Get updated waypoints according to the Point Of Intersection at circle (Robot FOV)
                        goal_waypoints = utils.get_local_goal_waypoints([self.position.x, self.position.y],
                                                                        [self.original_desired_point.x,
                                                                        self.original_desired_point.y], waypoint_distance)
                        self.waypoint_desired_point.x = goal_waypoints[0]
                        self.waypoint_desired_point.y = goal_waypoints[1]

                    # Set local goal region position
                    self.set_model_position('local_goal_box', [goal_waypoints[0],
                                                               goal_waypoints[1], 0])
                    # Publish sub goal point
                    subgoal_point_msg = Float32MultiArray()
                    subgoal_point_msg.data = [self.waypoint_desired_point.x, self.waypoint_desired_point.y]
                    self.subgoal_pub.publish(subgoal_point_msg)
            elif waypoint_autogen is True and self._interactive_waypoint and step_counter % 40 == 0:
                print("[DEBUG autogen SKIPPED] step=%d  (_interactive_waypoint latched)" % step_counter)

            # if self.last_checkpoint_position is None:
            #     waypoint_distance_to_goal = round(self.get_distance_to_goal(self.position), 2)
            #     waypoint_heading_to_goal = round(self.get_heading_to_goal(self.position, self.orientation), 2)
            # else:
            #     waypoint_distance_to_goal = round(self.get_distance_to_goal(self.last_checkpoint_position), 2)
            #     waypoint_heading_to_goal = round(
            #         self.get_heading_to_goal(self.last_checkpoint_position, self.orientation), 2)

        # OFFSET HTG DTG
        if offset:
            offset_robot_position = [self.position.x - self.starting_point.x,
                                        self.position.y - self.starting_point.y]
            offset_local_goal_position = [self.waypoint_desired_point.x,
                                        self.waypoint_desired_point.y]
            
            distance_to_goal = round(self.get_distance_to_goal_offset(offset_robot_position), 2)
            heading_to_goal = round(self.get_heading_to_goal_offset(offset_robot_position, self.orientation, offset_local_goal_position), 2)

        else:
            distance_to_goal = round(self.get_distance_to_goal(self.position), 2)
            heading_to_goal = round(self.get_heading_to_goal(self.position, self.orientation), 2)
        
        actual_distance_to_goal = round(self.get_actual_distance_to_goal(self.position), 2)

        #agent_vel_x = -1.0 * (self.linear_twist.x * math.cos(self.angular_twist.z))
        #agent_vel_y = self.linear_twist.x * math.sin(self.angular_twist.z)

        agent_vel_x = self.linear_twist.x * math.cos(self.robot_yaw)
        agent_vel_y = self.linear_twist.x * math.sin(self.robot_yaw)


        obstacle_vel_x = 0.0
        obstacle_vel_y = 0.0
        self.closest_obstacle_pose = [self.position.x, self.position.y]
        self.closest_obstacle_vel = [0.0, 0.0]
        self.closest_obstacle_pose_vel = [1e-6, 1e-6, 1e-6, 1e-6] * self.k_obstacle_count
        # self.closest_obstacle_pose_vel = [-0.420495, 0.665731, 0.212, 0.271] * self.k_obstacle_count

        # Get scan ranges from sensor, reverse the scans and remove the final scan because the scan reads in an
        # anti-clockwise manner and the final scan is the same as the first scan, so it is omitted
        _scan_range = utils.get_scan_ranges(scan, self.scan_ranges, self.max_scan_range)
        current_scans = _scan_range[:]
        # current_scans = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.6011778712272644, 0.5763059258460999, 0.566904604434967, 0.5616421699523926, 0.5590272545814514, 0.5585814714431763, 0.560234785079956, 0.5642624497413635, 0.5715659856796265, 0.5855971574783325, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


        # Get cartesian coordinate of each obstacle poses from the scans.
        yaw = self.get_angle_from_point(self.orientation)
        self.robot_yaw = yaw

        # Get Ground truth CP (From simulator)
        collision_prob = self.obstacles_cp
        cp_obstacles_pose_vel = self.cp_obstacles_pose_vel
        #print("Collision Prob: ", collision_prob)
        #print("DTO: ", self.obstacles_dto)
        #print("CP Obstacles Pose Vel: ", cp_obstacles_pose_vel)

        # Get top K obstacle pose x, y and vel x, vel y
        top_k_pose_vel = cp_obstacles_pose_vel[:self.k_obstacle_count]

        # Pad with zero vectors if fewer than K
        while len(top_k_pose_vel) < self.k_obstacle_count:
            top_k_pose_vel.append([1e-6, 1e-6, 1e-6, 1e-6])
            # top_k_pose_vel.append([-self.max_scan_range, 0.0, 0.0, 0.0])

        # print("@@@@@: ", top_k_pose_vel)
        self.closest_obstacle_pose_vel = list(chain.from_iterable(top_k_pose_vel))

        # --- ORIGINAL per-obstacle counting (caused negative scores when violations > steps) — kept for easy revert ---
        # for i in range(len(self.obstacles_dto)):
        #     # if self.obstacles_dto[i] < 0.278:  # 0.354 (robot dimension width) * 78.7% of width
        #     if self.obstacles_dto[i] < 0.577:  # 0.177 (robot dimension radiys) + 0.4m
        #         self.ego_safety_violation_count += 1
        #
        # # print("####: ", self.obstacles_cp)
        # for i in range(len(self.obstacles_cp)):
        #     if self.obstacles_cp[i] > 0.4:  # 0.4 <-- original, thesis
        #         self.social_safety_violation_count += 1
        # -----------------------------------------------------------------------------------------------------------

        # Per-step boolean: count 1 violation per step if ANY obstacle is in violation.
        # Keeps social/ego safety scores bounded in [0, 1] and comparable across perception ranges.
        if any(d < 0.577 for d in self.obstacles_dto):  # 0.177 (robot radius) + 0.4m
            self.ego_safety_violation_count += 1
        if any(p > 0.4 for p in self.obstacles_cp):  # 0.4 <-- original, thesis
            self.social_safety_violation_count += 1

        print("social safety violation count: ", self.social_safety_violation_count)
        print("ego safety violation count: ", self.ego_safety_violation_count)

        # Get collision count
        if min(current_scans) < self.min_scan_range + 0.1:
           self.collision_count += 1
           print("Collision count: ", self.collision_count)

        if not self.done:
            #if min(current_scans) < self.min_scan_range:
            #    print("DONE: MINIMUM RANGE")
            #    print("MINIMUM: ", str(min(current_scans)))
            #    self.done = True

            # if step_counter > 300:
            #     print("DONE: STEP COUNTER > 300")
            #     self.done = True
            if self.collision_status is True:
                print("DONE: CONTACT COLLISION DETECTION")
                print("MINIMUM SCAN: ", str(min(current_scans)))
                self.done = True

            if self.is_in_true_desired_position(self.position):
                print("DONE: IN DESIRED POSITION")
                self.done = True

            if step_counter >= self.max_steps:
                print("DONE: STEP COUNTER > MAX STEP")
                self.done = True

        # agent_position = [round(self.position.x, 3), round(self.position.y, 3)]

        # Attempt to get agent position relative to starting point, because
        # the robot seems to only be able to go reach the goal if it starts
        # from (0, 0) position which is the position during model training
        if offset:
            agent_position = [round(self.position.x
                                    - self.starting_point.x, 3), 
                                    round(self.position.y
                                          - self.starting_point.y, 3)]
        else:
            agent_position = [round(self.position.x, 3), round(self.position.y, 3)]

        agent_orientation = [round(self.robot_yaw, 3)]
        agent_velocity = [round(action[0], 3), round(action[1], 3)]
        obstacle_position = self.closest_obstacle_pose
        obstacle_velocity = self.closest_obstacle_vel
        obstacle_position_velocity = self.closest_obstacle_pose_vel

        # DEBUG PURPOSE (DO NOT USE)
        # obstacle_position_velocity = [1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06, 1e-06]


        #  no CP (ablation)
        # obstacle_position_velocity = [self.position.x, self.position.y, 0.0, 0.0] * self.k_obstacle_count

        goal_heading_distance = [heading_to_goal, distance_to_goal]
        general_obs_distance = current_scans
        self.current_scans = current_scans
        # print("AAAAAAAAAA: ", len(self.current_scans))

        #if step_counter == 2:
        #    self.reachable_goal_window = heading_to_goal
        #print("GOAL WINDOW:", self.reachable_goal_window)

        # Navigation smoothness
        self.speed_deque.append(self.linear_velocity)
        if len(self.speed_deque) > 2:
            self.speed_deque.popleft()

        self.heading_deque.append(self.robot_yaw)
        if len(self.heading_deque) > 2:
            self.heading_deque.popleft()

        #print("speed deque: ", self.speed_deque)
        #print("heading deque: ", self.heading_deque)

        if step_counter == 2:
            if abs(self.reachable_goal_window) > math.degrees(90):
                self.reachable_goal_window = math.degrees(90)
            else:
                self.reachable_goal_window = abs(heading_to_goal)
            #print("GOAL WINDOW: ", self.reachable_goal_window)

        # Normalize laserscans
        norm_general_obs_distance = utils.normalize_range(general_obs_distance, self.min_scan_range, self.max_scan_range, self.min_scan_range, 1.0)

        # 8/7/2025 turtlebot2_second_movingobstacle_groundtruth (normalized to test with changing max scan range during testing)
        # state = (norm_general_obs_distance + goal_heading_distance + agent_position + agent_orientation + agent_velocity
        #          + obstacle_position_velocity)# + [self.collision_prob]

        # 20/6/2025 turtlebot2_second_movingobstacle_groundtruth
        # state = (general_obs_distance + goal_heading_distance + agent_position + agent_orientation + agent_velocity
        #          + obstacle_position_velocity)# + [self.collision_prob]
        
        # 15/10/2025 turtlebot2_second_movingobstacle_groundtruth (removed all absolute observation for perm invariance)
        # obstacle position velocity is also relative
        # 21/7/2026 low-level controller: 4-input observation only, laserscans omitted
        # Layout: [v, w, htg, dtg]  (agent_velocity = [v, w], goal_heading_distance = [htg, dtg])
        # state = (agent_velocity + goal_heading_distance)
        
        # 20/6/2025 turtlebot2_second_movingobstacle_groundtruth_relativestates
        state = (general_obs_distance + goal_heading_distance + obstacle_position_velocity)# + [self.collision_prob]

        # 26/6/2025 turtlebot2_second_movingobstacle_groundtruth without CP (ablation)
        # state = general_obs_distance + goal_heading_distance + agent_position + agent_orientation + agent_velocity
        
        # 8/7/2025 turtlebot2_second_movingobstacle_groundtruth (normalized to test with changing max scan range during testing)
        # state = norm_general_obs_distance + goal_heading_distance + agent_position + agent_orientation + agent_velocity

        #state = goal_heading_distance
        rounded_general_obs_distance = [round(elem, 3) for elem in current_scans]
        # print("SCANS:", general_obs_distance)
        # print("NORM SCANS:", norm_general_obs_distance)
        print("HTG/DTG:", goal_heading_distance)
        # print("AGENT X/Y:", agent_position)
        # print("AGENT YAW:", agent_orientation)
        # print("AGENT VEL X/Y:", agent_velocity)
        print("CP OBSTACLE POSE VEL:", obstacle_position_velocity)
        # print("STATE BEFORE: ", state)

        """ Normalize states """
        #norm_general_obs_distance = [utils.normalize(x, self.min_scan_range, self.max_scan_range) for x in general_obs_distance]
        #norm_goal_distance = [utils.normalize(distance_to_goal, 0.0, 1.0)]
        #norm_goal_heading = [utils.normalize(heading_to_goal, -math.pi, math.pi)]

        #state = (norm_general_obs_distance + [distance_to_goal] + [heading_to_goal] + agent_position +
        #         agent_orientation + agent_velocity + obstacle_position_velocity)# + [self.collision_prob]

        # print("STATE AFTER: ", state)
        # print(len(state))

        # Round items in state to 5 decimal places
        state = list(np.around(np.array(state), 5))
        print(" State scans: ", len(general_obs_distance))
        print(" State goal: ", goal_heading_distance)
        print(" State agent vel: ", agent_velocity)

        # print(state)

        return state, self.done

    def compute_reward(self, state, step_counter, done, waypoint_status=True, waypoint_distance=1.0, offset=True):
        current_distance = state[360]
        current_heading = state[359]
        #print("current distance:", current_distance)
        #print("current heading:", current_heading)

        distance_difference = self.previous_distance - current_distance
        heading_difference = self.previous_heading - current_heading
        self.heading_difference = heading_difference

        step_reward = -2 #-0.05
        htg_reward = 0
        dtg_reward = 0
        waypoint_reward = 0
        dto_reward = 0
        collision_reward = 0
        cp_penalty = 0.0
        path_smooth_reward = 0

        # Distance to goal reward
        if distance_difference < 0:
            self.dtg_penalty_count += 1
            #print("farther dtg")
            dtg_reward = 0
        if distance_difference > 0:
            self.dtg_reward_count += 1
            #print("closer dtg")
            dtg_reward = 1

        # Heading to goal reward
        if heading_difference < 0:
            # print(self.heading_difference)
            if current_heading > 0 and self.previous_heading < 0:
                self.htg_reward_count += 1
                #print("closer htg")
                htg_reward = 1
            if current_heading < 0 and self.previous_heading < 0:
                self.htg_reward_count += 1
                #print("closer htg")
                htg_reward = 1
            if current_heading < 0 and self.previous_heading > 0:
                self.htg_reward_count += 1
                #print("closer htg")
                htg_reward = 1
            if current_heading > 0 and self.previous_heading > 0:
                self.htg_penalty_count += 1
                #print("farther htg")
                htg_reward = 0
        if heading_difference > 0:
            # print(self.heading_difference)
            if current_heading < 0 and self.previous_heading > 0:
                self.htg_reward_count += 1
                #print("closer htg")
                htg_reward = 1
            if current_heading > 0 and self.previous_heading > 0:
                self.htg_reward_count += 1
                #print("closer htg")
                htg_reward = 1
            if current_heading > 0 and self.previous_heading < 0:
                self.htg_reward_count += 1
                #print("closer htg")
                htg_reward = 1
            if current_heading < 0 and self.previous_heading < 0:
                self.htg_penalty_count += 1
                #print("farther htg")
                htg_reward = 0

        # Waypoint reward
        if waypoint_status is 1:
            if self.is_in_desired_position(self.position):
                self.waypoint_counter = 0
                rospy.loginfo("Reached waypoint position!!")
                self.last_checkpoint_position = self.position

                # Get updated waypoints according to the Point Of Intersection at circle (Robot FOV)
                # WITH OFFSET
                # offset_original_agent_position = [round(self.position.x - self.starting_point.x, 3),
                #                                 round(self.position.y - self.starting_point.y, 3)]
                # offset_original_desired_point = [round(self.original_desired_point.x - self.starting_point.x, 3),
                #                                 round(self.original_desired_point.y - self.starting_point.y, 3)]
                                                
                # goal_waypoints = utils.get_local_goal_waypoints(offset_original_agent_position,
                #                                                 offset_original_desired_point, 0.5)
                
                goal_waypoints = utils.get_local_goal_waypoints([self.position.x, self.position.y],
                                                                [self.original_desired_point.x,
                                                                 self.original_desired_point.y], 0.5)

                self.waypoint_desired_point.x = goal_waypoints[0]
                self.waypoint_desired_point.y = goal_waypoints[1]

                # Get updated waypoints according to the Point Of Intersection at circle (Robot FOV)
                # WITH OFFSET
                # offset_original_agent_position = [round(self.position.x - self.starting_point.x, 3),
                #                                 round(self.position.y - self.starting_point.y, 3)]
                # offset_original_desired_point = [round(self.original_desired_point.x - self.starting_point.x, 3),
                #                                 round(self.original_desired_point.y - self.starting_point.y, 3)]
                                                
                # goal_waypoints = utils.get_local_goal_waypoints(offset_original_agent_position,
                                                                # offset_original_desired_point, 0.5)
                
                # Set local goal region position
                goal_waypoints = utils.get_local_goal_waypoints([self.position.x, self.position.y],
                                                                [self.original_desired_point.x,
                                                                 self.original_desired_point.y], 0.5)
                waypoint_reward = 200
                # Set local goal region position
                self.set_model_position('local_goal_box', [self.waypoint_desired_point.x,
                                                           self.waypoint_desired_point.y, 0])
                
        if waypoint_status is True:
            if offset:
                offset_original_agent_position = [round(self.position.x - self.starting_point.x, 3),
                                                    round(self.position.y - self.starting_point.y, 3)]
                offset_original_desired_point = [round(self.original_desired_point.x - self.starting_point.x, 3),
                                                round(self.original_desired_point.y - self.starting_point.y, 3)]
                if self.is_in_desired_position_offset(offset_original_agent_position):
                    self.waypoint_counter = 0
                    rospy.loginfo("Reached waypoint position!!")
                    self.last_checkpoint_position = offset_original_agent_position

                    # Get updated waypoints according to the Point Of Intersection at circle (Robot FOV)
                    # WITH OFFSET                         
                    goal_waypoints_offset = utils.get_local_goal_waypoints(offset_original_agent_position,
                                                                    offset_original_desired_point, waypoint_distance)

                    self.waypoint_desired_point.x = goal_waypoints_offset[0]
                    self.waypoint_desired_point.y = goal_waypoints_offset[1]

                    waypoint_reward = 200

                    # For visualization purpose
                    goal_waypoints = utils.get_local_goal_waypoints(
                        [self.position.x, self.position.y],
                        [self.original_desired_point.x, self.original_desired_point.y],
                        waypoint_distance
                    )

                    # Set local goal region position
                    self.set_model_position('local_goal_box', [
                        goal_waypoints[0],
                        goal_waypoints[1],
                        0
                    ])
                    # Publish sub goal point
                    subgoal_point_msg = Float32MultiArray()
                    subgoal_point_msg.data = [self.waypoint_desired_point.x, self.waypoint_desired_point.y]
                    self.subgoal_pub.publish(subgoal_point_msg)
            else:
                if self.is_in_desired_position(self.position):
                    self.waypoint_counter = 0
                    rospy.loginfo("Reached waypoint position!!")
                    self.last_checkpoint_position = self.position

                    goal_waypoints = utils.get_local_goal_waypoints(
                        [self.position.x, self.position.y],
                        [self.original_desired_point.x, self.original_desired_point.y],
                        waypoint_distance
                    )

                    self.waypoint_desired_point.x = goal_waypoints[0]
                    self.waypoint_desired_point.y = goal_waypoints[1]

                    waypoint_reward = 200

                    # Set local goal region position
                    self.set_model_position('local_goal_box', [
                        self.waypoint_desired_point.x,
                        self.waypoint_desired_point.y,
                        0
                    ])
                    # Publish sub goal point
                    subgoal_point_msg = Float32MultiArray()
                    subgoal_point_msg.data = [self.waypoint_desired_point.x, self.waypoint_desired_point.y]
                    self.subgoal_pub.publish(subgoal_point_msg)


        # Close to obstacle reward
        #min_dto = min(self.current_scans)
        #if min_dto < 0.25:
        #    dto_reward = -0.1 + (min_dto / 2.0)
        #    print("DTO REWARD : ", dto_reward)

        # Collision reward
        #if min(self.current_scans) < self.min_scan_range + 0.1:
        #    collision_reward = -0.25
        #    print("COLLISION REWARD: ", collision_reward)

        # New DTG and HTG rewards - more intermediary rewards that awards based on distance value
        # previous DTG rewards awards static value for even the smallest incremental improvement which does not
        # differentiate good and bad progress towards goal
        #dtg_reward = 10.0 * distance_difference
        #htg_reward = 2.0 * math.cos(current_heading) # 0.5
        #print("D difference:", distance_difference)
        #print("H difference:", heading_difference)
        #print("DTG REWARD: ", dtg_reward)
        #print("HTG REWARD: ", htg_reward)

        # Path smoothness reward: penalize large changes in angular velociy
        path_smooth_reward = -(2.0 * (self.angular_velocity ** 2))

        # --- ORIGINAL CP penalty (pre-cap, hard threshold) — kept for easy revert ---
        # if len(self.previous_obstacles_cp) > 0 and len(self.obstacles_cp) > 0:
        #     min_len = min(len(self.previous_obstacles_cp), len(self.obstacles_cp))
        #     cp_changes = [self.obstacles_cp[i] - self.previous_obstacles_cp[i] for i in range(min_len)]
        #     significant_changes = [c for c in cp_changes if c > 0.02]
        #     if significant_changes:
        #         cp_penalty = -sum(significant_changes) * 10
        # ---------------------------------------------------------------------------

        # CP penalty: penalise CP increases above a 0.02 noise floor, capped at -2.0 per step
        print(len(self.previous_obstacles_cp))
        print(len(self.obstacles_cp))
        if len(self.previous_obstacles_cp) > 0 and len(self.obstacles_cp) > 0:
            min_len = min(len(self.previous_obstacles_cp), len(self.obstacles_cp))
            cp_changes = [self.obstacles_cp[i] - self.previous_obstacles_cp[i] for i in range(min_len)]
            soft_changes = [max(0.0, c - 0.02) for c in cp_changes]
            cp_penalty = max(-2.0, -sum(soft_changes) * 10)
        self.previous_obstacles_cp = list(self.obstacles_cp)
        print("CP PENALTY: ", cp_penalty)

        non_terminating_reward = step_reward + dtg_reward + htg_reward + waypoint_reward + path_smooth_reward + cp_penalty  # + steering_velocity_reward + navigation_smoothen_reward + intermediate_cp_penalty  # + action_reward
        #non_terminating_reward = waypoint_reward + dto_reward + collision_reward + dtg_reward + htg_reward + step_reward
        self.step_reward_count += 1

        if self.last_action is not None:
            reward = non_terminating_reward

        self.previous_distance = current_distance
        self.previous_heading = current_heading

        if done:
            print("step penalty count: ", str(self.step_reward_count))
            print("dtg reward count: ", str(self.dtg_reward_count))
            print("dtg penalty count: ", str(self.dtg_penalty_count))
            print("htg reward count: ", str(self.htg_reward_count))
            print("htg penalty count: ", str(self.htg_penalty_count))
            print("forward action reward count: ", str(self.forward_action_reward_count))
            print("left action reward count: ", str(self.left_turn_action_reward_count))
            print("right action reward count: ", str(self.right_turn_action_reward_count))
            print("stop action reward count: ", str(self.stop_action_reward_count))
            print("social nav reward count: ", str(self.social_nav_reward_count))
            print("----------------------------")
            if self.is_in_true_desired_position(self.position):
                # Strict waypoint completion: only count as success if the local
                # waypoint has converged onto the global goal. Reaching the global
                # goal directly without completing the intermediate waypoints is
                # classified as a failure (no goal reward, full collision penalty).
                if self._use_offset:
                    wp_world_x = self.waypoint_desired_point.x + self.starting_point.x
                    wp_world_y = self.waypoint_desired_point.y + self.starting_point.y
                else:
                    wp_world_x = self.waypoint_desired_point.x
                    wp_world_y = self.waypoint_desired_point.y
                local_to_global_dist = math.sqrt(
                    (wp_world_x - self.original_desired_point.x) ** 2 +
                    (wp_world_y - self.original_desired_point.y) ** 2
                )
                if local_to_global_dist < 0.3:
                    rospy.loginfo("Reached goal position!!")
                    self.episode_failure = False
                    self.episode_success = True
                    goal_reward = 200
                    reward = goal_reward + non_terminating_reward
                else:
                    rospy.loginfo("Reached global goal without completing waypoints (dist=%.3f) — failure" % local_to_global_dist)
                    self.episode_failure = True
                    self.episode_success = False
                    collision_reward = -200
                    reward = collision_reward + non_terminating_reward
            else:
                rospy.loginfo("Collision!!")
                self.episode_failure = True
                self.episode_success = False
                collision_reward = -200
                reward = collision_reward + non_terminating_reward
            self.pub_cmd_vel.publish(Twist())

        return reward, done

    def step(self, action, step_counter, mode="discrete"):
        if mode == "discrete":
            if action == 0:  # FORWARD
                linear_speed = self.linear_forward_speed
                angular_speed = 0.0
                self.last_action = "FORWARDS"
            elif action == 1:  # LEFT
                linear_speed = self.linear_turn_speed
                angular_speed = self.angular_speed
                self.last_action = "TURN_LEFT"
            elif action == 2:  # RIGHT
                linear_speed =  self.linear_turn_speed
                angular_speed = -1 * self.angular_speed
                self.last_action = "TURN_RIGHT"
        else:
            linear_speed = action[0]
            angular_speed = action[1]
            self.angular_velocity = action[1]
            if linear_speed >= 0 and (((1.0 / 16.0) * -2.0) <= angular_speed <= (1.0 / 16.0) * 2.0):
                self.last_action = "FORWARD"
            elif linear_speed >= 0 and angular_speed > 0:
                self.last_action = "TURN_LEFT"
            elif linear_speed >= 0 and angular_speed < 0:
                self.last_action = "TURN_RIGHT"
            elif linear_speed == 0 and angular_speed == 0:
                self.last_action = "STOP"

        vel_cmd = Twist()
        vel_cmd.linear.x = linear_speed
        vel_cmd.angular.z = angular_speed
        self.vel_cmd = vel_cmd

        self.linear_velocity = vel_cmd.linear.x

        # Execute the actions to move the robot for 1 timestep
        # When running ROS navigation stack, don't use self.pub_cmd_vel.publish(vel_cmd)

        # start_timestep = time.time()
        self.pub_cmd_vel.publish(vel_cmd)
        # time.sleep(0.5) #time.sleep(0.15) # Removed due, need to add timesleep based on difference
        # between actual timestep and set time step
        # e.g actual timestep = 0.32s, set = 0.4s. so, time sleep is at .08s.
        #end_timestep = time.time() - start_timestep
        #print("Actual timestep###:", end_timestep)
        #if end_timestep <  0.15: # For turtlebot3, default 0.15, 0.0889 is based on ground truth simulator
        #    time.sleep(0.15 - end_timestep)
        #    end_timestep += 0.15 - end_timestep# + 0.1  # Without 0.1, the velocity is doubled
        #print("Fixed Actual timestep###:", end_timestep)
        # Update previous robot yaw, to check for heading changes, for RVIZ tracking visualization
        self.previous_yaw = self.robot_yaw

        data = None
        while data is None:
            try:
                data = rospy.wait_for_message('scan', LaserScan, timeout=5)
            except:
                pass

        state, done = self.get_state(data, step_counter, action)
        reward, done = self.compute_reward(state, step_counter, done)

        return np.asarray(state), reward, done

    def reset(self, random_goal=False, random_start=False, episode=None):
        if episode is not None:
            self.active_obstacles = self._get_curriculum_count(episode)
            rospy.logwarn("CURRICULUM: episode %d → %d active obstacles" % (episode, self.active_obstacles))
        self.pub_active_obstacles.publish(Int32(data=self.active_obstacles))
        self.pub_cmd_vel.publish(Twist())  # Stop robot before resetting world
        # Null out tracked positions before reset_world fires so stale model_states
        # callbacks are ignored until set_model_position re-arms them below.
        self._commanded_local_goal_world = None
        self._commanded_global_goal_world = None
        self._interactive_waypoint = False
        self._autogen_moving_local = False
        self._autogen_moving_global = False
        self._potential_interactive_global_count = 0
        rospy.wait_for_service('gazebo/reset_simulation')
        start_position_X = self.starting_point.x
        start_position_Y = self.starting_point.y
        if random_start is True:
            start_position_X = random.uniform(-5, 5)
            start_position_Y = random.uniform(-5, 5)
            self.starting_point.x = start_position_X
            self.starting_point.y = start_position_Y
        try:
            print("RESET WORLD")
            self.reset_world()

            print("SENDING RESET SIGNAL")
            pub = rospy.Publisher('/reset_world_signal', Bool, queue_size=10)
            # Wait for publisher connection
            #rospy.sleep(1.0)  # Or use rospy.wait_for_message() if subscriber is guaranteed
            pub.publish(Bool(data=True))

            #print("RESET PROXY")
            #self.reset_proxy()
            self.reset_all_obstacle_poses()
            # Set wall model pose
            # self.set_model_position('12by12wall', [0.0, 24.0, 0])

            # print("RESET PROXY")
            # self.reset_proxy()
            # self.reset_proxy() # Cause humanrgb2xys to shut down, gazebo error

            ## ROS Navigation stack stuff
            # print("CLEARING COSTMAP")
            # self.clear_costmaps()

            # print("PUBLISH 2D POSE ESTIMATE FOR AMCL")
            # self.publish_initial_pose(start_position_X, start_position_Y, 3.14)

            # print("PUBLISH 2D GOAL POSE FOR AMCL")
            # self.publish_goal(self.original_desired_point.x, self.original_desired_point.y, 0.0)

            print("RESET MODEL PROXY")
            state_msg = ModelState()
            state_msg.model_name = 'mobile_base'
            state_msg.pose.position.x = start_position_X
            state_msg.pose.position.y = start_position_Y
            state_msg.pose.position.z = 0.0
            state_msg.pose.orientation.x = 0.0
            state_msg.pose.orientation.y = 0.0
            state_msg.pose.orientation.z = 3.14
            state_msg.pose.orientation.w = 0
            set_state = rospy.ServiceProxy("gazebo/set_model_state", SetModelState)
            resp = set_state(state_msg)
            self.pub_cmd_vel.publish(Twist())  # Zero velocity after teleport

            # Make sure sim is running before reset operations
            try:
                self.unpause_proxy()
            except rospy.ServiceException:
                pass

            self.reset_all_obstacle_poses() # ONLY RUN WITH GT TRAINING, NOT PEDSIM
            """
                RANDOMIZE GOAL POINT - Use +/- 5.5 for B0 training environment, +/- 2.0 for the original training environment
            """
            value = 2.0
            if random_goal is True:
                self.original_desired_point.x = random.uniform(-value, value)
                if -1.414 < self.original_desired_point.x < 1.414:
                    while True:
                        # print("############################")
                        self.original_desired_point.x = random.uniform(-value, value)
                        # print(self.original_desired_point.x)
                        if self.original_desired_point.x < -1.414 or self.original_desired_point.x > 1.414:
                            # print("### OKOKOKOKOKOK")
                            break
                self.original_desired_point.y = random.uniform(-value, value)
                if -1.414 < self.original_desired_point.y < 1.414:
                    while True:
                        # print("@@@@@@@@@@@@@@@@@@@@@@@@@@@@")
                        self.original_desired_point.y = random.uniform(-value, value)
                        if self.original_desired_point.y < -1.414 or self.original_desired_point.y > 1.414:
                            # print("@@@ OKOKOKOKOKOK")
                            break
                self.waypoint_desired_point.x = self.original_desired_point.x
                self.waypoint_desired_point.y = self.original_desired_point.y
                # print("NEW X: ", self.original_desired_point.x)
                # print("NEW Y: ", self.original_desired_point.y)
        except rospy.ServiceException as e:
            print("gazebo/reset_simulation service call failed")

        data = None
        scan_retries = 0
        while data is None:
            try:
                data = rospy.wait_for_message('scan', LaserScan, timeout=5)
            except:
                scan_retries += 1
                rospy.logwarn("Waiting for scan data after reset... (attempt %d)" % scan_retries)
                if scan_retries % 3 == 0:
                    rospy.logwarn("Nudging Gazebo physics...")
                    self.unpause_proxy()

        # Set global goal region position
        self.set_model_position('global_goal_box', [self.original_desired_point.x,
                                               self.original_desired_point.y, 0])
        # Publish goal point
        goal_point_msg = Float32MultiArray()
        goal_point_msg.data = [self.original_desired_point.x, self.original_desired_point.y]
        self.goal_pub.publish(goal_point_msg)

        # Get initial heading and distance to goal
        self.previous_distance = self.get_distance_to_goal(self.position)
        self.previous_heading = self.get_heading_to_goal(self.position, self.orientation)
        self.previous_yaw = 3.14
        state, _ = self.get_state(data)

        # Temporary (delete)
        self.step_reward_count = 0
        self.dtg_reward_count = 0
        self.htg_reward_count = 0
        self.dtg_penalty_count = 0
        self.htg_penalty_count = 0
        self.forward_action_reward_count = 0
        self.strong_right_turn_action_reward_count = 0
        self.strong_left_turn_action_reward_count = 0
        self.weak_right_turn_action_reward_count = 0
        self.weak_left_turn_action_reward_count = 0
        self.rotate_in_place_action_reward_count = 0
        self.social_safety_violation_count = 0
        self.ego_safety_violation_count = 0
        self.obstacle_present_step_counts = 0
        self.collision_count = 0
        self.collision_status = False
        self.previous_obstacles_cp = []

        # Reset variables for recording average total distance and speed
        self.prev_x = None
        self.prev_y = None
        self.total_distance = 0.0
        self.start_time = None
        self.last_time = None

        return np.asarray(state)

    def _get_curriculum_count(self, episode):
        if episode < 100:
            return 0
        elif episode < 200:
            return 5
        elif episode < 300:
            return 10
        elif episode < 400:
            return 20
        elif episode < 500:
            return 30
        else:
            return 40 #40

    def reset_all_obstacle_poses(self):
        # Wait for the services to be available
        rospy.wait_for_service('/gazebo/get_world_properties')
        rospy.wait_for_service('/gazebo/set_model_state')

        try:
            # Pause physics so models don't fall or jitter while being teleported
            self.pause_proxy()

            # Get the world properties to retrieve all model names
            get_world_properties = rospy.ServiceProxy('/gazebo/get_world_properties', GetWorldProperties)
            world_properties = get_world_properties()

            # Prepare the service proxy for setting model states
            set_model_state = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)

            # Loop through all models and reset their poses
            # for i in range(11):
            #     # Set the desired initial pose for each model
            #     # Here we set the pose to the origin (0, 0, 0) with no rotation
            #     model_state = ModelState()
            #     model_state.model_name = "obstacle_" + str(i + 1)
            #     model_state.pose.position.x = random.uniform(-3.0, 3.0)
            #     model_state.pose.position.y = random.uniform(-3.0, 3.0)
            #     dist_robot_obstacle = math.sqrt((model_state.pose.position.x - self.starting_point.x) ** 2 + (model_state.pose.position.y - self.starting_point.y) ** 2)
            #     while dist_robot_obstacle < 1.0:
            #         # print("obstacle: " + str(i) + " = " + str(dist_robot_obstacle))
            #         model_state.pose.position.x = random.uniform(-3.0, 3.0)
            #         model_state.pose.position.y = random.uniform(-3.0, 3.0)
            #         dist_robot_obstacle = math.sqrt((model_state.pose.position.x - self.starting_point.x) ** 2 + (
            #                     model_state.pose.position.y - self.starting_point.y) ** 2)
            #         if dist_robot_obstacle > 1.0:
            #             break
            #     model_state.pose.position.z = 0.0
            #     model_state.pose.orientation.x = 0.0
            #     model_state.pose.orientation.y = 0.0
            #     model_state.pose.orientation.z = 0.0
            #     model_state.pose.orientation.w = 1.0

            #     # Call the service to reset the model's pose
            #     set_model_state(model_state)

            # Loop through all models and reset their poses
            # Minimum allowed distance between obstacles and from robot
            # 2.0 if b0 environment
            # 1.0 if original training environment
            min_dist_robot = 1.0

            # Testing
            # 1.0 if b0 environment
            # 0.5 if original training environment
            min_dist_obstacles = 0.5   # adjust depending on obstacle size

            # Training
            #min_dist_obstacles = 1.0

            placed_positions = []

            for i in range(self.num_obstacles):
                model_state = ModelState()
                model_state.model_name = "obstacle_" + str(i + 1)

                if i < self.active_obstacles:
                    # Place this obstacle randomly in the environment
                    while True:
                        # Training # -/+ 4.0 for b0 environment, -/+ 2.0 for original train environment
                        x = random.uniform(-2.4, 2.4)
                        y = random.uniform(-2.4, 2.4)

                        # Check distance to robot
                        dist_robot_obstacle = math.sqrt((x - self.starting_point.x) ** 2 +
                                                        (y - self.starting_point.y) ** 2)
                        if dist_robot_obstacle < min_dist_robot:
                            continue  # too close to robot, retry

                        # Check distance to other obstacles
                        too_close = False
                        for (ox, oy) in placed_positions:
                            d = math.sqrt((x - ox) ** 2 + (y - oy) ** 2)
                            if d < min_dist_obstacles:
                                too_close = True
                                break
                        if too_close:
                            continue  # too close to another obstacle, retry

                        # Passed all checks → accept position
                        model_state.pose.position.x = x
                        model_state.pose.position.y = y
                        placed_positions.append((x, y))
                        break
                else:
                    # Park inactive obstacles far outside the environment
                    model_state.pose.position.x = 100.0 + i
                    model_state.pose.position.y = 100.0

                # Fill in the rest of the pose
                model_state.pose.position.z = 0.3  # half of 0.6m model height so base rests on ground
                model_state.pose.orientation.x = 0.0
                model_state.pose.orientation.y = 0.0
                model_state.pose.orientation.z = 0.0
                model_state.pose.orientation.w = 1.0

                # Call the service to reset the model's pose
                set_model_state(model_state)

            rospy.loginfo("All model poses have been reset.")

        except rospy.ServiceException as e:
            rospy.logerr("Service call failed: %s" % e)
        finally:
            self.unpause_proxy()

    def get_episode_status(self):

        return self.episode_success, self.episode_failure

    def get_social_safety_violation_status(self, step):
        # Obstacle present step counts means the total steps where an obstacle is detected within the robot's FOV
        # Otherwise, "step" just takes in all total number of steps regardless if it sees an obstacle or not
        # social_safety_score = 1.0 - ((self.social_safety_violation_count * 1.0) / self.obstacle_present_step_counts)
        social_safety_score = 1.0 - ((self.social_safety_violation_count * 1.0) / step)

        return social_safety_score

    def get_ego_safety_violation_status(self, step):
        # Obstacle present step counts means the total steps where an obstacle is detected within the robot's FOV
        # Otherwise, "step" just  takes in all total number of steps regardless if it sees an obstacle or not
        # ego_safety_score = 1.0 - ((self.ego_safety_violation_count * 1.0) / self.obstacle_present_step_counts)
        ego_safety_score = 1.0 - ((self.ego_safety_violation_count * 1.0) / step)

        return ego_safety_score

    def get_collisions_status(self):
        return self.collision_count

    def get_sway_index(self):

        return self.sway_index
    
    def get_average_speed(self):
        # Called when an episode ends
        if self.start_time is None or self.last_time is None:
            rospy.logwarn("No odometry data received during episode.")
            return
        elapsed = self.last_time - self.start_time
        avg_speed = self.total_distance / elapsed if elapsed > 0 else 0.0
        
        return avg_speed

    def get_total_distance(self):
        # Called when an episode ends
        if self.start_time is None or self.last_time is None:
            rospy.logwarn("No odometry data received during episode.")
            return
        elapsed = self.last_time - self.start_time
        avg_speed = self.total_distance / elapsed if elapsed > 0 else 0.0
        
        return self.total_distance

    def is_in_desired_position(self, current_position, epsilon=0.2):  # originally 0.2, changed to 0.20 for training
        is_in_desired_pos = False

        x_pos_plus = self.waypoint_desired_point.x + epsilon
        x_pos_minus = self.waypoint_desired_point.x - epsilon
        y_pos_plus = self.waypoint_desired_point.y + epsilon
        y_pos_minus = self.waypoint_desired_point.y - epsilon

        x_current = current_position.x
        y_current = current_position.y

        x_pos_are_close = (x_current <= x_pos_plus) and (x_current > x_pos_minus)
        y_pos_are_close = (y_current <= y_pos_plus) and (y_current > y_pos_minus)

        is_in_desired_pos = x_pos_are_close and y_pos_are_close

        return is_in_desired_pos

    def is_in_desired_position_offset(self, current_position, epsilon=0.2):  # originally 0.2, changed to 0.40 for training
        is_in_desired_pos = False

        x_pos_plus = self.waypoint_desired_point.x + epsilon
        x_pos_minus = self.waypoint_desired_point.x - epsilon
        y_pos_plus = self.waypoint_desired_point.y + epsilon
        y_pos_minus = self.waypoint_desired_point.y - epsilon

        x_current = current_position[0]
        y_current = current_position[1]

        x_pos_are_close = (x_current <= x_pos_plus) and (x_current > x_pos_minus)
        y_pos_are_close = (y_current <= y_pos_plus) and (y_current > y_pos_minus)

        is_in_desired_pos = x_pos_are_close and y_pos_are_close

        return is_in_desired_pos
    
    def is_in_true_desired_position(self, current_position, epsilon=0.2):  # originally 0.2, changed to 0.40 for training
        is_in_desired_pos = False

        x_pos_plus = self.original_desired_point.x + epsilon
        x_pos_minus = self.original_desired_point.x - epsilon
        y_pos_plus = self.original_desired_point.y + epsilon
        y_pos_minus = self.original_desired_point.y - epsilon

        x_current = current_position.x
        y_current = current_position.y

        x_pos_are_close = (x_current <= x_pos_plus) and (x_current > x_pos_minus)
        y_pos_are_close = (y_current <= y_pos_plus) and (y_current > y_pos_minus)

        is_in_desired_pos = x_pos_are_close and y_pos_are_close

        return is_in_desired_pos

    # Sway index (robot navigation evaluation metrics for smooth navigation)
    def sum_squared_angular_differences(self, actions):
        """
        Calculate the sum of squared differences between consecutive angular actions.

        Parameters:
        actions (list or numpy array): A list or array of angular actions (in radians or degrees).

        Returns:
        float: The sum of squared differences between consecutive angular actions.
        """
        # Convert actions to a numpy array if it's a list
        actions = np.array(actions)

        # Calculate the differences between consecutive actions
        differences = np.diff(actions)

        # Calculate the sum of squared differences
        sum_squared_diff = np.sum(differences ** 2)

        return sum_squared_diff
    

    # Publish initial pose for AMCL global localization
    def publish_initial_pose(self, x, y, yaw):
        pub = rospy.Publisher("/initialpose", PoseWithCovarianceStamped, queue_size=10)

        msg = PoseWithCovarianceStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "map"   # must match your global frame

        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.position.z = 0.0

        # Convert yaw to quaternion
        q = quaternion_from_euler(0, 0, yaw)
        msg.pose.pose.orientation.x = q[0]
        msg.pose.pose.orientation.y = q[1]
        msg.pose.pose.orientation.z = q[2]
        msg.pose.pose.orientation.w = q[3]

        # Set covariance (diagonal, small uncertainty in x, y, yaw)
        msg.pose.covariance = [
            0.25, 0, 0, 0, 0, 0,
            0, 0.25, 0, 0, 0, 0,
            0, 0, 0.0, 0, 0, 0,
            0, 0, 0, 0.0, 0, 0,
            0, 0, 0, 0, 0.0, 0,
            0, 0, 0, 0, 0, 0.0685
        ]

        rospy.loginfo(f"Publishing initial pose: x={x}, y={y}, yaw={yaw}")
        pub.publish(msg)

    # Publish goal pose for RVIZ navigation goal
    def publish_goal(self, x, y, yaw):
        pub = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=10)
        msg = PoseStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "map"   # must match your global_frame

        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = 0.0

        q = quaternion_from_euler(0, 0, yaw)
        msg.pose.orientation.x = q[0]
        msg.pose.orientation.y = q[1]
        msg.pose.orientation.z = q[2]
        msg.pose.orientation.w = q[3]

        rospy.loginfo(f"Publishing goal pose: x={x}, y={y}, yaw={yaw}")
        pub.publish(msg)

    def clear_costmaps(self):
        rospy.wait_for_service('/move_base/clear_costmaps')
        
        try:
            clear = rospy.ServiceProxy('/move_base/clear_costmaps', Empty)
            clear()
            rospy.loginfo("Costmaps cleared!")
        except rospy.ServiceException as e:
            rospy.logerr("Service call failed: %s" % e)
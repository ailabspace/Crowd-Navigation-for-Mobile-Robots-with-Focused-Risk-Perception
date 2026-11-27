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

import rospy
import time
from geometry_msgs.msg import Twist
from gazebo_msgs.msg import ModelState, ModelStates
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose

from visualization_msgs.msg import Marker
from std_msgs.msg import Float32MultiArray, MultiArrayDimension

from sensor_msgs.msg import LaserScan

import sys
import os
import argparse

# Absolute or relative path to the folder containing utils.py
utils_path = os.path.abspath('/home/zero/catkin_ws/src/turtlebot3_rl_sim/src/')

# Add to sys.path if not already there
if utils_path not in sys.path:
    sys.path.insert(0, utils_path)

import utils  # now you can import utils.py


class Visualize():
    def __init__(self, gt_mode=False):
        # ROS node initialization
        rospy.init_node('visualize_simulate_crowd', disable_signals=True)
        self.node_name = rospy.get_name()
        rospy.logwarn("%s node started" % self.node_name)

        self.pub_model = rospy.Publisher('gazebo/set_model_state', ModelState, queue_size=1)
        rospy.Subscriber('gazebo/model_states', ModelStates, self.model_states_callback)
        rospy.Subscriber('odom', Odometry, self.get_odometry)

        self.position = Pose()
        self.orientation = 0.0
        self.goal_point = [3, 3]
        self.subgoal_point = [5, 5]
        self.robot_pose_msg = Float32MultiArray()
        self.obstacle_poses_msg = Float32MultiArray()
        self.obstacles_cp = []

        # Pre-create publishers to avoid memory leaks
        self.text_publishers = []
        self.shape_publishers = []
        for i in range(40):
            self.text_publishers.append(rospy.Publisher('/obstacle_text_poses/id' + str(i), Marker, queue_size=1))
            self.shape_publishers.append(rospy.Publisher('/obstacle_text_shape/id' + str(i), Marker, queue_size=1))

        self.model = rospy.wait_for_message('gazebo/model_states', ModelStates)

        # Publish computed obstacle position and robot (for tracking and CP computation purpose)
        self.obstacle_poses_pub = rospy.Publisher('/obstacle_poses', Float32MultiArray, queue_size=1)
        self.robot_pose_pub = rospy.Publisher('/robot_pose', Float32MultiArray, queue_size=1)
        
        # Publish ground truth obstacle position and robot (for tracking and CP computation purpose)
        # AND evaluation metrics
        self.obstacle_poses_gt_pub = rospy.Publisher('/obstacle_poses_gt', Float32MultiArray, queue_size=1)

        # RVIZ visualizaiton markers to see Collision Points of obstacles w.r.t robot's circle footprint
        # self.pub_collisionpoint1_pose_shape = rospy.Publisher('/collision_point_poses/1', Marker, queue_size=1)
        # self._collision_point = [0, 0]

        # RVIZ Goal / Sub goal subscriber
        rospy.Subscriber('/goal_point', Float32MultiArray, self.get_goal_point)
        rospy.Subscriber('/subgoal_point', Float32MultiArray, self.get_subgoal_point)

        # RVIZ Goal / Sub goal marker publisher
        # self.goal_point_pub = rospy.Publisher('goal_point_marker', Marker, queue_size=1)
        # self.subgoal_point_pub = rospy.Publisher('subgoal_point_marker', Marker, queue_size=1)

        # RVIZ robot marker publisher (robotModel not updating position so this is a temporary solution)
        # self.robot_marker_pub = rospy.Publisher('robot_marker', Marker, queue_size=1)

        # RVIZ collision probability subscriber
        rospy.Subscriber('/obstacles_cp_gt', Float32MultiArray, self.get_collision_prob_list)

        # Change between Grount Truth mode or Inference mode for obstacle position computation
        self.scan_ranges = rospy.get_param('/turtlebot3/scan_ranges')
        self.max_scan_range = rospy.get_param('/turtlebot3/max_scan_range')
        self.min_scan_range = rospy.get_param('/turtlebot3/min_scan_range')
        self.gt_mode = gt_mode

        self.ground_truth_scans = [self.max_scan_range] * (self.scan_ranges - 1)
        self.ground_truth_poses = None
        self.bounding_box_size = None

    def spin(self):
        try:
            r = rospy.Rate(10)

            while not rospy.is_shutdown():
                try:
                    self.main()
                    r.sleep()
                except KeyboardInterrupt:
                    break
        except rospy.ROSInterruptException:
            pass

    def model_states_callback(self, msg):
        if msg is not None:
            model_1_index = msg.name.index('obstacle_1')
            model_2_index = msg.name.index('obstacle_2')
            model_3_index = msg.name.index('obstacle_3')
            model_4_index = msg.name.index('obstacle_4')
            model_5_index = msg.name.index('obstacle_5')
            model_6_index = msg.name.index('obstacle_6')
            model_7_index = msg.name.index('obstacle_7')
            model_8_index = msg.name.index('obstacle_8')
            model_9_index = msg.name.index('obstacle_9')
            model_10_index = msg.name.index('obstacle_10')
            model_11_index = msg.name.index('obstacle_11')
            model_12_index = msg.name.index('obstacle_12')
            # model_13_index = msg.name.index('obstacle_13')
            # model_14_index = msg.name.index('obstacle_14')
            # model_15_index = msg.name.index('obstacle_15')
            # model_16_index = msg.name.index('obstacle_16')
            # model_17_index = msg.name.index('obstacle_17')
            # model_18_index = msg.name.index('obstacle_18')
            # model_19_index = msg.name.index('obstacle_19')
            # model_20_index = msg.name.index('obstacle_20')
            # model_21_index = msg.name.index('obstacle_21')
            # model_22_index = msg.name.index('obstacle_22')
            # model_23_index = msg.name.index('obstacle_23')
            # model_24_index = msg.name.index('obstacle_24')
            # model_25_index = msg.name.index('obstacle_25')
            # model_26_index = msg.name.index('obstacle_26')
            # model_27_index = msg.name.index('obstacle_27')
            # model_28_index = msg.name.index('obstacle_28')
            # model_29_index = msg.name.index('obstacle_29')
            # model_30_index = msg.name.index('obstacle_30')
            # model_31_index = msg.name.index('obstacle_31')
            # model_32_index = msg.name.index('obstacle_32')
            # model_33_index = msg.name.index('obstacle_33')
            # model_34_index = msg.name.index('obstacle_34')
            # model_35_index = msg.name.index('obstacle_35')
            # model_36_index = msg.name.index('obstacle_36')
            # model_37_index = msg.name.index('obstacle_37')
            # model_38_index = msg.name.index('obstacle_38')
            # model_39_index = msg.name.index('obstacle_39')
            # model_40_index = msg.name.index('obstacle_40')

            self.model_1_pose = msg.pose[model_1_index]
            self.model_2_pose = msg.pose[model_2_index]
            self.model_3_pose = msg.pose[model_3_index]
            self.model_4_pose = msg.pose[model_4_index]
            self.model_5_pose = msg.pose[model_5_index]
            self.model_6_pose = msg.pose[model_6_index]
            self.model_7_pose = msg.pose[model_7_index]
            self.model_8_pose = msg.pose[model_8_index]
            self.model_9_pose = msg.pose[model_9_index]
            self.model_10_pose = msg.pose[model_10_index]
            self.model_11_pose = msg.pose[model_11_index]
            self.model_12_pose = msg.pose[model_12_index]
            # self.model_13_pose = msg.pose[model_13_index]
            # self.model_14_pose = msg.pose[model_14_index]
            # self.model_15_pose = msg.pose[model_15_index]
            # self.model_16_pose = msg.pose[model_16_index]
            # self.model_17_pose = msg.pose[model_17_index]
            # self.model_18_pose = msg.pose[model_18_index]
            # self.model_19_pose = msg.pose[model_19_index]
            # self.model_20_pose = msg.pose[model_20_index]
            # self.model_21_pose = msg.pose[model_21_index]
            # self.model_22_pose = msg.pose[model_22_index]
            # self.model_23_pose = msg.pose[model_23_index]
            # self.model_24_pose = msg.pose[model_24_index]
            # self.model_25_pose = msg.pose[model_25_index]
            # self.model_26_pose = msg.pose[model_26_index]
            # self.model_27_pose = msg.pose[model_27_index]
            # self.model_28_pose = msg.pose[model_28_index]
            # self.model_29_pose = msg.pose[model_29_index]
            # self.model_30_pose = msg.pose[model_30_index]
            # self.model_31_pose = msg.pose[model_31_index]
            # self.model_32_pose = msg.pose[model_32_index]
            # self.model_33_pose = msg.pose[model_33_index]
            # self.model_34_pose = msg.pose[model_34_index]
            # self.model_35_pose = msg.pose[model_35_index]
            # self.model_36_pose = msg.pose[model_36_index]
            # self.model_37_pose = msg.pose[model_37_index]
            # self.model_38_pose = msg.pose[model_38_index]
            # self.model_39_pose = msg.pose[model_39_index]
            # self.model_40_pose = msg.pose[model_40_index]

    def get_odometry(self, odom):
        self.position = odom.pose.pose.position
        self.orientation = odom.pose.pose.orientation

    def get_goal_point(self, msg):
        self.goal_point = [msg.data[0], msg.data[1]]

    def get_subgoal_point(self, msg):
        self.subgoal_point = [msg.data[0], msg.data[1]]

    def get_collision_prob_list(self, msg):
        self.obstacles_cp = msg.data

    def visualize_obstacle(self):
        obstacle_pose_text = []
        obstacle_pose_shape = []
        obstacle_poses = []
        
        # Get robot pose once per cycle
        robot_pose = [self.position.x, self.position.y]
        self.robot_pose_msg.data = robot_pose

        # Clear the obstacle_poses_msg layout dimensions to prevent accumulation
        self.obstacle_poses_msg.layout.dim = []
        
        # Publish robot poses for CP tracker with ground truth
        self.robot_pose_pub.publish(self.robot_pose_msg)

        if self.gt_mode == True:
            # Populate lists
            for i in range(40):
                try:
                    model_attr = getattr(self, f"model_{i + 1}_pose")  # Dynamically get attribute
                    model_pose = [model_attr.position.x, model_attr.position.y, 0.3]
                    obstacle_poses.append(model_pose)

                    # Check bounds for obstacles_cp array
                    cp_value = self.obstacles_cp[i] if i < len(self.obstacles_cp) else 0.0

                    _obstacle_pose_text = utils.create_rviz_visualization_text_marker(Marker(),
                                                                                        robot_pose,
                                                                                        model_pose,
                                                                                        cp_value)
                    _obstacle_pose_shape = utils.create_rviz_visualization_shape_marker(Marker(),
                                                                                        robot_pose,
                                                                                        model_pose,
                                                                                        cp_value)
                    
                    obstacle_pose_text.append(_obstacle_pose_text)
                    obstacle_pose_shape.append(_obstacle_pose_shape)

                    #if i == 13: # Confirming visualization bug for model 14
                    #    print("MARKER 14 TEXT: ", _obstacle_pose_text.text)
                except (AttributeError, IndexError):
                    # Create empty markers for missing models/data
                    empty_marker_text = Marker()
                    empty_marker_shape = Marker()
                    obstacle_pose_text.append(empty_marker_text)
                    obstacle_pose_shape.append(empty_marker_shape)

            print(obstacle_poses)

            # Publish obstacle poses for CP tracker with ground truth
            obstacle_pose_flatten = [item for sublist in obstacle_poses for item in sublist]
            self.obstacle_poses_msg.data = obstacle_pose_flatten

            # Clear and recreate dimensions to prevent accumulation
            self.obstacle_poses_msg.layout.dim = []
            
            # Create new dimension objects
            dim1 = MultiArrayDimension()
            dim1.label = "rows"
            dim1.size = len(obstacle_poses)  # number of rows
            dim1.stride = len(obstacle_pose_flatten)  # total size
            self.obstacle_poses_msg.layout.dim.append(dim1)

            dim2 = MultiArrayDimension()
            dim2.label = "cols"
            dim2.size = len(obstacle_poses[0]) if obstacle_poses else 0  # number of columns
            dim2.stride = len(obstacle_poses[0]) if obstacle_poses else 0  # columns per row
            self.obstacle_poses_msg.layout.dim.append(dim2)

            self.obstacle_poses_gt_pub.publish(self.obstacle_poses_msg)
        else:
            # Publish obstacle poses based on Laserscan data
            # Gradient method to differentiate obstacle and walls
            scan = None
            while scan is None:
                try:
                    scan = rospy.wait_for_message('scan', LaserScan, timeout=5)
                except:
                    pass

            # Get scan ranges from sensor, reverse the scans and remove the final scan because the scan reads in an
            # anti-clockwise manner and the final scan is the same as the first scan, so it is omitted
            _scan_range = utils.get_scan_ranges(scan, self.scan_ranges, self.max_scan_range)
            scan_range = _scan_range[:]

            # Get cartesian coordinate of each obstacle poses from the scans.
            yaw = utils.get_angle_from_point(self.orientation)
            self.robot_yaw = yaw
            laser_obstacle_poses = utils.convert_laserscan_to_coordinate(scan_range, self.scan_ranges, self.position, yaw, 360)

            # Get average distance between laserscans based on ground truth scans, for hungarian association
            self.ground_truth_poses = utils.convert_laserscan_to_coordinate(self.ground_truth_scans, self.scan_ranges,
                                                                            self.position, yaw, 360)
            self.bounding_box_size = utils.compute_average_bounding_box_size(self.ground_truth_poses)

            # Check if scans are occupied by an obstacle or not (free space)
            current_scans = scan_range
            current_scans_is_gt = []
            for i in range(len(current_scans)):
                if 1.0 * self.ground_truth_scans[i] <= current_scans[i] <= 1.0 * self.ground_truth_scans[i]:
                    current_scans_is_gt.append(True)
                else:
                    current_scans_is_gt.append(False)

            # Replace poses with None when scans are ground truth (a.k.a free space)
            filtered_front_obstacle_poses = []
            filtered_scan_ranges = []

            for i in range(len(laser_obstacle_poses)):
                if current_scans_is_gt[i] is True:
                    # pass
                    filtered_front_obstacle_poses.append(laser_obstacle_poses[i])
                    filtered_scan_ranges.append(round(scan_range[i], 3))
                else:
                    filtered_front_obstacle_poses.append(laser_obstacle_poses[i])
                    filtered_scan_ranges.append(round(scan_range[i], 3))

            current_grads = []
            for i in range(len(filtered_front_obstacle_poses)):
                if filtered_scan_ranges[i] == self.max_scan_range:
                    current_grads.append(None)
                else:
                    if i == (len(filtered_front_obstacle_poses) - 1):
                        if (filtered_front_obstacle_poses[i][1] - filtered_front_obstacle_poses[0][1]) == 0:
                            gradient = 0.0
                        else:
                            gradient = (filtered_front_obstacle_poses[i][0] - filtered_front_obstacle_poses[0][0]) \
                                    / (filtered_front_obstacle_poses[i][1] - filtered_front_obstacle_poses[0][1])
                    else:
                        if (filtered_front_obstacle_poses[i][1] - filtered_front_obstacle_poses[i + 1][1]) == 0:
                            gradient = 0.0
                        else:
                            gradient = (filtered_front_obstacle_poses[i][0] - filtered_front_obstacle_poses[i + 1][0]) \
                                    / (filtered_front_obstacle_poses[i][1] - filtered_front_obstacle_poses[i + 1][1])
                    current_grads.append(round(gradient, 3))

            change_grads = [None] * len(current_grads)
            last_grad = None
            for i in range(len(current_grads)):
                if current_grads[i] is None:
                    change_grads[i] = None
                else:
                    if len(current_grads) == 1:
                        change_grads[i] = last_grad
                    elif i == len(current_grads) - 1:
                        # _change_m = abs(ms[i] - ms[0])
                        change_grads[i] = last_grad
                    else:
                        if current_grads[i + 1] is not None:
                            _change_m = abs(current_grads[i] - current_grads[i + 1])
                            last_grad = _change_m
                            change_grads[i] = _change_m
                        else:
                            _change_m = None
                            last_grad = _change_m
                            change_grads[i] = _change_m

            # ASSUMES RPLIDAR STD DEVIATION IS 0.0, will not work for simulated sensors with Std Dev > 0.0
            # Find which scan is a wall or obstacle object (object type differentiation)
            # An item in scans_object_type contains [object type, range] for estimating number of scans an obstacle contains
            # given the range
            _scans_object_type = [None] * len(change_grads)

            last_type = None
            du_count = 0  # Delayed update count
            for i in range(len(filtered_front_obstacle_poses)):
                if change_grads[i] is None:
                    pass
                else:
                    if i == len(change_grads) - 1:
                        pass
                    # Is the first object a wall type or an obstacle type?
                    elif change_grads[i] == 0:
                        _scans_object_type[i] = ["w", round(filtered_scan_ranges[i], 3), filtered_front_obstacle_poses[i]]
                        last_type = _scans_object_type[i]
                    else:
                        _scans_object_type[i] = ["o", round(filtered_scan_ranges[i], 3), filtered_front_obstacle_poses[i]]
                        if du_count != 1:
                            if change_grads[i + 1] == 0:
                                _scans_object_type[i] = ["w", round(filtered_scan_ranges[i], 3),
                                                        filtered_front_obstacle_poses[i]]
                                last_type = _scans_object_type[i]
                                du_count = 0
                            if change_grads[i] is not None and change_grads[i + 1] is None:
                                pass
                            else:
                                if abs(change_grads[i] - change_grads[i + 1]) == 0:
                                    _scans_object_type[i] = ["w", round(filtered_scan_ranges[i], 3),
                                                            filtered_front_obstacle_poses[i]]
                                    last_type = _scans_object_type[i]
                                    du_count = 0
                                else:
                                    _scans_object_type[i] = last_type
                                    du_count += 1
                        else:
                            _scans_object_type[i] = ["o", round(filtered_scan_ranges[i], 3),
                                                    filtered_front_obstacle_poses[i]]
                            last_type = _scans_object_type[i]
                            if change_grads[i + 1] == 0:
                                du_count = 0

            # Group scans in between None object types (ground truth scans are True)
            # e.g [None, ['o', 1.234], ['o', 1.234], None, ['o', 1.234]]
            # = [[['o', 1.234], ['o', 1.234]], [['o', 1.234]]] <--- 2 objects present
            scans_object_type = []
            _scan_group = []
            for i in range(len(_scans_object_type)):
                if i == len(_scans_object_type) - 1:
                    pass
                else:
                    if _scans_object_type[i] is None:
                        _scan_group.append(_scans_object_type[i])
                    elif _scans_object_type[i] is not None and _scans_object_type[i + 1] is not None:
                        _scan_group.append(_scans_object_type[i])
                    else:
                        _scan_group.append(_scans_object_type[i])
                        scans_object_type.append(_scan_group)
                        _scan_group = []

            # Object type estimate -> Gradient method
            # Object segmentation/count estimate -> Hungarian association algorithm
            # Object type further confirmation -> distance to num of scans proportionality method
            estimated_scans_distances = []
            estimated_scans_object_types = []
            estimated_scans_object_poses = []
            for i in range(len(_scans_object_type)):
                _closest_scans, _obj_types, _obj_poses = [], [], []
                if _scans_object_type[i] is None:
                    estimated_scans_object_types.append('none')
                    estimated_scans_distances.append(filtered_scan_ranges[i])
                    estimated_scans_object_poses.append(laser_obstacle_poses[i])
                else:
                    estimated_scans_object_types.append(_scans_object_type[i][0])
                    estimated_scans_distances.append(_scans_object_type[i][1])
                    estimated_scans_object_poses.append(_scans_object_type[i][2])

            # Object segmentation/count estimate (Hungarian association)
            iou, _iou = [], []
            _segmented_scan_object_types, _segmented_type = [], []
            _segmented_scan_object_distances, _segmented_dist = [], []
            _segmented_scan_object_poses, _segmented_poses = [], []
            for i in range(len(estimated_scans_object_types)):
                if i == len(estimated_scans_object_types) - 1:
                    if utils.is_associated(estimated_scans_object_poses[i], estimated_scans_object_poses[0],
                                        self.bounding_box_size * 2) is True:  # Twice because of the blindspot
                        _segmented_type.append(estimated_scans_object_types[i])
                        _segmented_dist.append(estimated_scans_distances[i])
                        _segmented_poses.append(estimated_scans_object_poses[i])
                        _segmented_scan_object_types.append(_segmented_type)
                        _segmented_scan_object_distances.append(_segmented_dist)
                        _segmented_scan_object_poses.append(_segmented_poses)
                        _segmented_type, _segmented_dist, _segmented_poses = [], [], []
                    else:
                        _segmented_type.append(estimated_scans_object_types[i])
                        _segmented_dist.append(estimated_scans_distances[i])
                        _segmented_poses.append(estimated_scans_object_poses[i])
                        _segmented_scan_object_types.append(_segmented_type)
                        _segmented_scan_object_distances.append(_segmented_dist)
                        _segmented_scan_object_poses.append(_segmented_poses)
                        _segmented_type, _segmented_dist, _segmented_poses = [], [], []
                else:
                    if utils.is_associated(estimated_scans_object_poses[i], estimated_scans_object_poses[i + 1],
                                        self.bounding_box_size) is True:
                        _segmented_type.append(estimated_scans_object_types[i])
                        _segmented_dist.append(estimated_scans_distances[i])
                        _segmented_poses.append(estimated_scans_object_poses[i])

                    else:
                        _segmented_type.append(estimated_scans_object_types[i])
                        _segmented_dist.append(estimated_scans_distances[i])
                        _segmented_poses.append(estimated_scans_object_poses[i])
                        _segmented_scan_object_types.append(_segmented_type)
                        _segmented_scan_object_distances.append(_segmented_dist)
                        _segmented_scan_object_poses.append(_segmented_poses)
                        _segmented_type, _segmented_dist, _segmented_poses = [], [], []

            # Fix issue of detecting two seperate objects between the first scan and the last scan
            # There is a small region where no raycast is present there. This fix uses Hungarian association score of about
            # twice the average bounding box size since the small region occupies about one bounding box size.
            for i in range(1):
                if len(_segmented_scan_object_types) > 1:
                    if utils.is_associated(_segmented_scan_object_poses[0][0], _segmented_scan_object_poses[-1][-1],
                                        self.bounding_box_size * 2) is True:
                        _concat_scan_type = _segmented_scan_object_types[0] + _segmented_scan_object_types[-1]
                        _concat_scan_dist = _segmented_scan_object_distances[0] + _segmented_scan_object_distances[-1]
                        _concat_scan_pose = _segmented_scan_object_poses[0] + _segmented_scan_object_poses[-1]
                        _segmented_scan_object_types[0] = _concat_scan_type
                        _segmented_scan_object_distances[0] = _concat_scan_dist
                        _segmented_scan_object_poses[0] = _concat_scan_pose
                        _segmented_scan_object_types.pop(-1)
                        _segmented_scan_object_distances.pop(-1)
                        _segmented_scan_object_poses.pop(-1)

            segmented_scan_object_types = _segmented_scan_object_types
            segmented_scan_object_distances = _segmented_scan_object_distances
            segmented_scan_object_poses = _segmented_scan_object_poses

            # Fix wall scans being grouped with None scans
            __segmented_scan_object_types, __segmented_type = [], []
            __segmented_scan_object_distances, __segmented_dist = [], []
            __segmented_scan_object_poses, __segmented_poses = [], []
            for i in range(len(segmented_scan_object_distances)):
                if not any(a != self.max_scan_range for a in segmented_scan_object_distances[i]):
                    continue
                else:
                    for j in range(len(segmented_scan_object_types[i])):
                        if j == len(segmented_scan_object_types[i]) - 1:
                            __segmented_type.append(segmented_scan_object_types[i][j])
                            __segmented_dist.append(segmented_scan_object_distances[i][j])
                            __segmented_poses.append(segmented_scan_object_poses[i][j])
                            __segmented_scan_object_types.append(__segmented_type)
                            __segmented_scan_object_distances.append(__segmented_dist)
                            __segmented_scan_object_poses.append(__segmented_poses)
                            __segmented_type, __segmented_dist, __segmented_poses = [], [], []
                        else:
                            if segmented_scan_object_distances[i][j] == self.max_scan_range and \
                                    segmented_scan_object_distances[i][j + 1] == self.max_scan_range:
                                __segmented_type.append(segmented_scan_object_types[i][j])
                                __segmented_dist.append(segmented_scan_object_distances[i][j])
                                __segmented_poses.append(segmented_scan_object_poses[i][j])
                            elif segmented_scan_object_distances[i][j] != self.max_scan_range and \
                                    segmented_scan_object_distances[i][j + 1] != self.max_scan_range:
                                __segmented_type.append(segmented_scan_object_types[i][j])
                                __segmented_dist.append(segmented_scan_object_distances[i][j])
                                __segmented_poses.append(segmented_scan_object_poses[i][j])
                            else:
                                __segmented_type.append(segmented_scan_object_types[i][j])
                                __segmented_dist.append(segmented_scan_object_distances[i][j])
                                __segmented_poses.append(segmented_scan_object_poses[i][j])
                                __segmented_scan_object_types.append(__segmented_type)
                                __segmented_scan_object_distances.append(__segmented_dist)
                                __segmented_scan_object_poses.append(__segmented_poses)
                                __segmented_type, __segmented_dist, __segmented_poses = [], [], []

                    segmented_scan_object_types[i] = __segmented_scan_object_types
                    segmented_scan_object_distances[i] = __segmented_scan_object_distances
                    segmented_scan_object_poses[i] = __segmented_scan_object_poses
                    __segmented_scan_object_types = []
                    __segmented_scan_object_distances = []
                    __segmented_scan_object_poses = []

            segmented_scan_object_distances_2d = []
            segmented_scan_object_types_2d = []
            segmented_scan_object_poses_2d = []

            # # Temporary fix: remove nones from first and last index of a list
            for i in range(len(segmented_scan_object_distances)):
                if any(isinstance(item, list) for item in segmented_scan_object_distances[i]):
                    for j in range(len(segmented_scan_object_distances[i])):
                        segmented_scan_object_distances_2d.append(segmented_scan_object_distances[i][j])
                        segmented_scan_object_types_2d.append(segmented_scan_object_types[i][j])
                        segmented_scan_object_poses_2d.append(segmented_scan_object_poses[i][j])
                else:
                    segmented_scan_object_distances_2d.append(segmented_scan_object_distances[i])
                    segmented_scan_object_types_2d.append(segmented_scan_object_types[i])
                    segmented_scan_object_poses_2d.append(segmented_scan_object_poses[i])

            # Object type confirmation (Scan distance to number of obstacle type estimate with proportionality)
            confirmed_scan_object = []
            for i in range(len(segmented_scan_object_types_2d)):
                if not any(a != self.max_scan_range for a in segmented_scan_object_distances_2d[i]):
                    continue
                elif len(segmented_scan_object_distances_2d[i]) < 2:
                    for j in range(len(segmented_scan_object_distances_2d[i])):
                        segmented_scan_object_distances_2d[i][j] = self.max_scan_range
                else:
                    _center_item = int(len(segmented_scan_object_types_2d[i]) / 2)
                    estimated_obstacle_count = utils.estimate_num_obs_scans(
                        segmented_scan_object_distances_2d[i][_center_item],
                        self.max_scan_range,
                        self.min_scan_range, obs_type="small")
                    current_obstacle_count = segmented_scan_object_types_2d[i].count('o')
                    confirmed_obstacle_score = float(current_obstacle_count) / min(len(segmented_scan_object_types_2d[i]),
                                                                                estimated_obstacle_count)

                    if len(set(segmented_scan_object_types_2d[i])) > 1:  # Not all identical
                        if confirmed_obstacle_score >= 0.5:
                            if segmented_scan_object_types_2d[i].count('o') > segmented_scan_object_types_2d[i].count('w'):
                                confirmed_scan_object.append(['o', segmented_scan_object_poses_2d[i][_center_item],
                                                            segmented_scan_object_distances_2d[i][_center_item]])
                            else:
                                confirmed_scan_object.append(['w', segmented_scan_object_poses_2d[i][_center_item],
                                                            segmented_scan_object_distances_2d[i][_center_item]])
                        else:
                            if len(segmented_scan_object_types_2d[i]) <= estimated_obstacle_count:
                                if segmented_scan_object_types_2d[i].count('o') > segmented_scan_object_types_2d[i].count(
                                        'w'):
                                    confirmed_scan_object.append(['o', segmented_scan_object_poses_2d[i][_center_item],
                                                                segmented_scan_object_distances_2d[i][_center_item]])
                                else:
                                    confirmed_scan_object.append(['w', segmented_scan_object_poses_2d[i][_center_item],
                                                                segmented_scan_object_distances_2d[i][_center_item]])
                            else:
                                confirmed_scan_object.append(['w', segmented_scan_object_poses_2d[i][_center_item],
                                                            segmented_scan_object_distances_2d[i][_center_item]])
                    else:  # identical
                        if 'w' in segmented_scan_object_types_2d[i]:
                            if len(segmented_scan_object_types_2d[i]) <= min(len(segmented_scan_object_types_2d),
                                                                            estimated_obstacle_count):
                                pass
                            else:
                                confirmed_scan_object.append(['w', segmented_scan_object_poses_2d[i][_center_item],
                                                            segmented_scan_object_distances_2d[i][_center_item]])
                        else:
                            if len(segmented_scan_object_types_2d[i]) <= min(len(segmented_scan_object_types_2d),
                                                                            estimated_obstacle_count):
                                pass
                            else:
                                confirmed_scan_object.append(['o', segmented_scan_object_poses_2d[i][_center_item],
                                                            segmented_scan_object_distances_2d[i][_center_item]])

            # Fix segmented scans from message dropping out in
            ___segmented_scan_object_types, ___segmented_type = [], []
            ___segmented_scan_object_distances, ___segmented_dist = [], []
            ___segmented_scan_object_poses, ___segmented_poses = [], []
            for i in range(len(segmented_scan_object_distances_2d)):
                if self.max_scan_range in segmented_scan_object_distances_2d[i]:
                    ___segmented_dist += segmented_scan_object_distances_2d[i]
                    if i == len(segmented_scan_object_distances_2d) - 1:
                        ___segmented_scan_object_distances.append(___segmented_dist)
                        ___segmented_dist = []
                else:
                    ___segmented_scan_object_distances.append(___segmented_dist)
                    ___segmented_scan_object_distances.append(segmented_scan_object_distances_2d[i])
                    ___segmented_dist = []

            # Get wall scans and obstacle object scans
            wall_scans, obstacle_scans = [], []
            for i in range(len(confirmed_scan_object)):
                if confirmed_scan_object[i][0] == "w":
                    wall_scans.append(confirmed_scan_object[i])
                if confirmed_scan_object[i][0] == "o":
                    obstacle_scans.append(confirmed_scan_object[i])

            # print("CONFIRMED SCAN: ", confirmed_scan_object)
            # print("OBSTACLE SCANS: ", obstacle_scans)
            # print("OBSTACLE COUNT: ", len(obstacle_scans))

            _obstacle_poses = []
            for i in range(len(obstacle_scans)):
                _obstacle_poses.append(obstacle_scans[i][1])

            # Add Z = 0.3, since CP tracker expects [x, y, z] values
            for i in range(len(_obstacle_poses)):
                _obstacle_poses_items = [_obstacle_poses[i][0], _obstacle_poses[i][1], 0.3]
                obstacle_poses.append(_obstacle_poses_items)

            print(obstacle_poses)

            # Publish obstacle poses for CP tracker with ground truth
            obstacle_pose_flatten = [item for sublist in obstacle_poses for item in sublist]
            self.obstacle_poses_msg.data = obstacle_pose_flatten

            # Clear and recreate dimensions to prevent accumulation
            self.obstacle_poses_msg.layout.dim = []
            
            # Create new dimension objects
            dim1 = MultiArrayDimension()
            dim1.label = "rows"
            dim1.size = len(obstacle_poses)  # number of rows
            dim1.stride = len(obstacle_pose_flatten)  # total size
            self.obstacle_poses_msg.layout.dim.append(dim1)

            dim2 = MultiArrayDimension()
            dim2.label = "cols"
            dim2.size = len(obstacle_poses[0]) if obstacle_poses else 0  # number of columns
            dim2.stride = len(obstacle_poses[0]) if obstacle_poses else 0  # columns per row
            self.obstacle_poses_msg.layout.dim.append(dim2)

            self.obstacle_poses_pub.publish(self.obstacle_poses_msg)

        # Publish
        for i in range(len(self.text_publishers)):
            if i < len(obstacle_pose_text):
                self.text_publishers[i].publish(obstacle_pose_text[i])
                self.shape_publishers[i].publish(obstacle_pose_shape[i])
            else:
                # Publish empty markers for unused publishers
                empty_marker = Marker()
                self.text_publishers[i].publish(empty_marker)
                self.shape_publishers[i].publish(empty_marker)

            # if not _obstacle_pose_self.pub_obs10_pose_shape = rospy.Publisher('/obstacle_text_shape/10', Marker, queue_size=1)state[i]:
            #     text_publishers[i].publish(_goal_pose_marker)
            #     shape_publishers[i].publish(_goal_pose_marker)

                # # Collision Point RVIZ positions
                # _collision_point_shape = Marker()
                # _collision_point_state = False
                # try:  # Handle index out of range error
                #     _collision_point_shape = utils.create_rviz_visualization_shape_marker(_collision_point_shape,
                #                                                                         self._collision_point,
                #                                                                         [0, 0],
                #                                                                         None)
                # except IndexError:
                #     # print("Index out of range for rviz tracked obstacle publisher")
                #     pass

                # collision_point_shape_publishers = self.pub_collisionpoint1_pose_shape
                # collision_point_shape_publishers.publish(_collision_point_shape)

        # Robot marker
        robot_pose_marker = utils.create_rviz_visualization_shape_marker(Marker(), robot_pose,
                                                                        [0, 0], 0.0, mtype="robot",
                                                                        goal_pose=[
                                                                                self.goal_point[0],
                                                                                self.goal_point[1]])
        # self.robot_marker_pub.publish(robot_pose_marker)
        
        # Goal position marker
        goal_pose_marker = utils.create_rviz_visualization_shape_marker(Marker(), robot_pose,
                                                                        [0, 0], 0.0, mtype="goal",
                                                                        goal_pose=[
                                                                                self.goal_point[0],
                                                                                self.goal_point[1]])
        # self.goal_point_pub.publish(goal_pose_marker)

        # Waypoint position marker
        waypoint_pose_marker = utils.create_rviz_visualization_shape_marker(Marker(), robot_pose,
                                                                            [0, 0], 0.0, mtype="subgoal",
                                                                            goal_pose=[
                                                                                self.subgoal_point[0],
                                                                                self.subgoal_point[1]])
        # self.subgoal_point_pub.publish(waypoint_pose_marker)

    def main(self):
        self.visualize_obstacle()


if __name__ == '__main__':
    try:
        # parser = argparse.ArgumentParser()
        # parser.add_argument(
        #     "--gt_mode",
        #     action="store_true",
        #     help="Use privileged obstacle position"
        # )
        # parser.add_argument(
        #     "--no_gt_mode",
        #     dest="gt_mode",
        #     action="store_false",
        #     help="Use computed obstacle position"
        # )
        # parser.set_defaults(gt_mode=True)
        # args = parser.parse_args()
        # print("GT MODE: ", args.gt_mode)

        visualize = Visualize(gt_mode=False)
        visualize.spin()

    except rospy.ROSInterruptException:
        pass

"""
I'll analyze the code to identify the performance issue that's causing the refresh time to get slower over time. Let me first examine the current code structure and identify potential memory leaks or inefficient operations.

Looking at the code, I can see several issues that would cause performance degradation over time:

1. **Publisher creation in loop**: In the `visualize_obstacle()` method, new publishers are created for each obstacle on every iteration. This creates memory leaks as publishers accumulate without being properly cleaned up.

2. **MultiArrayDimension objects not cleared**: The `obstacle_poses_msg.layout.dim` list keeps appending dimensions without clearing previous ones.

3. **Inefficient publisher management**: Creating 80 publishers (40 text + 40 shape) every 10Hz will quickly consume memory.

Let me fix these issues: 
```


Made changes.


```
Now let me fix the main performance issue in the `visualize_obstacle()` method: 
```


Made changes.


```
Now I need to fix the publisher references to use the pre-created publishers: 
```


Made changes.


```
Now let me also fix the MultiArrayDimension allocation issue to prevent memory accumulation: 
```


Made changes.


```
Let me also add proper bounds checking and optimize the robot pose assignment: 
```


Made changes.


```
Now let me also ensure we only publish to existing publishers and handle the case where we have fewer than 40 obstacles: 
```


Made changes.


```
Let me check for any errors in the updated code: The import error is expected since `utils.py` is in another directory. Let me read a larger section to understand the full context and ensure I haven't missed anything: Perfect! I have successfully fixed the main performance issues in the code. Here's a summary of the changes I made to fix the slowdown problem:

## Fixed Issues:

1. **Memory Leak from Publisher Creation**: The original code was creating new publishers (`text_publishers` and `shape_publishers`) in the `visualize_obstacle()` method on every iteration (10Hz). This caused severe memory leaks as publishers were never properly cleaned up.

2. **MultiArrayDimension Accumulation**: The `obstacle_poses_msg.layout.dim` was continuously appending new dimensions without clearing the previous ones, causing memory accumulation.

3. **Inefficient Robot Pose Assignment**: The robot pose was being assigned inside the loop for every obstacle, when it only needed to be done once.

4. **Missing Error Handling**: Added proper bounds checking for the `obstacles_cp` array to prevent index errors.

## Key Changes Made:

1. **Pre-created Publishers**: Moved publisher creation to the `__init__` method and stored them as instance variables (`self.text_publishers` and `self.shape_publishers`).

2. **Proper Memory Management**: 
   - Clear the `layout.dim` list before recreating dimensions
   - Use proper exception handling for missing models
   - Create empty markers for unused publishers

3. **Optimized Robot Pose Handling**: Calculate robot pose once per iteration instead of 40 times.

4. **Better Error Handling**: Added bounds checking and proper exception handling for missing data.

The code should now maintain consistent performance over time without the gradual slowdown you were experiencing. The 10Hz refresh rate should remain stable as there are no more memory leaks or accumulating data structures.
"""
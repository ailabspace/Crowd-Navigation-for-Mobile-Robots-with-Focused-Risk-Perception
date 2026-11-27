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

import sys
import os

# Absolute or relative path to the folder containing utils.py
utils_path = os.path.abspath('/home/robolab/catkin_ws/src/turtlebot3_rl_sim/src/')

# Add to sys.path if not already there
if utils_path not in sys.path:
    sys.path.insert(0, utils_path)

import utils  # now you can import utils.py


class Visualize():
    def __init__(self):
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

        self.model = rospy.wait_for_message('gazebo/model_states', ModelStates)

        # Publish ground truth obstacle position and robot (for tracking and CP computation purpose)
        self.obstacle_poses_pub = rospy.Publisher('/obstacle_poses', Float32MultiArray, queue_size=1)
        self.robot_pose_pub = rospy.Publisher('/robot_pose', Float32MultiArray, queue_size=1)

        # RVIZ visualizaiton markers to see Collision Points of obstacles w.r.t robot's circle footprint
        # self.pub_collisionpoint1_pose_shape = rospy.Publisher('/collision_point_poses/1', Marker, queue_size=1)
        # self._collision_point = [0, 0]

        # RVIZ Goal / Sub goal subscriber
        rospy.Subscriber('/goal_point', Float32MultiArray, self.get_goal_point)
        rospy.Subscriber('/subgoal_point', Float32MultiArray, self.get_subgoal_point)

        # RVIZ Goal / Sub goal marker publisher
        self.goal_point_pub = rospy.Publisher('goal_point_marker', Marker, queue_size=1)
        self.subgoal_point_pub = rospy.Publisher('subgoal_point_marker', Marker, queue_size=1)

        # RVIZ robot marker publisher (robotModel not updating position so this is a temporary solution)
        self.robot_marker_pub = rospy.Publisher('robot_marker', Marker, queue_size=1)

        # RVIZ collision probability subscriber
        rospy.Subscriber('/obstacles_cp', Float32MultiArray, self.get_collision_prob_list)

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
            model_13_index = msg.name.index('obstacle_13')
            model_14_index = msg.name.index('obstacle_14')
            model_15_index = msg.name.index('obstacle_15')
            model_16_index = msg.name.index('obstacle_16')
            model_17_index = msg.name.index('obstacle_17')
            model_18_index = msg.name.index('obstacle_18')
            model_19_index = msg.name.index('obstacle_19')
            model_20_index = msg.name.index('obstacle_20')
            model_21_index = msg.name.index('obstacle_21')
            model_22_index = msg.name.index('obstacle_22')
            model_23_index = msg.name.index('obstacle_23')
            model_24_index = msg.name.index('obstacle_24')
            model_25_index = msg.name.index('obstacle_25')
            model_26_index = msg.name.index('obstacle_26')
            model_27_index = msg.name.index('obstacle_27')
            model_28_index = msg.name.index('obstacle_28')
            model_29_index = msg.name.index('obstacle_29')
            model_30_index = msg.name.index('obstacle_30')
            model_31_index = msg.name.index('obstacle_31')
            model_32_index = msg.name.index('obstacle_32')
            model_33_index = msg.name.index('obstacle_33')
            model_34_index = msg.name.index('obstacle_34')
            model_35_index = msg.name.index('obstacle_35')
            model_36_index = msg.name.index('obstacle_36')
            model_37_index = msg.name.index('obstacle_37')
            model_38_index = msg.name.index('obstacle_38')
            model_39_index = msg.name.index('obstacle_39')
            model_40_index = msg.name.index('obstacle_40')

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
            self.model_13_pose = msg.pose[model_13_index]
            self.model_14_pose = msg.pose[model_14_index]
            self.model_15_pose = msg.pose[model_15_index]
            self.model_16_pose = msg.pose[model_16_index]
            self.model_17_pose = msg.pose[model_17_index]
            self.model_18_pose = msg.pose[model_18_index]
            self.model_19_pose = msg.pose[model_19_index]
            self.model_20_pose = msg.pose[model_20_index]
            self.model_21_pose = msg.pose[model_21_index]
            self.model_22_pose = msg.pose[model_22_index]
            self.model_23_pose = msg.pose[model_23_index]
            self.model_24_pose = msg.pose[model_24_index]
            self.model_25_pose = msg.pose[model_25_index]
            self.model_26_pose = msg.pose[model_26_index]
            self.model_27_pose = msg.pose[model_27_index]
            self.model_28_pose = msg.pose[model_28_index]
            self.model_29_pose = msg.pose[model_29_index]
            self.model_30_pose = msg.pose[model_30_index]
            self.model_31_pose = msg.pose[model_31_index]
            self.model_32_pose = msg.pose[model_32_index]
            self.model_33_pose = msg.pose[model_33_index]
            self.model_34_pose = msg.pose[model_34_index]
            self.model_35_pose = msg.pose[model_35_index]
            self.model_36_pose = msg.pose[model_36_index]
            self.model_37_pose = msg.pose[model_37_index]
            self.model_38_pose = msg.pose[model_38_index]
            self.model_39_pose = msg.pose[model_39_index]
            self.model_40_pose = msg.pose[model_40_index]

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
        text_publishers = []
        shape_publishers = []
        obstacle_poses = []
        robot_pose = None

        # Populate lists
        for i in range(40):
            try:
                model_attr = getattr(self, f"model_{i + 1}_pose")  # Dynamically get attribute
                model_pose = [model_attr.position.x, model_attr.position.y]
                obstacle_poses.append(model_pose)

                robot_pose = [self.position.x, self.position.y]
                self.robot_pose_msg.data = [robot_pose[0], robot_pose[1]]

                _obstacle_pose_text = utils.create_rviz_visualization_text_marker(Marker(),
                                                                                    robot_pose,
                                                                                    model_pose,
                                                                                    self.obstacles_cp[i])
                _obstacle_pose_shape = utils.create_rviz_visualization_shape_marker(Marker(),
                                                                                    robot_pose,
                                                                                    model_pose,
                                                                                    self.obstacles_cp[i])
                
                obstacle_pose_text.append(_obstacle_pose_text)
                obstacle_pose_shape.append(_obstacle_pose_shape)
                text_publishers.append(rospy.Publisher('/obstacle_text_poses/' + str(i), Marker, queue_size=10))
                shape_publishers.append(rospy.Publisher('/obstacle_text_shape/' + str(i), Marker, queue_size=10))

                #if i == 13: # Confirming visualization bug for model 14
                #    print("MARKER 14 TEXT: ", _obstacle_pose_text.text)
            except IndexError:
                pass
        
        # Publish robot poses for CP tracker with ground truth
        self.robot_pose_pub.publish(self.robot_pose_msg)

        # Publish obstacle poses for CP tracker with ground truth
        obstacle_pose_flatten = [item for sublist in obstacle_poses for item in sublist]
        self.obstacle_poses_msg.data = obstacle_pose_flatten
        self.obstacle_poses_msg.layout.dim.append(MultiArrayDimension())
        self.obstacle_poses_msg.layout.dim[0].label = "rows"
        self.obstacle_poses_msg.layout.dim[0].size = len(obstacle_poses) # number of rows
        self.obstacle_poses_msg.layout.dim[0].stride = len(obstacle_pose_flatten) # total size

        self.obstacle_poses_msg.layout.dim.append(MultiArrayDimension())
        self.obstacle_poses_msg.layout.dim[1].label = "cols"
        self.obstacle_poses_msg.layout.dim[1].size = len(obstacle_poses[0]) # number of columns
        self.obstacle_poses_msg.layout.dim[1].stride = len(obstacle_poses[0]) # columns per row

        self.obstacle_poses_pub.publish(self.obstacle_poses_msg)

        # Publish
        for i in range(len(text_publishers)):
            text_publishers[i].publish(obstacle_pose_text[i])
            shape_publishers[i].publish(obstacle_pose_shape[i])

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
        self.robot_marker_pub.publish(robot_pose_marker)
        
        # Goal position marker
        goal_pose_marker = utils.create_rviz_visualization_shape_marker(Marker(), robot_pose,
                                                                        [0, 0], 0.0, mtype="goal",
                                                                        goal_pose=[
                                                                                self.goal_point[0],
                                                                                self.goal_point[1]])
        self.goal_point_pub.publish(goal_pose_marker)

        # Waypoint position marker
        waypoint_pose_marker = utils.create_rviz_visualization_shape_marker(Marker(), robot_pose,
                                                                            [0, 0], 0.0, mtype="subgoal",
                                                                            goal_pose=[
                                                                                self.subgoal_point[0],
                                                                                self.subgoal_point[1]])
        self.subgoal_point_pub.publish(waypoint_pose_marker)

    def main(self):
        self.visualize_obstacle()


if __name__ == '__main__':
    try:
        visualize = Visualize()
        visualize.spin()

    except rospy.ROSInterruptException:
        pass

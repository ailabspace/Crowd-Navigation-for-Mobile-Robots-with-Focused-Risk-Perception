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
from std_msgs.msg import Int32

import random

TOTAL_OBSTACLES = 40


class Moving():
    def __init__(self):
        rospy.init_node('simulate_crowd', disable_signals=True)
        self.node_name = rospy.get_name()
        rospy.logwarn("%s node started" % self.node_name)

        self.pub_model = rospy.Publisher('gazebo/set_model_state', ModelState, queue_size=1)
        rospy.Subscriber('gazebo/model_states', ModelStates, self.model_states_callback)
        self.sub_odom = rospy.Subscriber('odom', Odometry, self.get_odometry)
        rospy.Subscriber('/active_obstacle_count', Int32, self.active_obstacle_count_callback)

        self.position = Pose()
        self.orientation = 0.0
        self.active_obstacle_count = TOTAL_OBSTACLES  # default: all active
        self.model_poses = [Pose()] * TOTAL_OBSTACLES

        self.model = rospy.wait_for_message('gazebo/model_states', ModelStates)

    def active_obstacle_count_callback(self, msg):
        self.active_obstacle_count = msg.data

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
            for i in range(TOTAL_OBSTACLES):
                name = 'obstacle_' + str(i + 1)
                if name in msg.name:
                    idx = msg.name.index(name)
                    self.model_poses[i] = msg.pose[idx]

    def get_odometry(self, odom):
        self.position = odom.pose.pose.position
        self.orientation = odom.pose.pose.orientation

    def moving_1(self):
        start_time = time.time()
        random_vel_x = [0.13 * random.choice([-1, 1]) for _ in range(20)]
        random_vel_y = [0.13 * random.choice([-1, 1]) for _ in range(20)]

        while True:
            if time.time() - start_time > 2.25:
                break
            active = self.active_obstacle_count
            for i in range(TOTAL_OBSTACLES):
                if i < active:
                    vx = random_vel_x[i % 20]
                    vy = random_vel_y[i % 20]
                else:
                    vx, vy = 0.0, 0.0
                self.move_model('obstacle_' + str(i + 1), self.model_poses[i], vx, vy, 0)

    def move_model(self, model_name, pose, vel_x, vel_y, vel_z):
        obstacle = ModelState()
        obstacle.model_name = model_name
        obstacle.pose = pose
        obstacle.twist = Twist()
        obstacle.twist.linear.x = vel_x
        obstacle.twist.linear.y = vel_y
        obstacle.twist.angular.z = vel_z
        self.pub_model.publish(obstacle)
        time.sleep(0.1)

    def main(self):
        self.moving_1()


if __name__ == '__main__':
    try:
        moving = Moving()
        time.sleep(1)
        moving.spin()

    except rospy.ROSInterruptException:
        pass

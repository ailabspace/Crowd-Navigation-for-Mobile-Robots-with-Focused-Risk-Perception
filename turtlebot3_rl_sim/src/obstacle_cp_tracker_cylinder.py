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
import numpy as np
import math
import copy
import utils
import threading

from collections import deque
from std_msgs.msg import Float32MultiArray, MultiArrayDimension, Bool
from rosgraph_msgs.msg import Clock
from scipy.optimize import linear_sum_assignment

class ObstacleTracker():
    def __init__(self):
        # ROS node initialization
        rospy.init_node('crowd_collision_prob_tracker', disable_signals=True)
        self.node_name = rospy.get_name()
        rospy.logwarn("%s node started" % self.node_name)

        # Store deque with 1 timestep history (current and prev timestep)
        self.robot_pose_history = deque(maxlen=2)
        self.obstacle_poses_history = deque(maxlen=2)
        self.gt_obstacle_poses_history = deque(maxlen=2)
    
        self.robot_timestep_history = deque(maxlen=2)
        self.obstacle_timestep_history = deque(maxlen=2)
        self.gt_obstacle_timestep_history = deque(maxlen=2)

        self.obstacle_radius = 0.0505 #0.3 #0.3/0.25 - bigger, 0.0505 - smaller
        self.robot_radius = 0.177
        self.max_detection_range = 1.0 #3.0 #1.0 #3.0 # rospy.get_param('/turtlebot3/max_scan_range')
        self.min_detection_range = 0.2 #0.18 #rospy.get_param('/turtlebot3/min_scan_range')

        self.cp_ttc_weight = 0.5#0.5
        self.cp_dto_weight = 0.5

        rospy.Subscriber('/robot_pose', Float32MultiArray, self.get_robot_pose)
        rospy.Subscriber('/obstacle_poses', Float32MultiArray, self.get_obstacle_poses)
        rospy.Subscriber('/obstacle_poses_gt', Float32MultiArray, self.get_gt_obstacle_poses)
        rospy.Subscriber('/pedsim_human_poses', Float32MultiArray, self.get_pedsim_human_poses)

        # For RVIZ visualization of CP
        self.max_agents = 12 # 12 - testing, 40 - training
        self.seen_human_poses = []
        self.seen_gt_human_poses = []
        self.pedsim_human_poses = []
        self.obstacle_cp_pub = rospy.Publisher('/obstacles_cp', Float32MultiArray, queue_size=1)
        self.obstacle_cp_gt_pub = rospy.Publisher('/obstacles_cp_gt', Float32MultiArray, queue_size=1)
        # rospy.Subscriber('/pedsim_human_poses', Float32MultiArray, self.get_pedsim_human_poses)

        # Obstacle tracking
        self.tracks = []  # Each track: {'id', 'x', 'y', 'missed'}
        self.next_id = 0
        self.box_size = 0.5
        self.iou_threshold = 0.1
        self.max_missed = 3

        # For robot learning
        self.k_obstacle_count = 8 #0 #1

        # self.cp_obs_pose_vel_msg = Float32MultiArray()
        self.obstacle_pose_vel_pub = rospy.Publisher('/obstacles_pose_vel', Float32MultiArray, queue_size=1)
        self.obstacle_pose_vel_gt_pub = rospy.Publisher('/obstacles_pose_vel_gt', Float32MultiArray, queue_size=1)
        
        self.obstacle_dto_pub = rospy.Publisher('/obstacles_dto', Float32MultiArray, queue_size=1)
        self.obstacle_dto_gt_pub = rospy.Publisher('/obstacles_dto_gt', Float32MultiArray, queue_size=1)

        rospy.Subscriber('/reset_world_signal', Bool, self.get_reset_world_status)
        self.reset_world_status = False

        # Threading lock to prevent runtime error
        # RuntimeError: deque mutated during iteration
        self.gt_obs_pose_lock = threading.Lock()
        self.obs_poses_lock = threading.Lock()
        self.robot_pose_lock = threading.Lock()

        # TESTING
        self.time_diff_between_two_compute = deque(maxlen=2)

        self.actual_node_dt = 0.1

    def spin(self):
        try:
            r = rospy.Rate(10)
            last_time = time.time()

            while not rospy.is_shutdown():
                try:
                    now = time.time()
                    dt = now - last_time
                    self.actual_node_dt = dt
                    last_time = now

                    if dt > 0.12:  # Accepting some drift above 10 Hz
                        rospy.logwarn(f"[{self.node_name}] Loop slow: {dt:.4f}s (expected ~0.100s)")
                    else:
                        rospy.logwarn(f"[{self.node_name}] Loop OK: {dt:.4f}s")
                    self.main()
                    r.sleep()
                except KeyboardInterrupt:
                    break
        except rospy.ROSInterruptException:
            pass

    def get_robot_pose(self, msg):
        data = msg.data
        with self.robot_pose_lock:
            self.robot_pose_history.append(data)
        self.robot_timestep_history.append(rospy.Time.now().to_sec())

    def get_obstacle_poses(self, msg):
        rows = msg.layout.dim[0].size
        cols = msg.layout.dim[1].size
        data = np.array(msg.data).reshape((rows, cols)).tolist()
        self.seen_human_poses = data

        # Only append if the data is different from the last one
        # This prevents unnecessary updates and keeps the history clean
        # This is useful when the obstacle poses do not change frequently
        # with self.obs_poses_lock:
        #     if len(self.obstacle_poses_history) == 0 or data != self.obstacle_poses_history[-1]:
        #         self.obstacle_poses_history.append(data)
        with self.obs_poses_lock:
            self.obstacle_poses_history.append(data)
        self.obstacle_timestep_history.append(rospy.Time.now().to_sec())
        # print("OBSTACLE POSES: ", self.seen_human_poses)
        print("OBSTACLE COUNT: ", len(self.seen_human_poses))

    def get_gt_obstacle_poses(self, msg):
        rows = msg.layout.dim[0].size
        cols = msg.layout.dim[1].size
        data = np.array(msg.data).reshape((rows, cols)).tolist()
        self.seen_gt_human_poses = data

        # Only append if the data is different from the last one
        # This prevents unnecessary updates and keeps the history clean
        # This is useful when the obstacle poses do not change frequently
        # with self.obs_poses_lock:
        #     if len(self.obstacle_poses_history) == 0 or data != self.obstacle_poses_history[-1]:
        #         self.obstacle_poses_history.append(data)
        with self.gt_obs_pose_lock:
            self.gt_obstacle_poses_history.append(data)
        self.gt_obstacle_timestep_history.append(rospy.Time.now().to_sec())
        # print("OBSTACLE POSES: ", self.seen_human_poses)
        print("GT OBSTACLE COUNT: ", len(self.seen_gt_human_poses))

    def get_pedsim_human_poses(self, msg):
        rows = msg.layout.dim[0].size
        cols = msg.layout.dim[1].size
        data = np.array(msg.data).reshape((rows, cols)).tolist()
        self.pedsim_human_poses = data
        with self.gt_obs_pose_lock:
            self.gt_obstacle_poses_history.append(data)
        self.gt_obstacle_timestep_history.append(rospy.Time.now().to_sec())
        # print("PEDSIM HUMAN POSES: ", len(self.pedsim_human_poses))

    def get_reset_world_status(self, msg):
        self.reset_world_status = msg.data

    def detect_reset_world(self):
        if self.reset_world_status == True:
            print("FINISHING RESET SIGNAL")
            self.reset_variables()
            print("RESET")

    def reset_variables(self):
        self.robot_pose_history.clear()
        self.obstacle_poses_history.clear()
        self.gt_obstacle_poses_history.clear()
        self.robot_timestep_history.clear()
        self.obstacle_timestep_history.clear()
        self.gt_obstacle_timestep_history.clear()

        self.reset_world_status = False

    def _create_box(self, x, y):
        half = self.box_size / 2
        return [x - half, y - half, x + half, y + half]  # [xmin, ymin, xmax, ymax]

    def _iou(self, boxA, boxB):
        # Compute intersection
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0.0

        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        return interArea / float(boxAArea + boxBArea - interArea)
    
    def update(self, detections):
        _detections = copy.deepcopy(detections)
        # print("### DETECTIONS: ", _detections)
        if not _detections:
            self.tracks.clear()
            self.next_id = 0
            return []
        detection_boxes = [self._create_box(x, y) for x, y, _ in _detections]
        track_boxes = [self._create_box(t['x'], t['y']) for t in self.tracks]

        cost_matrix = np.ones((len(self.tracks), len(detection_boxes)), dtype=np.float32)

        for i, tbox in enumerate(track_boxes):
            for j, dbox in enumerate(detection_boxes):
                iou = self._iou(tbox, dbox)
                cost_matrix[i, j] = 1 - iou  # lower cost = better match

        assigned_tracks = set()
        assigned_detections = set()

        if self.tracks and _detections:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            for t_idx, d_idx in zip(row_ind, col_ind):
                iou_score = 1 - cost_matrix[t_idx, d_idx]
                if iou_score >= self.iou_threshold:
                    det = _detections[d_idx]
                    self.tracks[t_idx]['x'] = det[0]
                    self.tracks[t_idx]['y'] = det[1]
                    self.tracks[t_idx]['missed'] = 0
                    assigned_tracks.add(t_idx)
                    assigned_detections.add(d_idx)

        # Increment missed count for unassigned tracks
        for i, t in enumerate(self.tracks):
            if i not in assigned_tracks:
                t['missed'] += 1

        # Remove tracks that are missed too long
        self.tracks = [t for t in self.tracks if t['missed'] <= self.max_missed]

        # Add new tracks for unmatched detections
        for j, det in enumerate(_detections):
            if j not in assigned_detections:
                self.tracks.append({
                    'id': self.next_id,
                    'x': det[0],
                    'y': det[1],
                    'missed': 0
                })
                self.next_id += 1

        # print("Updated tracks: ", self.tracks)
        return self.tracks

    def compute_cp_gt(self):
        robot_timestep_history = self.robot_timestep_history.copy()
        with self.robot_pose_lock:
            robot_pose_history = self.robot_pose_history.copy()
        obstacle_timestep_history = self.gt_obstacle_timestep_history.copy()
        with self.gt_obs_pose_lock:
            gt_obstacle_poses_history = copy.deepcopy(self.gt_obstacle_poses_history)

        robot_pose_velocity = []
        obstacle_timestep = 0.0
        obstacle_poses_velocities = []
        collision_prob_ttc = [0.0] * self.max_agents
        collision_prob_dto = [0.0] * self.max_agents
        collision_prob_overall = [0.0] * self.max_agents
        cp_obstacle_pose_vel = []
        dist_to_obstacles = []

        robot_timestep = 0.0
        cp_obs_pose_vel_msg = Float32MultiArray()

        # Compute velocity X and Y from displacement X and Y of robot and obstacle poses
        if len(robot_timestep_history) == 2:
            robot_timestep = robot_timestep_history[1] - robot_timestep_history[0]

        if len(robot_pose_history) == 2 and robot_timestep != 0.0:
            try:
                robot_pose_velocity = [round(((curr - prev) / robot_timestep), 3) for curr, prev in zip(robot_pose_history[1], robot_pose_history[0])]
            except ZeroDivisionError:
                print(robot_timestep)
                print(robot_timestep_history)
                print("Rob TS Error: Division by zero occurred!")
                robot_timestep = 0.1 #float('inf')  # or some default value
                robot_pose_velocity = [round(((curr - prev) / robot_timestep), 3) for curr, prev in zip(robot_pose_history[1], robot_pose_history[0])]

        if len(obstacle_timestep_history) == 2:
            obstacle_timestep = obstacle_timestep_history[1] - obstacle_timestep_history[0]

        if len(gt_obstacle_poses_history) == 2 and obstacle_timestep != 0.0:
            try:
                obstacle_poses_velocities = [
                    [round((b[0] - a[0]) / obstacle_timestep, 3), round((b[1] - a[1]) / obstacle_timestep, 3)]
                    for a, b in zip(gt_obstacle_poses_history[0], gt_obstacle_poses_history[1])
                ]
            except ZeroDivisionError:
                print("Obs TS Error: Division by zero occurred!")
                obstacle_timestep = 0.1 #float('inf')  # or some default value
                obstacle_poses_velocities = [
                    [round((b[0] - a[0]) / obstacle_timestep, 3), round((b[1] - a[1]) / obstacle_timestep, 3)]
                    for a, b in zip(gt_obstacle_poses_history[0], gt_obstacle_poses_history[1])
                ]

        if robot_timestep != 0.0:
            if len(gt_obstacle_poses_history) >= 2 and len(robot_pose_history) >= 2:
                # Compute Collision Probability
                for i in range(len(obstacle_poses_velocities)):
                    # print(gt_obstacle_poses_history[1][i])
                    obs_x, obs_y, obs_id = gt_obstacle_poses_history[1][i]
                    vx, vy = obstacle_poses_velocities[i]
                    # obs_index = int(obs_id) - 1# ensure 0-based index, if using ground truth obstacle IDs
                    obs_index = int(i) # if using ground truth obstacle IDs
                    # print(obs_index)

                    if not (0 <= obs_index < self.max_agents):
                        # print(f"Invalid obstacle index: {obs_index}, skipping...")
                        continue  # skip invalid index

                    robot_relative_pose = [obs_x - robot_pose_history[1][0],
                                        obs_y - robot_pose_history[1][1]]
                    robot_relative_vel = [vx - robot_pose_velocity[0],
                                        vy - robot_pose_velocity[1]]
                    
                    # Compute Collision Probability based on Time to Collision
                    r = self.robot_radius + self.obstacle_radius
                    A = np.dot(robot_relative_vel, robot_relative_vel)
                    B = 2 * np.dot(robot_relative_pose, robot_relative_vel)
                    C = np.dot(robot_relative_pose, robot_relative_pose) - r**2
                    discriminant = B**2 - 4 * A * C

                    if discriminant < 0 or A == 0:
                        ttc = None # or np.inf  # No collision
                    else:
                        sqrt_disc = np.sqrt(discriminant)
                        t1 = (-B - sqrt_disc) / (2 * A)
                        t2 = (-B + sqrt_disc) / (2 * A)
                        ttc = t1 if t1 > 0 else (t2 if t2 > 0 else None)

                    cp_ttc = utils.compute_collision_prob(ttc, robot_timestep)
                    cp_dto = utils.compute_distance_collision_prob(
                        math.hypot(*robot_relative_pose), self.max_detection_range, self.min_detection_range
                    )

                    # print("@: ", cp_ttc)
                    # print("$: ", cp_dto)
                    
                    collision_prob_ttc[obs_index] = cp_ttc
                    collision_prob_dto[obs_index] = cp_dto
                    collision_prob_overall[obs_index] = self.cp_ttc_weight * cp_ttc + self.cp_dto_weight * cp_dto

                    # print("$: ", collision_prob_dto)
                    # print("@: ", collision_prob_ttc)
                    # print("#: ", collision_prob_overall)

                    _relative_dto = math.hypot(*robot_relative_pose)

                    # Populate CP obstacle pose and vel for learning, states are  = [Obs-px, Obs-py, Obs-Vx, Obs-Vy]
                    # 20/6/2025 turtlebot2_second_movingobstacle_groundtruth
                    # 13/10/2025 used in ablation study of CP components
                    #if _relative_dto < self.max_detection_range and _relative_dto > self.min_detection_range:
                    #    cp_obstacle_pose_vel.append([obs_x, obs_y, vx, vy])
                    #    dist_to_obstacles.append(math.hypot(*robot_relative_pose))

                    # 20/6/2025 turtlebot2_second_movingobstacle_groundtruth_relativestates
                    # 15/10/2025 used in K study with attention
                    if _relative_dto < self.max_detection_range and _relative_dto > self.min_detection_range:
                        cp_obstacle_pose_vel.append([robot_relative_pose[0], robot_relative_pose[1],
                                                    robot_relative_vel[0], robot_relative_vel[1]])
                        dist_to_obstacles.append(math.hypot(*robot_relative_pose))

        # Compute overall Collision Probability
        collision_prob_overall = [(self.cp_ttc_weight * x + self.cp_dto_weight * y) for x, y in zip(collision_prob_ttc, collision_prob_dto)]

        # print("BEFORE #: ", collision_prob_overall)
        # print("BEFORE @: ", cp_obstacle_pose_vel)

        # Sort most dangerous obstacle according to CP
        # Only include entries that have valid obstacle state vectors
        if self.cp_ttc_weight == 1.0 and self.cp_dto_weight == 0.0:
            if cp_obstacle_pose_vel:
                # Zip CPs with pose/vel for sorting, but don't overwrite original CP list
                cp_data = list(zip(collision_prob_overall, cp_obstacle_pose_vel))

                # Sort only the cp_obstacle_pose_vel based on CP descending
                cp_data_sorted = sorted(cp_data, key=lambda x: x[0], reverse=True)

                # Extract sorted obstacle pose/vels only (ignore CPs here)
                cp_obstacle_pose_vel_sorted = [pose_vel for _, pose_vel in cp_data_sorted]

                # If all CP values are zero, override with [1e-4, 1e-4, 1e-4, 1e-4]
                if all(cp == 0.0 for cp, _ in cp_data_sorted):
                    cp_obstacle_pose_vel_sorted = [[-self.max_detection_range, 0.0, 0.0, 0.0]]
            else:
                cp_obstacle_pose_vel_sorted = [[-self.max_detection_range, 0.0, 0.0, 0.0]]
        else:
            # Sort most dangerous obstacle according to CP
            # Only include entries that have valid obstacle state vectors
            if cp_obstacle_pose_vel:
                # Zip CPs with pose/vel for sorting, but don't overwrite original CP list
                cp_data = list(zip(collision_prob_overall, cp_obstacle_pose_vel))

                # Sort only the cp_obstacle_pose_vel based on CP descending
                cp_data_sorted = sorted(cp_data, key=lambda x: x[0], reverse=True)

                # Extract sorted obstacle pose/vels only (ignore CPs here)
                cp_obstacle_pose_vel_sorted = [pose_vel for _, pose_vel in cp_data_sorted]
            else:
                cp_obstacle_pose_vel_sorted = []


        print("AFTER #: ", collision_prob_overall)
        print("AFTER @: ", cp_obstacle_pose_vel_sorted)
                
        # Publish Obstacle CP
        obstacles_cp_msg = Float32MultiArray()
        obstacles_cp_msg.data = collision_prob_overall
        self.obstacle_cp_gt_pub.publish(obstacles_cp_msg)


        # Publish DTOs for evaluation purposes (count ego violations)
        obstacles_dto_msg = Float32MultiArray()
        obstacles_dto_msg.data = dist_to_obstacles
        self.obstacle_dto_gt_pub.publish(obstacles_dto_msg)

        # Publish CP obstacle state
        try:
            # Flatten the data
            _cp_obstacle_pose_vel_flatten = [item for sublist in cp_obstacle_pose_vel_sorted for item in sublist]
            cp_obstacle_pose_vel_flatten = [round(x, 6) for x in _cp_obstacle_pose_vel_flatten]

            # Create message
            cp_obs_pose_vel_msg.layout.dim.append(
                MultiArrayDimension(label='rows', size=len(cp_obstacle_pose_vel_sorted), stride=len(cp_obstacle_pose_vel_flatten)))
            cp_obs_pose_vel_msg.layout.dim.append(
                MultiArrayDimension(label='cols', size=len(cp_obstacle_pose_vel_sorted[0]), stride=len(cp_obstacle_pose_vel_sorted[0])))
            cp_obs_pose_vel_msg.data = cp_obstacle_pose_vel_flatten
        except:
            # No obstacle detected, so we create an empty list
            cp_obstacle_pose_vel = [[-self.max_detection_range, 0.0, 0.0, 0.0]]
            
            # Flatten the data
            _cp_obstacle_pose_vel_flatten = [item for sublist in cp_obstacle_pose_vel for item in sublist]
            cp_obstacle_pose_vel_flatten = [x for x in _cp_obstacle_pose_vel_flatten]

            # Create message
            cp_obs_pose_vel_msg.layout.dim.append(
                MultiArrayDimension(label='rows', size=len(cp_obstacle_pose_vel), stride=len(cp_obstacle_pose_vel_flatten)))
            cp_obs_pose_vel_msg.layout.dim.append(
                MultiArrayDimension(label='cols', size=len(cp_obstacle_pose_vel[0]), stride=len(cp_obstacle_pose_vel[0])))
            cp_obs_pose_vel_msg.data = cp_obstacle_pose_vel_flatten

        # print("### CP OBSTACLE POSE VEL: ", cp_obs_pose_vel_msg.data)
        # print("@@@ CP: ", obstacles_cp_msg.data)
        self.obstacle_pose_vel_gt_pub.publish(cp_obs_pose_vel_msg)
    
    def compute_cp(self):
        time_start = time.time()
        robot_timestep_history = self.robot_timestep_history.copy()
        with self.robot_pose_lock:
            robot_pose_history = self.robot_pose_history.copy()
        obstacle_timestep_history = self.obstacle_timestep_history.copy()
        with self.obs_poses_lock:
            obstacle_poses_history = copy.deepcopy(self.obstacle_poses_history)
        # with self.gt_obs_pose_lock:
        #     if len(self.gt_obstacle_poses_history) > 1:
        #         gt_obstacle_poses = copy.deepcopy(self.gt_obstacle_poses_history[1])  # [ [x, y, id], ... ]
        #     else:
        #         print("Warning: Not enough GT obstacle poses history to compute CP.")
        #         return

        robot_pose_velocity = []
        obstacle_poses_velocities = []
        collision_prob_ttc = [0.0] * self.max_agents
        collision_prob_dto = [0.0] * self.max_agents
        collision_prob_overall = [0.0] * self.max_agents
        cp_obstacle_pose_vel = []
        dist_to_obstacles = []

        cp_obs_pose_vel_msg = Float32MultiArray()

        # Compute timesteps
        robot_timestep = robot_timestep_history[1] - robot_timestep_history[0] if len(robot_timestep_history) == 2 else 0.0
        obstacle_timestep = obstacle_timestep_history[1] - obstacle_timestep_history[0] if len(obstacle_timestep_history) == 2 else 0.0

        # Compute robot velocity
        if len(robot_pose_history) == 2 and robot_timestep != 0.0:
            try:
                robot_pose_velocity = [
                    round((robot_pose_history[1][i] - robot_pose_history[0][i]) / robot_timestep, 3)
                    for i in range(2)
                ]
            except ZeroDivisionError:
                print("Robot TS Error: Division by zero")
                robot_timestep = 0.1
                robot_pose_velocity = [
                    round((robot_pose_history[1][i] - robot_pose_history[0][i]) / robot_timestep, 3)
                    for i in range(2)
                ]

        # Compute obstacle velocities
        if len(obstacle_poses_history) == 2 and obstacle_timestep != 0.0:
            try:
                obstacle_poses_velocities = [
                    [round((b[0] - a[0]) / obstacle_timestep, 3), round((b[1] - a[1]) / obstacle_timestep, 3)]
                    for a, b in zip(obstacle_poses_history[0], obstacle_poses_history[1])
                ]
            except ZeroDivisionError:
                print("Obstacle TS Error: Division by zero")
                obstacle_timestep = 0.1
                obstacle_poses_velocities = [
                    [round((b[0] - a[0]) / obstacle_timestep, 3), round((b[1] - a[1]) / obstacle_timestep, 3)]
                    for a, b in zip(obstacle_poses_history[0], obstacle_poses_history[1])
                ]

        # # Match computed poses to GT poses
        # computed_obstacle_poses = obstacle_poses_history[1]
        # computed_to_gt_index = {}
        # for comp_idx, (cx, cy, _) in enumerate(computed_obstacle_poses):
        #     min_dist = float('inf')
        #     matched_gt_idx = None
        #     for gt_idx, (gx, gy, gid) in enumerate(gt_obstacle_poses):
        #         # print("#:", computed_obstacle_poses[comp_idx])
        #         # print("@: ", gt_obstacle_poses[gt_idx])
        #         dist = math.hypot(cx - gx, cy - gy)
        #         # print(f"Computed pose {comp_idx} to GT pose {gt_idx}: dist = {dist}")
        #         if dist < min_dist:
        #             min_dist = dist
        #             matched_gt_idx = int(gid) - 1  # GT-based index
        #     if matched_gt_idx is not None and 0 <= matched_gt_idx < self.max_agents:
        #         computed_to_gt_index[comp_idx] = matched_gt_idx

        # # CP computation
        # if robot_timestep != 0.0 and len(robot_pose_history) == 2 and len(obstacle_poses_history) == 2:
        #     for (obs_x, obs_y, obs_id), (vx, vy) in zip(computed_obstacle_poses, obstacle_poses_velocities):
        #         if obs_id not in computed_to_gt_index:
        #             continue
        #         obs_index = computed_to_gt_index[obs_id]
        #         vx, vy = obstacle_poses_velocities[i]

        #         robot_relative_pose = [obs_x - robot_pose_history[1][0],
        #                             obs_y - robot_pose_history[1][1]]
        #         robot_relative_vel = [vx - robot_pose_velocity[0],
        #                             vy - robot_pose_velocity[1]]

        #         # Time-to-collision calculation
        #         r = self.robot_radius + self.obstacle_radius
        #         A = np.dot(robot_relative_vel, robot_relative_vel)
        #         B = 2 * np.dot(robot_relative_pose, robot_relative_vel)
        #         C = np.dot(robot_relative_pose, robot_relative_pose) - r**2
        #         discriminant = B**2 - 4 * A * C
        #         if discriminant < 0 or A == 0:
        #             ttc = None
        #         else:
        #             sqrt_disc = np.sqrt(discriminant)
        #             t1 = (-B - sqrt_disc) / (2 * A)
        #             t2 = (-B + sqrt_disc) / (2 * A)
        #             ttc = t1 if t1 > 0 else (t2 if t2 > 0 else None)

        #         cp_ttc = utils.compute_collision_prob(ttc, robot_timestep)
        #         cp_dto = utils.compute_distance_collision_prob(
        #             math.hypot(*robot_relative_pose),
        #             self.max_detection_range,
        #             self.min_detection_range
        #         )

        #         collision_prob_ttc[obs_index] = cp_ttc
        #         collision_prob_dto[obs_index] = cp_dto
        #         collision_prob_overall[obs_index] = self.cp_ttc_weight * cp_ttc + self.cp_dto_weight * cp_dto

        #         _relative_dto = math.hypot(*robot_relative_pose)
        #         if self.min_detection_range < _relative_dto < self.max_detection_range:
        #             cp_obstacle_pose_vel.append([
        #                 robot_relative_pose[0], robot_relative_pose[1],
        #                 robot_relative_vel[0], robot_relative_vel[1]
        #             ])
        #             dist_to_obstacles.append(_relative_dto)

        # # Publish CP
        # cpoverall_rounded = [round(x, 3) for x in collision_prob_overall]
        # obstacles_cp_msg = Float32MultiArray()
        # obstacles_cp_msg.data = cpoverall_rounded
        # self.obstacle_cp_pub.publish(obstacles_cp_msg)

        # # Publish DTO
        # obstacles_dto_msg = Float32MultiArray()
        # obstacles_dto_msg.data = dist_to_obstacles
        # self.obstacle_dto_pub.publish(obstacles_dto_msg)

        # # Publish relative pose + velocity
        # try:
        #     _cp_obstacle_pose_vel_flatten = [item for sublist in cp_obstacle_pose_vel for item in sublist]
        #     cp_obstacle_pose_vel_flatten = [round(x, 3) for x in _cp_obstacle_pose_vel_flatten]
        #     cp_obs_pose_vel_msg.layout.dim.append(
        #         MultiArrayDimension(label='rows', size=len(cp_obstacle_pose_vel), stride=len(cp_obstacle_pose_vel_flatten)))
        #     cp_obs_pose_vel_msg.layout.dim.append(
        #         MultiArrayDimension(label='cols', size=4, stride=4))
        #     cp_obs_pose_vel_msg.data = cp_obstacle_pose_vel_flatten
        # except:
        #     # Default if no obs
        #     cp_obstacle_pose_vel = [[1e-6, 1e-6, 1e-6, 1e-6]]
        #     cp_obs_pose_vel_msg.layout.dim.append(
        #         MultiArrayDimension(label='rows', size=1, stride=4))
        #     cp_obs_pose_vel_msg.layout.dim.append(
        #         MultiArrayDimension(label='cols', size=4, stride=4))
        #     cp_obs_pose_vel_msg.data = [1e-6, 1e-6, 1e-6, 1e-6]

        # self.obstacle_pose_vel_pub.publish(cp_obs_pose_vel_msg)

    def compute_cp_from_tracks(self):
        cp_obs_pose_vel_msg = Float32MultiArray()

        # print("A: ", self.robot_pose_history)
        # print("B: ", self.tracks)
        # print("C: ", self.obstacle_poses_history)
        # Early exit: Not enough robot history or no tracks
        if len(self.robot_pose_history) < 2 or len(self.tracks) == 0 or len(self.obstacle_poses_history) < 1:
            # Publish default dummy message
            # Default fallback
            cp_obs_pose_vel_msg = Float32MultiArray()
            fallback = [[-self.max_detection_range, 0.0, 0.0, 0.0] for _ in range(self.k_obstacle_count)]
            flat = [item for sublist in fallback for item in sublist]
            cp_obs_pose_vel_msg.data = flat

            dim1 = MultiArrayDimension()
            dim1.label = "rows"
            dim1.size = self.k_obstacle_count
            dim1.stride = len(flat)
            cp_obs_pose_vel_msg.layout.dim.append(dim1)

            dim2 = MultiArrayDimension()
            dim2.label = "cols"
            dim2.size = 4
            dim2.stride = 4
            cp_obs_pose_vel_msg.layout.dim.append(dim2)
            print("Early exit 1")
            print("### CP OBSTACLE POSE VEL: ", cp_obs_pose_vel_msg.data)
            self.obstacle_pose_vel_pub.publish(cp_obs_pose_vel_msg)
            return

        robot_timestep = self.robot_timestep_history[-1] - self.robot_timestep_history[-2]
        if robot_timestep <= 0.0:
            # Default fallback
            cp_obs_pose_vel_msg = Float32MultiArray()
            fallback = [[-self.max_detection_range, 0.0, 0.0, 0.0] for _ in range(self.k_obstacle_count)]
            flat = [item for sublist in fallback for item in sublist]
            cp_obs_pose_vel_msg.data = flat

            dim1 = MultiArrayDimension()
            dim1.label = "rows"
            dim1.size = self.k_obstacle_count
            dim1.stride = len(flat)
            cp_obs_pose_vel_msg.layout.dim.append(dim1)

            dim2 = MultiArrayDimension()
            dim2.label = "cols"
            dim2.size = 4
            dim2.stride = 4
            cp_obs_pose_vel_msg.layout.dim.append(dim2)
            print("Early exit 2")
            print("### CP OBSTACLE POSE VEL: ", cp_obs_pose_vel_msg.data)
            self.obstacle_pose_vel_pub.publish(cp_obs_pose_vel_msg)
            return

        robot_pos_prev = self.robot_pose_history[-2]
        robot_pos_curr = self.robot_pose_history[-1]
        robot_vel = [(robot_pos_curr[0] - robot_pos_prev[0]) / robot_timestep,
                    (robot_pos_curr[1] - robot_pos_prev[1]) / robot_timestep]

        # Initialize output arrays
        collision_prob_overall = [0.0] * self.max_agents
        collision_prob_ttc = [0.0] * self.max_agents
        collision_prob_dto = [0.0] * self.max_agents
        cp_obstacle_pose_vel = []
        dist_to_obstacles = []
        pose_vel_and_cp = [] # New list to pair CP with the pose, vel

        # Ground truth for association
        with self.gt_obs_pose_lock:
            gt_obstacles = copy.deepcopy(self.obstacle_poses_history[-1])  # [ [x, y, id], ... ]

        # Step 1: Match tracked obstacle to GT obstacle (based on nearest distance)
        track_to_gt_index = {}
        used_gt_indices = set()
        for t in self.tracks:
            min_dist = float('inf')
            matched_gt = None
            for i, (gx, gy, gid) in enumerate(gt_obstacles):
                if i in used_gt_indices:
                    continue
                dist = math.hypot(t['x'] - gx, t['y'] - gy)
                if dist < min_dist:
                    min_dist = dist
                    matched_gt = (i, int(gid))  # i = index in GT list, gid = ground truth ID
            if matched_gt:
                i, gt_index = matched_gt
                if 0 <= gt_index < self.max_agents:
                    track_to_gt_index[t['id']] = gt_index
                    used_gt_indices.add(i)

        
        # Ensure tracked obstacles start from 0..N-1 for filling up CP array properly
        # Collect all current track IDs
        track_ids = [int(t['id']) for t in self.tracks]

        # Map arbitrary track IDs -> compact indices 0..N-1
        id_remap = {tid: idx for idx, tid in enumerate(track_ids)}
        
        # Step 2: Compute CP for each track and insert into GT-indexed CP array
        for t in self.tracks:
            # print(self.tracks)
            # print(len(self.tracks))
            if t['id'] not in track_to_gt_index:
                continue  # Skip if no valid match

            # obs_index = track_to_gt_index[t['id']]

            # Ensure tracked obstacles start from 0..N-1 for filling up CP array properly
            track_id = int(t['id'])
            compact_index = id_remap[track_id]
            obs_index = compact_index   # always 0..N-1

            # Compute velocity from previous frame
            if 'prev_x' in t and 'prev_y' in t:
                vx = (t['x'] - t['prev_x']) / robot_timestep
                vy = (t['y'] - t['prev_y']) / robot_timestep
            else:
                vx, vy = 0.0, 0.0

            # Save current as previous for next time
            t['prev_x'] = t['x']
            t['prev_y'] = t['y']

            rel_pos = [t['x'] - robot_pos_curr[0], t['y'] - robot_pos_curr[1]]
            rel_vel = [vx - robot_vel[0], vy - robot_vel[1]]

            r = self.robot_radius + self.obstacle_radius
            A = np.dot(rel_vel, rel_vel)
            B = 2 * np.dot(rel_pos, rel_vel)
            C = np.dot(rel_pos, rel_pos) - r**2
            discriminant = B**2 - 4*A*C

            if discriminant < 0 or A == 0:
                ttc = None
            else:
                sqrt_disc = math.sqrt(discriminant)
                t1 = (-B - sqrt_disc) / (2*A)
                t2 = (-B + sqrt_disc) / (2*A)
                ttc = t1 if t1 > 0 else (t2 if t2 > 0 else None)

            dto = math.hypot(*rel_pos)

            cp_ttc = utils.compute_collision_prob(ttc, robot_timestep)
            cp_dto = utils.compute_distance_collision_prob(dto, self.max_detection_range, self.min_detection_range)
            cp = self.cp_ttc_weight * cp_ttc + self.cp_dto_weight * cp_dto

            # print("#@$: ", t['id'])
            # print("###: ", obs_index)
            try:
                collision_prob_overall[obs_index] = cp
                collision_prob_ttc[obs_index] = cp_ttc
                collision_prob_dto[obs_index] = cp_dto
            except Exception as e:
                print(e)

            # print(collision_prob_dto)
            # print(collision_prob_ttc)
            # print(collision_prob_overall)

            if self.min_detection_range < dto < self.max_detection_range:
                # print("WITHIN RANGE, APPEND")
                pose_vel = [rel_pos[0], rel_pos[1], rel_vel[0], rel_vel[1]]
                pose_vel_and_cp.append((cp, pose_vel))
                cp_obstacle_pose_vel.append([rel_pos[0], rel_pos[1], rel_vel[0], rel_vel[1]])
                dist_to_obstacles.append(dto)
            else:
                # print("######################!!!!!!!!!!!!!!")
                cp_obstacle_pose_vel.append([-self.max_detection_range, 0.0, 0.0, 0.0])

        # print("BEFORE #: ", collision_prob_overall)
        # print("BEFORE @: ", cp_obstacle_pose_vel)
        # print("BEFORE $: ", pose_vel_and_cp)

        # Sort by CP descending
        pose_vel_and_cp.sort(key=lambda x: -x[0])

        # Split into separate lists
        cp_sorted = [x[0] for x in pose_vel_and_cp]
        pose_vel_sorted = [x[1] for x in pose_vel_and_cp]

        # print("AFTER #: ", cp_sorted)
        # print("AFTER $: ", pose_vel_sorted)

        # Publish CP array
        cp_msg = Float32MultiArray()
        cp_msg.data = collision_prob_overall
        self.obstacle_cp_pub.publish(cp_msg)

        # Publish DTO
        dto_msg = Float32MultiArray()
        dto_msg.data = dist_to_obstacles
        self.obstacle_dto_pub.publish(dto_msg)

        # Publish relative obstacle state
        try:
            cp_obs_pose_vel_msg = Float32MultiArray()
            flat = [item for sublist in pose_vel_sorted for item in sublist]
            cp_obs_pose_vel_msg.data = flat

            # Create new dimension objects
            dim1 = MultiArrayDimension()
            dim1.label = "rows"
            dim1.size = len(pose_vel_sorted)
            dim1.stride = len(flat)
            cp_obs_pose_vel_msg.layout.dim.append(dim1)

            dim2 = MultiArrayDimension()
            dim2.label = "cols"
            dim2.size = len(pose_vel_sorted[0]) if pose_vel_sorted else 0
            dim2.stride = len(pose_vel_sorted[0]) if pose_vel_sorted else 0
            cp_obs_pose_vel_msg.layout.dim.append(dim2)

            # cp_obs_pose_vel_msg = Float32MultiArray()
            # cp_obs_pose_vel_msg.layout.dim.append(MultiArrayDimension(label='rows', size=len(cp_obstacle_pose_vel), stride=len(flat)))
            # cp_obs_pose_vel_msg.layout.dim.append(MultiArrayDimension(label='cols', size=4, stride=4))
            # cp_obs_pose_vel_msg.data = flat
        except Exception as e:
            rospy.logwarn(f"CP Pose Vel formatting failed: {e}")
            # Default fallback
            cp_obs_pose_vel_msg = Float32MultiArray()
            fallback = [[-self.max_detection_range, 0.0, 0.0, 0.0] for _ in range(self.k_obstacle_count)]
            flat = [item for sublist in fallback for item in sublist]
            cp_obs_pose_vel_msg.data = flat

            dim1 = MultiArrayDimension()
            dim1.label = "rows"
            dim1.size = self.k_obstacle_count
            dim1.stride = len(flat)
            cp_obs_pose_vel_msg.layout.dim.append(dim1)

            dim2 = MultiArrayDimension()
            dim2.label = "cols"
            dim2.size = 4
            dim2.stride = 4
            cp_obs_pose_vel_msg.layout.dim.append(dim2)
            # cp_obs_pose_vel_msg = Float32MultiArray()
            # cp_obs_pose_vel_msg.layout.dim.append(MultiArrayDimension(label='rows', size=1, stride=4))
            # cp_obs_pose_vel_msg.layout.dim.append(MultiArrayDimension(label='cols', size=4, stride=4))
            # cp_obs_pose_vel_msg.data = [1e-6] * 4

        # print("### CP OBSTACLE POSE VEL: ", cp_obs_pose_vel_msg.data)
        # print(" CP: ", cp_msg.data)
        self.obstacle_pose_vel_pub.publish(cp_obs_pose_vel_msg)

        
    def main(self):
        self.detect_reset_world()
        start_time = time.time()
        # self.time_diff_between_two_compute.append(time.time())
        self.compute_cp_gt()
        self.compute_cp()
        self.update(self.seen_human_poses)
        self.compute_cp_from_tracks()
        end_time = time.time() - start_time
        #print(f"END TIME: {end_time:.8f} seconds")
        print("ACTUAL TIME: ", self.actual_node_dt)

if __name__ == '__main__':
    try:
        ot = ObstacleTracker()
        ot.spin()

    except rospy.ROSInterruptException:
        pass
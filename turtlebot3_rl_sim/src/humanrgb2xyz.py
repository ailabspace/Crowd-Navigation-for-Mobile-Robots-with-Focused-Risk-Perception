#!/usr/bin/env python
import rospy
import numpy as np
import cv2
import utils
import math
import time
import logging
import copy
import matplotlib.pyplot as plt
import sensor_msgs.point_cloud2 as pc2
import tf
import tf2_ros
import tf2_geometry_msgs

from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
from geometry_msgs.msg import Point, Pose
from darknet_ros_msgs.msg import BoundingBoxes, ObjectCount
from visualization_msgs.msg import Marker
from nav_msgs.msg import Odometry
from turtlebot3_rl_sim.msg import FloatArray
from turtlebot3_rl_sim.msg import FloatList
from tf.transformations import euler_from_quaternion

from pedsim_msgs.msg import AgentStates
from sensor_msgs.msg import PointCloud2

from gazebo_msgs.msg import ModelState

from geometry_msgs.msg import PointStamped
from std_msgs.msg import Float32MultiArray, MultiArrayDimension



def set_rospy_log_lvl(log_level):
    logger = logging.getLogger('rosout')
    logger.setLevel(rospy.impl.rosout._rospy_to_logging_levels[log_level])


class HumanRGB2XYZ():
    def __init__(self):
        # ROS node initialization
        rospy.init_node('humanrgb2xyz', disable_signals=True)
        set_rospy_log_lvl(rospy.DEBUG)
        node_name = rospy.get_name()
        rospy.logwarn("%s node started" % node_name)

        # Face detector internal data
        self.bridge = CvBridge()

        self.point = Point()
        self.rgb_array = None
        self.depth_array = None
        self.depth_array_roi = None
        self.rgb_image_roi = None
        self.rgb_image_rois = None
        self.depth_image_roi = None
        self.goal_pub = None
        self.face_detect_pub = None
        self.face_detected = False
        self.rois = None
        self.roi_xmin = 0
        self.roi_ymin = 0
        self.roi_xmax = 0
        self.roi_ymax = 0
        self.human_positions = None
        self.human_count = 0
        self.position = Pose()
        self.orientation = None

        self.obstacle_poses_msg = Float32MultiArray()

        # Subscribers
        # rospy.Subscriber("/camera/rgb/image_raw", Image, self.rgb_channel_callback)
        # rospy.Subscriber("/camera/depth/image_raw", Image, self.depth_channel_callback)

        # rospy.Subscriber("/camera/depth/points", PointCloud2, self.pointcloud_callback)
        
        # Simulated robot
        # rospy.Subscriber("/depth_registered/points", PointCloud2, self.pointcloud_callback)
        # rospy.Subscriber("/image_rect_color", Image, self.rgb_channel_callback)
        # rospy.Subscriber("/depth_registered/image_rect", Image, self.depth_channel_callback)
        # rospy.Subscriber("/darknet_ros/bounding_boxes", BoundingBoxes, self.get_boundingbox_callback)

        # Physical robot (Astra2 / 3dsensor.launch)
        rospy.Subscriber("/camera/depth_registered/points", PointCloud2, self.pointcloud_callback)
        rospy.Subscriber("/camera/rgb/image_raw/compressed", Image, self.rgb_channel_callback)
        rospy.Subscriber("camera/depth_registered/hw_registered/image_rect", Image, self.depth_channel_callback)
        rospy.Subscriber("/darknet_ros/bounding_boxes", BoundingBoxes, self.get_boundingbox_callback)

        # Physical robot (Intel realsense2)
        # rospy.Subscriber("/camera/depth/color/points", PointCloud2, self.pointcloud_callback)
        # rospy.Subscriber("/camera/color/image_raw", Image, self.rgb_channel_callback)
        # rospy.Subscriber("camera/depth/image_rect_raw", Image, self.depth_channel_callback)
        # rospy.Subscriber("/darknet_ros/bounding_boxes", BoundingBoxes, self.get_boundingbox_callback)

        rospy.Subscriber("/darknet_ros/found_object", ObjectCount, self.objectcount_callback)

        rospy.Subscriber("/odom", Odometry, self.odom_callback)

        # Debug pedestrian position
        rospy.Subscriber("/pedsim_simulator/simulated_agents", AgentStates, self.get_agent_states)
        self.agent_position = None
        # self.global_goal_timer = rospy.Timer(rospy.Duration(0.04), self.publish_global_goal_box)  # ~25 Hz
        # self.local_goal_timer = rospy.Timer(rospy.Duration(0.04), self.publish_local_goal_box)  # ~25 Hz
        # self.pub_local_goal_marker = rospy.Publisher('/local_goal_marker', Marker, queue_size=1)

        # rospy.Subscriber("/camera/point_cloud/cloud_registered", PointCloud2, self.pointcloud_callback)
        self.latest_pointcloud = None

        # Publishers
        # self.pub_human_pose = rospy.Publisher('/human_poses', FloatArray, queue_size=1)
        # self.pub_human_pose_shape = rospy.Publisher('/human_marker', Marker, queue_size=1)
        # self.pub_robot_pose_shape = rospy.Publisher('/robot_marker', Marker, queue_size=1)

        # Goal region gazebo visualization
        self.pub_model = rospy.Publisher('gazebo/set_model_state', ModelState, queue_size=1)

        # TF2 listener
        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # For CP computation
        self.robot_pose_msg = Float32MultiArray()
        self.obstacle_poses_pub = rospy.Publisher('/obstacle_poses', Float32MultiArray, queue_size=1)
        self.robot_pose_pub = rospy.Publisher('/robot_pose', Float32MultiArray, queue_size=1)

    def spin(self):
        """
            Function: Runs continuous loop with specified rate in Hz

            Within the main function, the 3D position and status of detected face
            is published through the publisher.
        """
        try:
            r = rospy.Rate(20)

            while not rospy.is_shutdown():
                try:
                    self.main()
                    r.sleep()

                except KeyboardInterrupt:
                    break

        except rospy.ROSInterruptException:
            pass

    def main(self):
        """
            Function: Publishes the positions of detected humans and robot for CP computation
        """
        # Get robot pose once per cycle
        if self.position is not None:
            try:
                robot_pose = [self.position.x, self.position.y]
            except AttributeError:
                robot_pose = [self.position.position.x, self.position.position.y]
            self.robot_pose_msg.data = robot_pose

            self.robot_pose_pub.publish(self.robot_pose_msg)

        # Publish obstacle poses for CP tracker with ground truth
        if self.human_positions is not None:
            obstacle_poses = copy.deepcopy(self.human_positions)
            print("human positions count: ", len(obstacle_poses))
            print("human positions: ", obstacle_poses)

            # Check for valid positions
            valid_human_positions = []
            for i, pos in enumerate(obstacle_poses):
                if all(np.isfinite(pos)):
                    valid_human_positions.append(pos)
                else:
                    rospy.logwarn(f"Skipping invalid human position {i}: {pos}")

            obstacle_pose_flatten = [item for sublist in valid_human_positions for item in sublist]
            self.obstacle_poses_msg.data = obstacle_pose_flatten
            
            # Clear and recreate dimensions to prevent accumulation
            self.obstacle_poses_msg.layout.dim = []
            
            # Create new dimension objects
            dim1 = MultiArrayDimension()
            dim1.label = "rows"
            dim1.size = len(valid_human_positions)  # number of rows
            dim1.stride = len(obstacle_pose_flatten)  # total size
            self.obstacle_poses_msg.layout.dim.append(dim1)

            dim2 = MultiArrayDimension()
            dim2.label = "cols"
            dim2.size = len(valid_human_positions[0]) if valid_human_positions else 0  # number of columns
            dim2.stride = len(valid_human_positions[0]) if valid_human_positions else 0  # columns per row
            self.obstacle_poses_msg.layout.dim.append(dim2)

            self.obstacle_poses_pub.publish(self.obstacle_poses_msg)

    def pointcloud_callback(self, msg):
        self.latest_pointcloud = msg

        # Log PointCloud timestamp
        pc_stamp = msg.header.stamp
        # rospy.loginfo("PointCloud timestamp: %s.%s", pc_stamp.secs, pc_stamp.nsecs)

        # Try checking TF availability first
        try:
            transform = self.tf_buffer.lookup_transform(
                "odom", msg.header.frame_id, pc_stamp, rospy.Duration(0.2)
            )
            # rospy.loginfo("Using transform at time: %s.%s", transform.header.stamp.secs, transform.header.stamp.nsecs)
        except (tf2_ros.LookupException, tf2_ros.ExtrapolationException) as e:
            rospy.logwarn("Skipping frame: TF not available at pointcloud time. Reason: %s", str(e))
            return

        # Once transform is valid, proceed with processing
        # self.main()

    # def pointcloud_callback(self, msg):
    #     self.latest_pointcloud = msg
    #     pc_stamp = msg.header.stamp

    #     if self.tf_buffer.can_transform("odom", msg.header.frame_id, pc_stamp, rospy.Duration(0.2)):
    #         transform = self.tf_buffer.lookup_transform("odom", msg.header.frame_id, pc_stamp)
    #         rospy.loginfo("Used exact timestamp for TF lookup.")
    #     else:
    #         rospy.logwarn("Exact TF not found at pointcloud time. Falling back to latest available TF.")
    #         try:
    #             transform = self.tf_buffer.lookup_transform("odom", msg.header.frame_id, rospy.Time(0))
    #         except (tf2_ros.LookupException, tf2_ros.ExtrapolationException) as e:
    #             rospy.logwarn("Skipping frame: Even latest TF lookup failed. Reason: %s", str(e))
    #             return

    #     # Continue processing here

    def rgb_channel_callback(self, msg):
        """
            Function: Detects face based on the RGB Image of Kinect

            By subscribing to Kinect's RGB Image channel, we have obtained
            an array of RGB pixels which is needed to be reshaped to properly
            apply Haar's cascade.
        """
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg)

        except CvBridgeError as e:
            print(e)

        rgb_image_rois = []
        for i in range(len(self.rois)):
            rgb_img_roi = cv_image[self.rois[i][1]:self.rois[i][3], self.rois[i][0]:self.rois[i][2]]
            rgb_image_rois.append(rgb_img_roi)

        self.rgb_image_rois = rgb_image_rois

    def depth_channel_callback(self, msg):
        """
            Function: Applies the ROI obtained from Haar's cascade
                        to depth image of Kinect

            The ROI of detected face from RGB Image channel is applied to
            the depth image channel to obtain the depth image of detected
            face. This is required to compute the 3D position of the face.
        """
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg)

        except CvBridgeError as e:
            print(e)

        human_coordinates = []
        checked_for_nan = False
        try:
            for i in range(len(self.rois)):
                depth_image_roi = cv_image[self.rois[i][1]:self.rois[i][3], self.rois[i][0]:self.rois[i][2]]

                # Convert depth image to pointcloud to real world coordinate
                try:
                    _human_coordinates = self.get_xyz_from_pointcloud(self.rois[i])

                    if np.nan not in _human_coordinates:
                        human_coordinates.append(_human_coordinates)
                    else:
                        print("NAN")
                except Exception as e:
                    # print(e)
                    pass
        except Exception as e:
            # print(e)
            pass

        self.human_positions = human_coordinates

    def publish_local_goal_marker(self, position):
        marker = Marker()
        marker.header.frame_id = "odom"  # or "map", depending on your TF
        marker.header.stamp = rospy.Time.now()
        marker.ns = "local_goal"
        marker.id = 0
        marker.type = Marker.CUBE  # or Marker.SPHERE
        marker.action = Marker.ADD

        marker.pose.position.x = position[0]
        marker.pose.position.y = position[1]
        marker.pose.position.z = 0.2  # slightly raised to make visible in RViz
        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = 0.0
        marker.pose.orientation.w = 1.0

        marker.scale.x = 0.3
        marker.scale.y = 0.3
        marker.scale.z = 0.3

        marker.color.a = 1.0  # transparency
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0

        self.pub_local_goal_marker.publish(marker)

    def publish_global_goal_box(self, event):
        if self.agent_position is not None:
            self.set_model_position('global_goal_box', [self.agent_position[0], self.agent_position[1], 0])

    def publish_local_goal_box(self, event):
        if self.human_positions is not None and len(self.human_positions) > 0:
            self.set_model_position('local_goal_box', [self.human_positions[0][0], self.human_positions[0][1], 0])
    
    def get_agent_states(self, msg):
        for agent in msg.agent_states:
            x = agent.pose.position.x
            y = agent.pose.position.y
            z = agent.pose.position.z

            self.agent_position = [x, y, z]
            #rospy.loginfo("Agent ID: %d -> Position: x=%.2f, y=%.2f, z=%.2f", agent.id, x, y, z)

    def get_boundingbox_callback(self, msg):
        """
            Get bounding box from darknet_ros yolo human detector (remove all class except "person" in yolov3.yaml)
            Only get those with high probability > 85%
        """
        bounding_boxes = []
        boundingbox = msg.bounding_boxes
        human_count = 0  # Following probability range
        for i in range(len(boundingbox)):
            if boundingbox[i].probability > 0.85:
                human_count += 1
                _bounding_box = [boundingbox[i].xmin, boundingbox[i].ymin, boundingbox[i].xmax, boundingbox[i].ymax]
                bounding_boxes.append(_bounding_box)
                # self.roi_xmin = boundingbox[i].xmin
                # self.roi_ymin = boundingbox[i].ymin
                # self.roi_xmax = boundingbox[i].xmax
                # self.roi_ymax = boundingbox[i].ymax

        self.human_count = human_count
        self.rois = bounding_boxes

    def objectcount_callback(self, msg):
        """
            Get the object detection count. We only use human class here, so this will count the number of detected
            humans.
        """
        objectcount = msg.count
        self.human_count = objectcount

        if self.human_count < 1:
            self.human_count = 0
            self.rois = None

    def odom_callback(self, msg):
        self.position = msg.pose.pose.position
        self.orientation = msg.pose.pose.orientation

    def set_model_position(self, model_name, pose):
        model_object = ModelState()
        model_object.model_name = model_name
        model_object.pose.position.x = pose[0]
        model_object.pose.position.y = pose[1]
        model_object.pose.position.z = pose[2]

        # rospy.loginfo("Publishing local goal at time: %s", rospy.Time.now().to_sec())
        self.pub_model.publish(model_object)


    def check_tf(self):
        pc_frame = self.latest_pointcloud.header.frame_id
        world_frame = "base_link"

        try:
            trans = self.tf_buffer.lookup_transform(world_frame, pc_frame, rospy.Time(0), rospy.Duration(1.0))
            rospy.loginfo("Transform from %s to %s: %s", pc_frame, world_frame, trans)
            return trans
        except Exception as e:
            rospy.logwarn("Transform lookup failed: %s", e)
            return None

    def transform_point_to_world(self, point_cam, frame_id):
        try:
            # Create a stamped point in the camera frame
            point_stamped = PointStamped()
            point_stamped.header.frame_id = frame_id
            point_stamped.header.stamp = rospy.Time(0)  # Use latest transform
            point_stamped.point.x = point_cam[0]
            point_stamped.point.y = point_cam[1]
            point_stamped.point.z = point_cam[2]

            # Transform point to base_link frame
            transform = self.tf_buffer.lookup_transform(
                "odom", frame_id, rospy.Time(0), rospy.Duration(1.0)
            )
            # rospy.loginfo("Using transform at time: %s.%s", transform.header.stamp.secs, transform.header.stamp.nsecs)
            point_transformed = tf2_geometry_msgs.do_transform_point(point_stamped, transform)

            return [
                point_transformed.point.x,
                point_transformed.point.y,
                point_transformed.point.z,
            ]

        except Exception as e:
            rospy.logwarn("TF2 transform failed: %s", str(e))
            return [float('nan')] * 3

    def get_xyz_from_pointcloud_original(self, roi):
        start_time = time.time()
        if self.latest_pointcloud is None or self.orientation is None:
            rospy.logwarn("Missing point cloud or robot orientation.")
            return [float('nan'), float('nan'), float('nan')]

        width = self.latest_pointcloud.width
        height = self.latest_pointcloud.height

        # Important: skip_nans=False to preserve order
        points = pc2.read_points(self.latest_pointcloud, skip_nans=False, field_names=("x", "y", "z"))
        point_list = list(points)

        xmin, ymin, xmax, ymax = roi
        selected_points = []

        for v in range(ymin, ymax):
            for u in range(xmin, xmax):
                index = v * width + u
                if index < len(point_list):
                    x, y, z = point_list[index]
                    if not any(np.isnan([x, y, z])) and 0.1 < z < 10.0: # Original
                    # if not any(np.isnan([x, y, z])) and 0.18 < z < 1.0: # 0.18 < z < 1.0 model
                        selected_points.append([x, y, z])

        if len(selected_points) == 0:
            rospy.logwarn("No valid points in ROI.")
            return [float('nan'), float('nan'), float('nan')]
        

        # USE MEAN
        # avg_point = np.mean(selected_points, axis=0)  # In camera frame
        
        # USE MEDIAN for outlier rejection
        avg_point = np.median(selected_points, axis=0)

        # Transform to world frame
        x_cam, y_cam, z_cam = avg_point

        # Get robot pose
        # robot_pos = np.array([self.position.x, self.position.y, self.position.z])
        # quat = self.orientation
        # quaternion = [quat.x, quat.y, quat.z, quat.w]
        # rot_matrix = tf.transformations.quaternion_matrix(quaternion)[:3, :3]
        
        # # Apply rotation and translation
        # point_in_world = rot_matrix.dot(np.array([x_cam, y_cam, z_cam])) + robot_pos

        # Use tf2 to transform point to world frame
        pc_frame = self.latest_pointcloud.header.frame_id
        point_in_world = self.transform_point_to_world(avg_point, pc_frame)

        end_time = time.time() - start_time
        rospy.loginfo("Point cloud processing time: %.4f seconds", end_time)
        self.publish_local_goal_marker(point_in_world)

        # print("COMPUTED (camera):", avg_point)
        # print("COMPUTED (world):", point_in_world)
        # print("GT:", self.agent_position)

        if self.agent_position is not None:
            print("Error    :  ",
                  [point_in_world[0] - self.agent_position[0], point_in_world[1] - self.agent_position[1]])

        return point_in_world
    

    def get_xyz_from_pointcloud_optimize1(self, roi):
        start_time = time.time()

        if self.latest_pointcloud is None or self.orientation is None:
            rospy.logwarn("Missing point cloud or robot orientation.")
            return [float('nan'), float('nan'), float('nan')]

        width = self.latest_pointcloud.width
        height = self.latest_pointcloud.height

        # Important: skip_nans=False to preserve indexing
        points = pc2.read_points(self.latest_pointcloud, skip_nans=False, field_names=("x", "y", "z"))
        point_list = list(points)

        xmin, ymin, xmax, ymax = roi

        # === FAST METHOD: Use bottom-center pixel ===
        u = xmin + (xmax - xmin) // 2
        v = ymax - 1  # bottom row of bounding box

        index = v * width + u
        if index >= len(point_list):
            rospy.logwarn("Index out of bounds for point cloud.")
            return [float('nan'), float('nan'), float('nan')]

        x, y, z = point_list[index]

        if not any(np.isnan([x, y, z])) and 0.1 < z < 10.0: # Original
        # if not any(np.isnan([x, y, z])) and 0.18 < z < 1.0: # 0.18 < z < 1.0 model
            rospy.logwarn("Invalid or out-of-range point at bottom-center of ROI.")
            return [float('nan'), float('nan'), float('nan')]

        avg_point = [x, y, z]  # Already "averaged" as single point

        # === Transform to world frame ===
        d_start_time = time.time()

        pc_frame = self.latest_pointcloud.header.frame_id
        point_in_world = self.transform_point_to_world(avg_point, pc_frame)

        end_time = time.time() - start_time
        rospy.loginfo("Point cloud processing time: %.4f seconds", end_time)

        self.publish_local_goal_marker(point_in_world)
        # print("COMPUTED (camera):", avg_point)
        # print("COMPUTED (world):", point_in_world)
        # print("GT:", self.agent_position)

        if self.agent_position is not None:
            print("Error    :  ",
                  [point_in_world[0] - self.agent_position[0], point_in_world[1] - self.agent_position[1]])

        return point_in_world
    
    def get_xyz_from_pointcloud_optimize2(self, roi):
        start_time = time.time()

        if self.latest_pointcloud is None or self.orientation is None:
            rospy.logwarn("Missing point cloud or robot orientation.")
            return [float('nan')] * 3

        width = self.latest_pointcloud.width
        height = self.latest_pointcloud.height

        xmin, ymin, xmax, ymax = roi
        target_u = (xmin + xmax) // 2
        target_v = ymax - 1  # bottom-center point of the ROI
        target_index = target_v * width + target_u

        gen = pc2.read_points(self.latest_pointcloud, skip_nans=False, field_names=("x", "y", "z"))

        x = y = z = float('nan')
        for i, pt in enumerate(gen):
            if i == target_index:
                x, y, z = pt
                break

        if not any(np.isnan([x, y, z])) and 0.1 < z < 10.0: # Original
        # if not any(np.isnan([x, y, z])) and 0.18 < z < 1.0: # 0.18 < z < 1.0 model
            rospy.logwarn("Invalid or out-of-range point at target pixel.")
            return [float('nan')] * 3

        avg_point = [x, y, z]
        pc_frame = self.latest_pointcloud.header.frame_id
        point_in_world = self.transform_point_to_world(avg_point, pc_frame)

        total_time = time.time() - start_time
        rospy.loginfo("Point cloud processing time: %.4f seconds", total_time)

        self.publish_local_goal_marker(point_in_world)
        # print("COMPUTED (camera):", avg_point)
        # print("COMPUTED (world):", point_in_world)
        # print("GT:", self.agent_position)

        if self.agent_position is not None:
            print("Error    :  ",
                  [point_in_world[0] - self.agent_position[0], point_in_world[1] - self.agent_position[1]])

        return point_in_world

    def get_xyz_from_pointcloud(self, roi):
        start_time = time.time()
        if self.latest_pointcloud is None or self.orientation is None:
            rospy.logwarn("Missing point cloud or robot orientation.")
            return [float('nan')] * 3

        width = self.latest_pointcloud.width
        height = self.latest_pointcloud.height

        # Convert once to list for indexing
        points = list(pc2.read_points(self.latest_pointcloud, skip_nans=False, field_names=("x", "y", "z")))

        u_center = (roi[0] + roi[2]) // 2
        v_center = (roi[1] + roi[3]) // 2

        selected_points = []

        for dv in range(-1, 2):  # v-1 to v+1
            for du in range(-1, 2):  # u-1 to u+1
                u = u_center + du
                v = v_center + dv
                if 0 <= u < width and 0 <= v < height:
                    idx = v * width + u
                    if idx < len(points):
                        x, y, z = points[idx]
                        if not any(np.isnan([x, y, z])) and 0.1 < z < 10.0: # Original
                        # if not any(np.isnan([x, y, z])) and 0.18 < z < 1.0: # 0.18 < z < 1.0 model
                            selected_points.append([x, y, z])

        if not selected_points:
            rospy.logwarn("No valid points in 3x3 patch.")
            return [float('nan')] * 3

        avg_point = np.median(selected_points, axis=0)

        # Transform to world frame
        pc_frame = self.latest_pointcloud.header.frame_id
        point_in_world = self.transform_point_to_world(avg_point, pc_frame)

        total_time = time.time() - start_time
        rospy.loginfo("Point cloud processing time: %.4f seconds", total_time)

        # self.publish_local_goal_marker(point_in_world)
        # print("COMPUTED (camera):", avg_point)
        # print("COMPUTED (world):", point_in_world)
        # print("GT:", self.agent_position)

        # if self.agent_position is not None:
        #     print("Error    :  ",
        #           [point_in_world[0] - self.agent_position[0], point_in_world[1] - self.agent_position[1]])

        return point_in_world



if __name__ == '__main__':
    try:
        hrgb2xyz = HumanRGB2XYZ()
        hrgb2xyz.spin()

    except rospy.ROSInterruptException:
        pass

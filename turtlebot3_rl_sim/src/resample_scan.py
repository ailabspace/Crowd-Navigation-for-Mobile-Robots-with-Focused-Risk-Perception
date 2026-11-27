#!/usr/bin/env python3
import rospy
import numpy as np
from sensor_msgs.msg import LaserScan

TARGET_POINTS = 360

pub = None

def resample_scan(scan):
    # Convert to numpy and handle NaN/inf
    ranges = np.array(scan.ranges)
    ranges = np.where(np.isfinite(ranges), ranges, scan.range_max)

    # Generate new index positions
    old_indices = np.arange(len(ranges))
    new_indices = np.linspace(0, len(ranges) - 1, TARGET_POINTS)

    # Linear interpolation to get 360 evenly spaced points
    new_ranges = np.interp(new_indices, old_indices, ranges)

    # Shift scans by 145 indices to match simulation orientation of scans
    new_ranges = shift_scan(new_ranges)

    # Create a new LaserScan message
    new_scan = LaserScan()
    new_scan.header = scan.header
    new_scan.angle_min = scan.angle_min
    new_scan.angle_max = scan.angle_max
    new_scan.angle_increment = (scan.angle_max - scan.angle_min) / TARGET_POINTS
    new_scan.time_increment = scan.time_increment
    new_scan.scan_time = scan.scan_time
    new_scan.range_min = scan.range_min
    new_scan.range_max = scan.range_max
    new_scan.ranges = new_ranges.tolist()

    return new_scan

def shift_scan(scan, shift_index=180):
    return np.concatenate((scan[shift_index:], scan[:shift_index]))

def scan_callback(scan):
    resampled_scan = resample_scan(scan)
    pub.publish(resampled_scan)

def main():
    global pub
    rospy.init_node("scan_360_resampler")
    node_name = rospy.get_name()
    rospy.logwarn("%s node started" % node_name)
    pub = rospy.Publisher("/scan_360", LaserScan, queue_size=10)
    rospy.Subscriber("/scan", LaserScan, scan_callback)
    try:
        rospy.spin()
    except KeyboardInterrupt:
        rospy.loginfo("Shutting down node.")

if __name__ == "__main__":
    main()

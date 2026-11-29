# Crowd Navigation for Mobile Robots with Focused Risk Perception

This repository contains code to replicate my research work titled "**Crowd Navigation for Mobile Robots with Focused Risk Perception**". A Deep Reinforcement Learning-based mobile robot crowd navigation approach.

The initial results of this work have been presented as an oral presentation at the [6th Muslims in ML Workshop](https://openreview.net/group?id=ICML.cc/2026/Workshop/MusIML&referrer=%5BHomepage%5D(%2F)#tab-accept-poster) at [ICML 2026](https://icml.cc/Conferences/2026). The final version of the work has also been accepted for oral presentation at [The 14th International Conference on Robot Intelligence Technology and Applications (ICRITA)](https://icrita.org/). The TurtleBot2 mobile robot platform was used to train and test these algorithms.

[![Watch the video](https://img.youtube.com/vi/tpZ_u8Kq8Q4/maxresdefault.jpg
)](https://youtu.be/tpZ_u8Kq8Q4?si=tDZmMpDp4TLat2Jz)

If you have found this repository useful or have used this repository in any of your scientific work, please consider citing my work using this [BibTeX Citation](#bibtex-citation). A full mobile robot navigation demonstration video has been uploaded to [YouTube](https://www.youtube.com/watch?v=tpZ_u8Kq8Q4).

## Table of contents

* [Installation](#installation)
* [Repository contents](#repository-contents)
* [Pretrained models](#pretrained-models)
* [Getting started (Simulation)](#getting-started-in-simulation)
* [Getting started (Real-world)](#getting-started-in-the-real-world)
* [Hardware and software information](#hardware-and-software-information)
* [BibTeX Citation](#bibtex-citation)
* [Acknowledgments](#acknowledgments)

## Installation

- Firstly, the following packages ([turtlebot3](http://wiki.ros.org/turtlebot3), [turtlebot3_gazebo](http://wiki.ros.org/turtlebot3_gazebo)) and their dependencies should be cloned in your ROS workspace.
- Then, clone this repository and move the contents of turtlebot3_simulations and turtlebot3_description to the installed packages.
- Finally, the ROS workspace should be compiled with `catkin_make` and sourced with `source devel/setup.bash`. The compile process should return no errors if all the dependencies are met. 

## Repository contents

**turtlebot3_rl_sim** - This folder contains files for the robot to run our version of TD3 (with focused risk perception).

**turtlebot3_simulations** - This folder contains the Gazebo simulation launch files, models, and worlds.

## Pretrained models
Download from the [Releases page](https://github.com/ailabspace/Crowd-Navigation-for-Mobile-Robots-with-Focused-Risk-Perception/releases), or:

```bash
cd turtlebot3_rl_sim/src/models/td3/
wget https://github.com/ailabspace/Crowd-Navigation-for-Mobile-Robots-with-Focused-Risk-Perception/releases/download/v1.0/turtlebot2_second_movingobstacle_groundtruth_.tar.xz
tar -xJf turtlebot2_second_movingobstacle_groundtruth_.tar.xz
```

## Getting Started in Simulation

**Start ROSCORE**

1. Run `roscore` in your terminal.

**Launch Gazebo world (OPTION = {12/40} obstacles)**

2.1 For training, Run `roslaunch turtlebot3_gazebo turtlebot2_obstacle_20_noobstacle_smaller_world_obstacles.launch` in your terminal.

2.2 For testing, Run `roslaunch turtlebot3_gazebo turtlebot2_obstacle_OPTION_smaller_obstacle.launch` in your terminal.

**Simulating crowd behavior (OPTION1 = {crossing, random, towards, ahead} OPTION2 = {12/20/40} obstacles)** 

3.1 For training, Run `rosrun turtlebot3_rl_sim simulate_random_20_fast.py` in your terminal.

3.2 For testing, Run `rosrun turtlebot3_rl_sim simulate_OPTION1_OPTION2.py` in your terminal.

**Check config file to load the correct model**

4. Edit the `td3_turtlebot2.yaml` file to reflect the following settings if running K=8 model as in the paper:
```yaml
nepisodes: 3030
nsteps: 1000
stage_name: "turtlebot2_second_movingobstacle_groundtruth_k8_attention" # path: /turtlebot3_rl_sim/models/td3/
```

**Start training with TD3** 

Firstly, we must use the following parameters in the `start_td3_training_turtlebot2_attention.py` script:
```python
resume_epoch = 1500  # e.g., 1500 means it will use the model saved at episode 1500
continue_execution = True # Use the model from resume epoch; use False if training from 0
learning = True # For Training
k_obstacle_count = 8  # K = 8 implementation
log_name = "td3_training_test_random12_small" # log file name
```
Secondly, edit the `turtlebot2_world.yaml` file to reflect the following settings:
```yaml
desired_pose:
    x: -5.0
    y: 0.0
    z: 0.0
starting_pose:
    x: 0.0 # Important, so robot starts at origin x
    y: 0.0 # Important, so robot starts at origin y
    z: 0.0
```
Thirdly, edit the `environment_stage_1_nobonus_turtlebot2_testing_attention_interactivewaypoints.py` script to reflect the following settings:
```python
self.k_obstacle_count = 8  #K = 8 implementation
self.num_obstacles = 40 # 12 - testing, 40 - training (total spawned in Gazebo)
self.active_obstacles = 40 # Follow total spawned in Gazebo world

random_goal=True in def reset()
```

5. Run `roslaunch turtlebot3_rl_sim start_td3_training_turtlebot2_attention.launch` in your terminal.

**Start testing with TD3**

Firstly, we must use the following parameters in the `start_td3_training.py` script:
```python
resume_epoch = 1500  # e.g. 1500 means it will use the model saved at episode 1500
continue_execution = True # Use the model from resume epoch; use False if training from 0
learning = False # For testing
k_obstacle_count = 8  # K = 8 implementation
log_name = "td3_training_test_random12_small" # log file name
```
Secondly, edit the `turtlebot3_world.yaml` file to reflect the following settings:
```yaml
min_scan_range: 0.0 # To get reliable social and ego score readings, depending on evaluation metrics
desired_pose:
    x: -5.0
    y: 0.0
    z: 0.0
starting_pose:
    x: 5.0
    y: 0.0
    z: 0.0
```
Thirdly, edit the `environment_stage_1_nobonus_turtlebot2_testing_attention_interactivewaypoints.py` script to reflect the following settings:
```python
self.k_obstacle_count = 8  #K = 8 implementation
self.num_obstacles = 40 # 12 - testing, 40 - training (total spawned in Gazebo)
self.active_obstacles = 40 # Follow total spawned in Gazebo world

random_goal=True in def reset()
```

6. Run `roslaunch turtlebot3_rl_sim start_td3_training_turtlebot2_attention.launch` in your terminal.

## Getting Started in the Real World

1. Physical deployment requires the TurtleBot2 itself and a remote PC to run.

2. On the TurtleBot2:

**Start ROSCORE**
- Run `roscore`

**Start RPLIDAR sensor**
- Run `roslaunch rplidar_ros rplidar_a2m8.launch` in your terminal. Check the rplidarNode/serial_port: /dev/ttyUSB<0/1>, it may change upon robot restart

**Start Turtlebot2 bringup**
- Run `roslaunch turtlebot_bringup minimal.launch base:=kobuki serialport:=/dev/ttyUSB<0/1>` in your terminal.
- Run `roslaunch turtlebot_bringup 3dsensor.launch` in your terminal.

3. On the remote PC:

**Start human detection using YOLOv3. Set the detection list in its config to detect humans only.**
- Run `roslaunch darknet_ros yolo_v3.launch` in your terminal.

**Start the depth registration module to get point cloud data from RGB-D**
- Run `roslaunch turtlebot3_rl_sim depth_registered_astra_registered.launch` in your terminal.

**Start the human RGB to XYZ converter**
- Run `rosrun turtlebot3_rl_sim humanrgb2xyz.py` in your terminal.

**Start the human tracker based on pedsim**
- Run `rosrun turtlebot3_rl_sim obstacle_cp_tracker_pedsim.py` in your terminal.

**Start the scan resampler to match the real scan to the sim**
- Run `rosrun turtlebot3_rl_sim resample_scan.py` in your terminal.

**Run the RL script to deploy the robot's trained model**
- Run `roslaunch turtlebot3_rl_sim start_td3_training_turtlebot2_physical.py` in your terminal.
  
## Hardware and Software Information

**Software**

- OS: Ubuntu 20.04
- ROS version: Noetic
- Python version: 3.8.13
- Gazebo version: 11.15.1
- CUDA version: 12.1
- CuDNN version: 9.1.0

**Computer Specifications**

- CPU: Intel i7 9700
- GPU: Nvidia RTX 2070

**Mobile Robot Platform**

- [TurtleBot2 Kobuki]([https://emanual.robotis.com/docs/en/platform/turtlebot3/overview/](https://www.turtlebot.com/turtlebot2/)). Since this is an older platform, please refer to our lab's [repository](https://github.com/ailabspace/turtlebot2-noetic) for how to set it up for ROS Noetic!

## BibTeX Citation

If you have used this repository in any of your scientific work, please consider citing my work (Accepted at MusIML@ICML2026, ICRITA2026):

CONFERENCE PAPER
```
To be updated
```

WORKSHOP PAPER:
```
@inproceedings{anas2026crowd,
  title={Crowd Navigation for Mobile Robots with Focused Risk Perception},
  author={Anas, Hafiq and Malik, Owais Ahmed and Ong, Wee Hong},
  booktitle={The 6th Muslims in ML (MusIML) Workshop at ICML 2026}
}
```

## Acknowledgments

* Thank you [Robolab@UBD](https://ailab.space/) for lending the Turtlebot robot platform and lab facilities.


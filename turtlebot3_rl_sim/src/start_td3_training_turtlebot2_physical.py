#!/usr/bin/env python

"""
Based on:
https://github.com/dranaju/project
"""
import td3_attention
import rospy
import numpy as np
import rospkg
import utils
import time
import json
from environment_stage_1_nobonus_original_turtlebot2_testing_physical import Env  # <-- used in latest work

# from environment_stage_1_original import Env  # For thesis

# Importing the library
import psutil
import timeit

if __name__ == '__main__':
    rospy.init_node('td3_training', anonymous=True)

    # Init environment
    max_step = rospy.get_param("/turtlebot3/nsteps")
    env = Env(action_dim=2, max_step=max_step)
    stage_name = rospy.get_param("/turtlebot3/stage_name")

    # Set the logging system
    rospack = rospkg.RosPack()
    pkg_path = rospack.get_path('turtlebot3_rl_sim')
    result_outdir = pkg_path + '/src/results/td3' + '/' + stage_name
    model_outdir = pkg_path + '/src/models/td3' + '/' + stage_name
    model_param_path = model_outdir + '/td3_model_param_ep'

    # Remove log file if exist
    # utils.remove_logfile_if_exist(result_outdir, "td3_training")

    continue_execution = True
    learning = False
    k_obstacle_count = 8

    # PARAMETER LIST
    nepisodes = rospy.get_param("/turtlebot3/nepisodes")
    nsteps = rospy.get_param("/turtlebot3/nsteps")
    actor_learning_rate = rospy.get_param("/turtlebot3/actor_alpha")
    critic_learning_rate = rospy.get_param("/turtlebot3/critic_alpha")
    discount_factor = rospy.get_param("/turtlebot3/gamma")
    softupdate_coefficient = rospy.get_param("/turtlebot3/tau")
    batch_size = 128
    memory_size = 1000000
    network_inputs = 365 + 0 + (4 * k_obstacle_count - 4)  # State dimension, 0/1 - if intermediate CP is used
    hidden_layers = 256  # Hidden dimension
    network_outputs = 2  # Action dimension
    action_v_max = 0.65  # 0.22  # m/s
    action_w_max = 3.14 #0.3925 # 2.0  # rad/s
    resume_epoch = 0
    noise_std = 0.2
    noise_clip = 0.5
    policy_update = 2
    exploration_step = 0

    if not continue_execution:
        # Each time we take a sample and update our weights it is called a mini-batch.
        # Each time we run through the entire dataset, it's called an epoch.

        td3_trainer = td3_attention.Agent(network_inputs, network_outputs, hidden_layers, actor_learning_rate,
                                critic_learning_rate, batch_size, memory_size, discount_factor,
                                softupdate_coefficient, action_v_max, action_w_max, noise_std, noise_clip,
                                policy_update, k_obstacle_count)

    else:
        resume_epoch = 3000
        resume_model_path = model_param_path + str(resume_epoch)
        model_path = resume_model_path + '.pth'

        td3_trainer = td3_attention.Agent(network_inputs, network_outputs, hidden_layers, actor_learning_rate,
                                critic_learning_rate, batch_size, memory_size, discount_factor,
                                softupdate_coefficient, action_v_max, action_w_max, noise_std, noise_clip,
                                policy_update, k_obstacle_count)
        #td3_trainer.load_models(actor_path, critic1_path, critic2_path)
        td3_trainer.load_model(model_path)

        exploration_step = td3_trainer.exploration_step

    step_counter = 0
    time_lapse = 0
    for ep in range(resume_epoch, nepisodes):
        rospy.logwarn("EPISODE: " + str(ep + 1))
        cumulated_reward = 0
        cumulated_actor_loss = 0
        cumulated_critic1_loss = 0
        cumulated_critic2_loss = 0
        cumulated_target_q = 0
        cumulated_expected_q = 0
        cumulated_lin_v = 0
        cumulated_ang_v = 0
        social_safety_score = 0
        ego_safety_score = 0
        cumulated_sway_index = 0

        # observation = env.reset()
        print("START OBSERVATION")
        observation = ([1.0] * 359) + [0.0, 1.6] + ([0.0, 0.0, 0.0, 0.0] * k_obstacle_count)
        print(len(observation))
        print("END OBSERVATION")
        time.sleep(0.1)  # Give time for RL to reset the agent's position
        start_time = time.time()
        env.done = False
        state = observation

        for step in range(nsteps):
            #_test_start_time = time.time()
            rospy.logwarn("EPISODE: " + str(ep + 1) + " | STEP: " + str(step + 1) + " Turtlebot2")
            step_counter += 1
            exploration_step += 1
            state = np.float32(state)
            if learning:
                action = td3_trainer.act(state, step, add_noise=True)
            else:
                action = td3_trainer.act(state, step, add_noise=False)
            _action = action.flatten().tolist()
            # print("AAA:", _action)
            _test_start_time = time.time()
            observation, reward, done = env.step(_action, step + 1, mode="continuous")
            _test_end_time = time.time() - _test_start_time
            print("# ACTUAL TIME STEP TIME: ", _test_end_time)
            if _test_end_time < 0.05:
                time.sleep(0.05 - _test_end_time)
                _test_end_time += 0.05 - _test_end_time
            print("# FIXED TIME STEP TIME: ", _test_end_time)
            success_episode, failure_episode = env.get_episode_status()
            cumulated_reward += reward

            # logging purpose
            cumulated_lin_v += _action[0]
            cumulated_ang_v += _action[1]
            cumulated_sway_index += env.get_sway_index()

            next_state = observation
            next_state = np.float32(next_state)

            # Learning
            if learning:
                td3_trainer.memory.add(state, action, reward, next_state, done)
                if len(td3_trainer.memory) > batch_size:
                    target_q, expected_q, actor_loss, critic1_loss, critic2_loss = td3_trainer.learn(step)
                    # Logging purpose
                    average_target_q = utils.average_list(utils.flatten_list(target_q))
                    average_expected_q = utils.average_list(utils.flatten_list(expected_q))

                    cumulated_actor_loss += actor_loss
                    cumulated_critic1_loss += critic1_loss
                    cumulated_critic2_loss += critic2_loss
                else:
                    average_target_q = 0.0
                    average_expected_q = 0.0
            if not done:
                # rospy.logwarn("NOT DONE")
                state = next_state
                #print("TIME STEP TIME: ", time.time() - _test_start_time)

            if done:
                #print("TIME STEP TIME: ", time.time() - _test_start_time)
                if step > 0:
                    average_actor_loss = cumulated_actor_loss / step
                    average_critic1_loss = cumulated_critic1_loss / step
                    average_critic2_loss = cumulated_critic2_loss / step
                else:
                    average_target_q = 0.0
                    average_expected_q = 0.0
                    average_actor_loss = 0.0
                    average_critic1_loss = 0.0
                    average_critic2_loss = 0.0
                time_lapse = time.time() - start_time
                social_safety_score = env.get_social_safety_violation_status(step + 1)
                ego_safety_score = env.get_ego_safety_violation_status(step + 1)
                collision_count = env.get_collisions_status()
                sway_index_score = round(cumulated_sway_index / float(step + 1), 3)
                avg_lin_vel = round(cumulated_lin_v / float(step + 1), 3)
                avg_ang_vel = round(cumulated_ang_v / float(step + 1), 3)
                # Debugging purposes
                if (step + 1) <= 2:
                    env.shutdown()
                    # raw_input("Press Enter to continue...")
                if (ep + 1) % 100 == 0 and learning:
                    # save model weights and monitoring data every 100 epochs.
                    #td3_trainer.save_actor_model(model_outdir, "td3_actor_model_ep" + str(ep + 1) + '.pt')
                    #td3_trainer.save_critic1_model(model_outdir, "td3_critic1_model_ep" + str(ep + 1) + '.pt')
                    #td3_trainer.save_critic2_model(model_outdir, "td3_critic2_model_ep" + str(ep + 1) + '.pt')

                    td3_trainer.save_model(exploration_step, td3_trainer.memory, model_outdir + "/" + f"td3_model_param_ep{ep + 1}.pth")
                
                    # Save simulation parameters, including cumulative reward and training time
                    parameter_keys = ['nepisodes', 'nsteps', 'explorationStep', 'minibatch_size',
                                    'actor_learning_rate', 'critic_learning_rate', 'discountFactor', 'memorySize', 'network_inputs',
                                    'network_outputs', 'hidden_layers', 'current_epoch', 'cumulative_reward', 'elapsed_time',
                                    'average_target_q', 'average_expected_q', 'average_actor_loss',
                                    'average_critic1_loss', 'average_critic2_loss']
                    parameter_values = [nepisodes, nsteps, exploration_step, batch_size,
                                        actor_learning_rate, critic_learning_rate, discount_factor, memory_size, network_inputs,
                                        network_outputs, hidden_layers, ep + 1, cumulated_reward, 
                                        time.time() - start_time, average_target_q, average_expected_q, average_actor_loss,
                                        average_critic1_loss, average_critic2_loss]

                    parameter_dictionary = dict(zip(parameter_keys, parameter_values))

                    # Save to file
                    with open(model_outdir + "/" + f"td3_model_param_ep{ep + 1}.json", 'w') as outfile:
                        json.dump(parameter_dictionary, outfile)
                
                rospy.logwarn("DONE")
                if learning:
                    data = [ep + 1, success_episode, failure_episode, cumulated_reward, step + 1, social_safety_score, ego_safety_score, collision_count]
                else:
                    # data = [ep + 1, success_episode, failure_episode, cumulated_reward, step + 1, ego_safety_score,
                    #         social_safety_score, sway_index_score, time_lapse]
                    data = [ep + 1, success_episode, failure_episode, cumulated_reward, step + 1, ego_safety_score,
                            social_safety_score, collision_count]
                utils.record_data(data, result_outdir, learning, "td3_training_test_PHYSICALTEST")
                print("EPISODE REWARD: ", cumulated_reward)
                print("EPISODE STEP: ", step + 1)
                print("EPISODE SUCCESS: ", success_episode)
                print("EPISODE FAILURE: ", failure_episode)
                break

        #env.reset() # WRONG, dont uncomment
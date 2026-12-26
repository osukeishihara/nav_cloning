#!/usr/bin/env python3
from __future__ import print_function

import numpy as np
import torch
import roslib
roslib.load_manifest('nav_cloning')
import rospy
from training_sync import TrainingSync
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
# from nav_cloning_with_direction_net_branch import *
from nav_cloning_with_direction_net_branch_fast import deep_learning, prepare_image
from geometry_msgs.msg import Twist
import math
import threading
from std_msgs.msg import Int8
from std_srvs.srv import Trigger
from nav_msgs.msg import Path
from std_msgs.msg import Int8MultiArray
#from waypoint_nav.msg import cmd_dir_intersection
from scenario_navigation_msgs.msg import cmd_dir_intersection
from geometry_msgs.msg import PoseWithCovarianceStamped
from std_srvs.srv import Empty
from std_srvs.srv import SetBool, SetBoolResponse
import csv
import os
import time
import copy
import sys
import tf


FORWARD_SPEED = 0.2


class nav_cloning_node:
    def __init__(self):
        rospy.init_node('nav_cloning_node', anonymous=True)
        self.mode = rospy.get_param("/nav_cloning_node/mode", "selected_training")
        self.action_num = 1
        # ~weight_mode: True なら左右の複製(7倍)をやめ、|角速度|に応じた重みを損失に掛ける（初期値 False = 従来どおり）
        self.weight_mode = rospy.get_param("~weight_mode", False)
        self.dl = deep_learning(n_action = self.action_num, weight_mode = self.weight_mode)
        if self.weight_mode:
            rospy.loginfo("nav_cloning: weight_mode ON (loss weight = min(1 + 15*|omega|, 7), no 7x padding)")
        self.bridge = CvBridge()
        self.training_sync = TrainingSync()
        self.lock = threading.RLock()
        self.timeout = 0.5
        self.vel_time = None
        self.pose_time = None
        self.pose_frame = ''
        self.min_distance = math.inf
        self.output_active = False
        self.last_output = None
        self.closed = False
        self.episode = 0
        self.vel = Twist()
        self.path_pose = Path()
        self.cv_image = np.empty(0, dtype=np.uint8)
        self.cv_left_image = np.empty(0, dtype=np.uint8)
        self.cv_right_image = np.empty(0, dtype=np.uint8)
        model_path = rospy.get_param("~test_model", "")
        self.learning = not model_path
        if model_path:
            checkpoint = torch.load(model_path, map_location=self.dl.device, weights_only=True)
            self.dl.net.load_state_dict(checkpoint["model_state_dict"])
            self.dl.net.eval()
            rospy.loginfo("Loaded %s. Test drive paused.", model_path)
        self.test_enabled = False
        self.image_time = self.direction_time = None
        self.mode_changed = time.monotonic()
        self.select_dl = False
        self.loop_count_flag = False
        self.start_time = time.strftime("%Y%m%d_%H:%M:%S")
        self.place = 'cit3f'
        self.path = roslib.packages.get_pkg_dir('nav_cloning') + '/data/result_with_dir_'+str(self.mode)+'/'
        self.save_path = roslib.packages.get_pkg_dir('nav_cloning') + '/data/model_with_dir_'+str(self.mode)+'/cit3f/branch/6/'
        self.save_image_path = roslib.packages.get_pkg_dir('nav_cloning') + '/data/dataset_with_dir_' + str(self.mode) + '/' + str(self.place) + '/6/' + str(self.start_time) + '/image/'
        self.save_dir_path = roslib.packages.get_pkg_dir('nav_cloning') + '/data/dataset_with_dir_' + str(self.mode) + '/' + str(self.place) + '/6/' + str(self.start_time) + '/dir/'
        self.save_vel_path = roslib.packages.get_pkg_dir('nav_cloning') + '/data/dataset_with_dir_' + str(self.mode) + '/' + str(self.place) + '/6/' + str(self.start_time) + '/vel/'

        self.previous_reset_time = 0
        self.pos_x = math.nan
        self.pos_y = math.nan
        self.pos_the = math.nan
        self.cmd_dir_data = [0, 0, 0]
        self.episode_num = 10000
        self.train_flag = False
        print(self.episode_num)
        self.start_time_s = rospy.get_time()
        os.makedirs(self.path + self.start_time)

        with open(self.path + self.start_time + '/' +  'training.csv', 'w') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['step', 'mode', 'loss', 'angle_error(rad)', 'distance(m)','x(m)','y(m)', 'the(rad)', 'direction'])
        self.image_sub = rospy.Subscriber("/camera_center/image_raw", Image, self.callback)
        if not model_path:
            self.image_left_sub = rospy.Subscriber("/camera_left/image_raw", Image, self.callback_left_camera)
            self.image_right_sub = rospy.Subscriber("/camera_right/image_raw", Image, self.callback_right_camera)
            self.vel_sub = rospy.Subscriber("/cmd_vel", Twist, self.callback_vel, queue_size=1)
        self.action_pub = rospy.Publisher("action", Int8, queue_size=1)
        self.nav_pub = rospy.Publisher('/icart_mini/cmd_vel', Twist, queue_size=1)
        if not model_path:
            self.srv = rospy.Service('/training', SetBool, self.callback_dl_training)
        self.test_srv = rospy.Service("/test_drive", SetBool, self.callback_test_drive)
        if not model_path:
            self.loop_count_srv = rospy.Service('loop_count',SetBool,self.loop_count_callback)
            self.mode_save_srv = rospy.Service('/model_save', Trigger, self.callback_model_save)
            self.pose_sub = rospy.Subscriber("/mcl_pose", PoseWithCovarianceStamped, self.callback_pose, queue_size=1)
            self.path_sub = rospy.Subscriber("/move_base/NavfnROS/plan", Path, self.callback_path)
        self.cmd_dir_sub = rospy.Subscriber("/cmd_dir_intersection", cmd_dir_intersection, self.callback_cmd,queue_size=1)
        self.watchdog = rospy.Timer(rospy.Duration(0.05), self.check_timeout)
        rospy.on_shutdown(self.shutdown)

    def callback(self, data):
        try:
            image = self.bridge.imgmsg_to_cv2(data, "bgr8")
            with self.lock:
                self.cv_image = image
                self.image_time = time.monotonic()
                if self.learning:
                    self.training_sync.add("center", data.header.stamp, image)
        except CvBridgeError as e:
            print(e)

    def callback_left_camera(self, data):
        try:
            image = self.bridge.imgmsg_to_cv2(data, "bgr8")
            self.cv_left_image = image
            self.training_sync.add("left", data.header.stamp, image)
        except CvBridgeError as e:
            print(e)

    def callback_right_camera(self, data):
        try:
            image = self.bridge.imgmsg_to_cv2(data, "bgr8")
            self.cv_right_image = image
            self.training_sync.add("right", data.header.stamp, image)
        except CvBridgeError as e:
            print(e)

    def update_distance(self):
        path = self.path_pose
        if not self.pose_frame or self.pose_frame != path.header.frame_id.lstrip('/'):
            self.min_distance = math.inf
        else:
            self.min_distance = min(
                (math.hypot(self.pos_x - pt.pose.position.x, self.pos_y - pt.pose.position.y)
                 for pt in path.poses), default=math.inf)
        if not math.isfinite(self.min_distance) or self.min_distance >= 0.145:
            self.select_dl = False

    def callback_path(self, data):
        with self.lock:
            self.path_pose = data
            self.update_distance()

    def callback_pose(self, data):
        pos = data.pose.pose.position
        rot = data.pose.pose.orientation
        with self.lock:
            self.pos_x, self.pos_y = pos.x, pos.y
            self.pos_the = tf.transformations.euler_from_quaternion((rot.x, rot.y, rot.z, rot.w))[2]
            self.pose_time = time.monotonic()
            self.pose_frame = data.header.frame_id.lstrip('/')
            self.update_distance()

    def callback_cmd(self, data):
        with self.lock:
            self.cmd_dir_data = tuple(data.cmd_dir)
            self.direction_time = time.monotonic()

    def callback_vel(self, data):
        stamp = rospy.Time.now()
        with self.lock:
            self.vel = data
            self.vel_time = time.monotonic()
            if self.learning:
                self.training_sync.add("velocity", stamp, (data.linear.x, data.angular.z))
            # Never delay a stop or in-place rotation behind a training step.
            if self.learning and self.output_active and data.linear.x <= 0 and not self.closed:
                self.publish_command(None, None, None)

    def stop_output(self):
        if self.output_active:
            self.nav_pub.publish(Twist())
            self.output_active = False
        self.select_dl = False

    def test_input_error(self, now):
        if self.direction_time is None or now - self.direction_time >= 2.0:
            return "Missing or stale /cmd_dir_intersection"
        if self.cmd_dir_data not in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            return "Stop or invalid /cmd_dir_intersection: %s" % (self.cmd_dir_data,)
        if self.image_time is None or now - self.image_time >= self.timeout:
            return "Missing or stale /camera_center/image_raw"
        if self.cv_image.shape not in ((48, 64, 3), (480, 640, 3)):
            return "Expected 64x48 or 640x480 BGR on /camera_center/image_raw"
        return ""

    def test_ready(self, now):
        if not self.test_enabled or self.closed:
            return False
        error = self.test_input_error(now)
        if error:
            self.test_enabled = False
            rospy.logwarn("Test drive disabled: %s. Re-enable with /test_drive.", error)
            return False
        return True

    def check_timeout(self, event):
        with self.lock:
            now = time.monotonic()
            if ((self.learning and (self.vel_time is None or now - self.vel_time >= self.timeout))
                    or (not self.learning and not self.test_ready(now))
                    or (self.output_active and now - self.last_output >= self.timeout)):
                self.stop_output()

    def shutdown(self):
        with self.lock:
            self.closed = True
            self.stop_output()

    def publish_command(self, prediction, direction, started):
        with self.lock:
            now = time.monotonic()
            if started is not None and started < self.mode_changed:
                return
            if not self.learning:
                if (not self.test_ready(now) or started is None or now - started >= self.timeout
                        or direction != self.cmd_dir_data or prediction is None
                        or not math.isfinite(prediction)):
                    self.stop_output()
                    return
                cmd = Twist()
                cmd.linear.x = FORWARD_SPEED
                cmd.angular.z = max(-0.4, min(0.4, prediction))
                self.nav_pub.publish(cmd)
                self.last_output = now
                self.output_active = True
                return
            if self.closed or self.vel_time is None or now - self.vel_time >= self.timeout:
                self.stop_output()
                return
            cmd = copy.deepcopy(self.vel)
            valid = (prediction is not None and math.isfinite(prediction)
                     and now - started < self.timeout and direction == self.cmd_dir_data
                     and self.pose_time is not None and now - self.pose_time < self.timeout
                     and math.isfinite(self.min_distance) and cmd.linear.x > 0)
            if self.learning:
                valid = (valid and direction == (1, 0, 0)
                         and abs(prediction - cmd.angular.z) <= 0.4)
            if not valid or self.min_distance >= 0.145:
                self.select_dl = False
            elif self.min_distance <= 0.1:
                self.select_dl = True
            if self.select_dl:
                cmd.angular.z = max(-0.4, min(0.4, prediction))
            if cmd.linear.x > 0:
                cmd.linear.x = FORWARD_SPEED
            self.nav_pub.publish(cmd)
            self.last_output = now
            self.output_active = True

    def callback_dl_training(self, data):
        resp = SetBoolResponse()
        with self.lock:
            if self.learning != data.data:
                self.stop_output()
                self.mode_changed = time.monotonic()
                self.learning = data.data
                self.test_enabled = False
                self.vel_time = None
                if not self.learning:
                    rospy.loginfo("Test paused. Start with rosservice call /test_drive true")
        resp.message = "Training: " + str(self.learning)
        resp.success = True
        return resp

    def callback_test_drive(self, data):
        with self.lock:
            if self.learning or self.closed:
                return SetBoolResponse(False, "Switch to test mode first")
            self.mode_changed = time.monotonic()
            if data.data:
                error = self.test_input_error(self.mode_changed)
                if error:
                    self.test_enabled = False
                    self.stop_output()
                    return SetBoolResponse(False, error)
            self.test_enabled = data.data
            if not self.test_enabled:
                self.stop_output()
            return SetBoolResponse(True, "Test drive enabled: " + str(self.test_enabled))

    def loop_count_callback(self,data):
        resp = SetBoolResponse()
        self.loop_count_flag = data.data
        resp.message = "count flag"
        resp.success= True
        return resp

    def callback_model_save(self, data):
        model_res = SetBoolResponse()
        self.dl.save(self.save_path)
        model_res.message ="model_save"
        model_res.success = True
        return model_res

    def loop(self):
        started = time.monotonic()
        with self.lock:
            learning = self.learning
            image = self.cv_image
            left_image = self.cv_left_image
            right_image = self.cv_right_image
            if not learning and not self.test_ready(started):
                self.stop_output()
                return
            if learning and (self.vel_time is None or started - self.vel_time >= self.timeout):
                self.stop_output()
                rospy.logwarn_throttle(3, "Waiting for fresh /cmd_vel")
                return
            teacher = self.vel
            teacher_fresh = self.vel_time is not None and started - self.vel_time < self.timeout
            direction = tuple(self.cmd_dir_data)
            distance = self.min_distance
            x, y, yaw = self.pos_x, self.pos_y, self.pos_the
        waiting = []
        for camera, frame in (("center", image), ("left", left_image),
                              ("right", right_image)):
            if learning and frame.shape not in ((48, 64, 3), (480, 640, 3)):
                status = str(frame.shape) if frame.size else "no image"
                waiting.append("/camera_%s/image_raw (%s, expected 64x48 or 640x480 BGR)" % (camera, status))
        if not any(direction):
            waiting.append("/cmd_dir_intersection (no direction)")
        if waiting:
            with self.lock:
                self.stop_output()
            rospy.logwarn_throttle(3, "Waiting for inputs: " + ", ".join(waiting))
            return
        if learning and teacher.linear.x <= 0:
            # Initial alignment and recovery are navigation commands, not training samples.
            with self.lock:
                if self.learning and self.vel is teacher:
                    self.publish_command(None, None, None)
            return
        if learning:
            sample = self.training_sync.take()
            if sample is None:
                self.publish_command(None, direction, started)
                rospy.logwarn_throttle(3, "Waiting for synchronized cameras and teacher velocity")
                return
            image, left_image, right_image, (teacher_speed, teacher_angle), stamp = sample
            age = (rospy.Time.now() - stamp).to_sec()
            if (teacher_speed <= 0 or not 0 <= age < self.timeout
                    or any(frame.shape not in ((48, 64, 3), (480, 640, 3))
                           for frame in (image, left_image, right_image))):
                self.publish_command(None, direction, started)
                return
        img = prepare_image(image)
        prediction = None
        if learning:
            target_action = teacher_angle
            loss = angle_error = 0.0

            if self.mode == "selected_training":
                action = self.dl.act(img, direction)
                angle_error = abs(action - target_action)
                loss = 0

                if self.dl.first_flag or angle_error > 0.05:
                    loss = self.dl.learn_sample(img, direction, target_action)
                    action = self.dl.act(img, direction)
                    action = max(min(action * 1.5, 0.4), -0.4)

                    if abs(target_action) < 0.1:
                        self.dl.learn_sample(prepare_image(left_image), direction, target_action - 0.2)
                        self.dl.learn_sample(prepare_image(right_image), direction, target_action + 0.2)

                else:
                    loss = self.dl.trains(2)
                    print("Online Training")

                if self.loop_count_flag:
                    print("loop count")
                    with self.lock:
                        self.stop_output()
                    self.learning = False
                    self.dl.save(self.save_path)
                    x_cat, c_cat, t_cat = self.dl.call_dataset()
                    self.dl.save_tensor(x_cat, self.save_image_path, '/image.pt')
                    self.dl.save_tensor(c_cat, self.save_dir_path, '/dir.pt')
                    self.dl.save_tensor(t_cat, self.save_vel_path, '/vel.pt')
                    self.loop_count_flag = False
                    return
                if angle_error <= 0.4:
                    prediction = action

            # end mode
            print(str(self.episode) + ", training, loss: " + str(loss) + ", angle_error: " + str(angle_error) + ", distance: " + str(distance) + ", direction: " + str(direction))
            self.episode += 1
            line = [str(self.episode), "training", str(loss), str(angle_error), str(distance), str(x), str(y), str(yaw), str(direction)]
            with open(self.path + self.start_time + '/' + 'training.csv', 'a') as f:
                writer = csv.writer(f, lineterminator='\n')
                writer.writerow(line)


        else:
            #print('\033[32m'+'test_mode'+'\033[0m')
            try:
                target_action = self.dl.act(img, direction)
            except Exception as error:
                self.publish_command(None, direction, started)
                rospy.logerr_throttle(3, "Test inference failed: %s" % error)
                return
            prediction = target_action
            print(str(self.episode) + ", test, angular:" + str(target_action) + ", distance: " + str(distance) + ", direction: " + str(direction))

            self.episode += 1
            angle_error = abs(teacher.angular.z - target_action) if teacher_fresh else math.nan
            line = [str(self.episode), "test", "0", str(angle_error), str(distance), str(x), str(y), str(yaw), str(direction)]
            with open(self.path + self.start_time + '/' + 'training.csv', 'a') as f:
                writer = csv.writer(f, lineterminator='\n')
                writer.writerow(line)
        self.publish_command(prediction, direction, started)

if __name__ == '__main__':
    rg = nav_cloning_node()
    DURATION = 0.2
    r = rospy.Rate(1 / DURATION)
    while not rospy.is_shutdown():
        rg.loop()
        r.sleep()

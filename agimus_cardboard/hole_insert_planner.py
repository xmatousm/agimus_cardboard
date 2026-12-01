import argparse
import numpy as np
import rclpy
from agimus_controller_mod_ros import node_utils as utils
from std_srvs.srv import SetBool
from std_msgs.msg import Bool

from .hole_planner_base import HolePlannerBase

from agimus_controller_mod.trajectories.shake_insert import ShakeInsert
from agimus_controller_mod_msgs.action import TrajectoryAction

import \
    agimus_controller_mod_ros.trajectory_builders.shake_insert as shake_builder


class HoleInsertPlanner(HolePlannerBase):
    """
    mode:  'full' - full demo, grabbing parts and inserting into cardboard
           'holes' - navigation to holes with opened gripper to check accuracy
           'parts' - parts are grabbed from holder and moved away, no cardboard
    """

    def __init__(self, robot_name: str, mode: str = 'full'):
        super().__init__("hole_insert_planner", robot_name,
                         ['hole', 'holder_part'])

        self.mode = mode
        self.srv_gripper = utils.service_client(
            self, SetBool, f"{robot_name}/schunk_gripper/activate")
        self.area_color['hole_wait'] = (1.0, 0.0, 0.0)
        self.area_color['hole_process'] = (0.0, 1.0, 1.0)
        self.area_color['part_wait'] = (1.0, 0.5, 0.0)
        self.area_color['part_process'] = (0.0, 0.0, 1.0)
        self.area_color['finished'] = (0.5, 0.5, 0.5)

        self.check_grab = self.params.check_grab
        self.dump_area = None
        self.gripper_future = None
        self.gripper_state = False

        # gripper test, finish in open state
        self.gripper(True)
        self.gripper(False)

        assert self.mode in ('full', 'parts', 'holes')

        self.get_logger().info(f"Mode: {self.mode}")
        self.seg_shake = ShakeInsert(self.ee_frame_name)
        self.seg_shake.weights = self.goal_param['normal'].weights

        self._pose_request_publisher = self.create_publisher(
            Bool, 'pose_request', 1)

        self.pose_requested = False
        self.request_holes['holder_part'] = self.request_pose

    def request_pose(self) -> None:
        self.get_logger().info("Requesting pose.")
        message = Bool()
        message.data = True
        self._pose_request_publisher.publish(message)
        self.pose_requested = True

    def gripper(self, state: bool, wait=True):
        if self.gripper_state == state:
            return

        self.gripper_wait()

        self.gripper_state = state

        request = SetBool.Request()
        request.data = state
        self.srv_gripper.wait_for_service()
        self.gripper_future = self.srv_gripper.call_async(request)
        if wait:
            self.gripper_wait()

    def gripper_wait(self):
        if self.gripper_future is not None:
            rclpy.spin_until_future_complete(self, self.gripper_future)
            self.gripper_future = None

    def one_shake(self, p, angle: float, dz: float, amount: float,
                  duration: float):
        goal = TrajectoryAction.Goal()
        g = goal.goal

        self.seg_shake.shake_amount = amount
        self.seg_shake.x_from = p
        self.seg_shake.x_to = p
        self.seg_shake.delta_z = dz
        self.seg_shake.duration = duration

        shake_builder.ShakeInsert().to_goal(self.seg_shake, g)

        g.rot_rpy = [0.0, 3.1415, angle]  # TODO move into to_goal
        return goal

    def process_one(self):

        dz_up = self.params.delta_z

        # close the gripper
        if not self.mode == 'holes':
            self.gripper(True, wait=False)

        # take one part
        self.publish_working_area('part_wait')
        if self.mode == 'holes':
            part_sel = self.read_select_hole('holder_part')
        else:
            part_sel = self.read_select_hole('holder_part', filled=True)

        pu, angle = part_sel.u, part_sel.angle
        self.publish_working_area('part_process')

        self.get_logger().info(
            f"Processing part {part_sel.hole_id} ({int(angle / np.pi * 180)} deg)")

        # move above the part
        self.send_one_point(pu, angle, 'normal', "part up", dz=dz_up)

        # cardboard is visible now, clean holes, so the actual data will be used next
        self.clean_holes('hole')

        # finish closing the gripper, increase weights, then move down, shake, and grab
        if not self.mode == 'holes':
            self.gripper_wait()
        self.send_one_point(pu, angle, 'prepare', "part up+", dz=dz_up)

        self.send_one_point(pu, angle, 'pre_hole', "part down",
                            dz=-self.params.dz_part)
        # same again to wait a little (there should be nonzero duration here)
        x = self.send_one_point(pu, angle, 'pre_hole', "part down wait",
                                dz=-self.params.dz_part)

        if self.params.shake_part != 0.0:
            if x > self.params.shake_part_threshold:
                self.get_logger().info(f'Shaking {x} > {self.params.shake_part_threshold}')
                g = self.one_shake(
                    pu, angle,
                    dz=-self.params.dz_part - self.params.push_part,
                    amount=self.params.shake_part,
                    duration=self.params.shake_duration_part)
                self.send_point(g, "part shake")
            else:
                self.get_logger().info('Shake not needed')

        self.send_one_point(pu, angle, 'hole', "part push",
                            dz=-self.params.dz_part - self.params.push_part)

        if not self.mode == 'holes':
            self.gripper(False)

        # move up then decrease weights
        self.send_one_point(pu, angle, 'hole', "part up+", dz=dz_up)
        self.send_one_point(pu, angle, 'normal', "part up", dz=dz_up)

        # if only parts grabbing is demonstrated, move amd throw out the part
        if self.mode == 'parts':
            if self.dump_area is None:
                pu[1] -= 0.4  # TODO
                self.dump_area = pu.copy()

            self.clean_holes('holder_part')
            self.send_one_point(
                self.dump_area, angle, 'normal', "part away", dz=dz_up)
            self.gripper(True, wait=False)
            self.publish_working_area('finished')
            self.get_logger().info("Done")
            return

        # take one hole
        self.publish_working_area('hole_wait')
        hole_sel = self.read_select_hole('hole', filled=False)
        self.publish_working_area('hole_process')

        p, angle_h = hole_sel.u, hole_sel.angle
        self.get_logger().info(f"Processing hole {angle_h}")

        # point in between; when we have angles with different signs, always
        # go through zero and not 2*pi
        p_half = (p + pu) / 2
        angle_half = (angle_h + angle) / 2
        self.send_one_point(p_half, angle_half, 'normal', 'half', dz=dz_up)

        # parts are visible, refresh for a check
        self.clean_holes('holder_part')

        # take hole again
        self.clean_holes('hole')
        self.publish_working_area('hole_wait')
        hole_sel = self.read_select_hole('hole', hole_id=hole_sel.hole_id)
        p, angle_h = hole_sel.u, hole_sel.angle

        # move above the hole beginning
        self.send_one_point(p, angle_h, 'normal', "up-", dz=dz_up)

        if self.mode == 'holes' or not self.check_grab:
            part_sel.filled = False
        else:
            # check if the part is not there (and clean parts for the next run)
            self.publish_working_area('part_wait')
            part_sel = self.read_select_hole('holder_part',
                                             hole_id=part_sel.hole_id)

        self.publish_working_area('hole_process')

        if part_sel.filled:
            self.get_logger().error(f"Grab failed, part: {part_sel.hole_id}")
        else:
            # increase weights, move down, shake a bit
            self.send_one_point(p, angle_h, 'prepare', "up+", dz=dz_up)
            self.send_one_point(p, angle_h, 'prepare', "mid+", dz=dz_up / 2)

            x = self.send_one_point(p, angle_h, 'pre_hole', "dn",
                                    dz=-self.params.dz_hole)

            self.send_one_point(p, angle_h, 'hole', "dn",
                                dz=-self.params.dz_hole - self.params.push_hole)

            if self.params.shake_hole != 0.0:
                if x > self.params.shake_hole_threshold:
                    self.get_logger().info(
                        f'Shaking {x} > {self.params.shake_hole_threshold}')

                    g = self.one_shake(p, angle_h, dz=-self.params.dz_hole,
                                       amount=self.params.shake_hole,
                                       duration=self.params.shake_duration_hole)
                    self.send_point(g, "dn_shake")

                else:
                    self.get_logger().info(
                        f'Shake not needed {x} < {self.params.shake_hole_threshold}')

            if not self.mode == 'holes':
                # release
                self.gripper(True)

            # move up, decrease weights
            self.send_one_point(p, angle_h, 'hole', "up", dz=dz_up)
            self.send_one_point(p, angle_h, 'normal', "up-", dz=dz_up)

        # half-way back
        self.send_one_point(p_half, angle_half, 'normal', "half", dz=dz_up)

        self.publish_working_area('finished')
        self.get_logger().info("Done")


def main(args=None):
    parser = argparse.ArgumentParser("detector")
    parser.add_argument("--mode", type=str)
    parser.add_argument("--robot_name", type=str)

    utils.init_spin_node(args, HoleInsertPlanner, parser)

from typing import Optional
from pathlib import Path
import json
import subprocess
import sys
import argparse
from rclpy.impl.logging_severity import LoggingSeverity
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.node import Node
from builtin_interfaces.msg import Duration as DurationMsg
from sensor_msgs.msg import Image as MsgImage
from std_msgs.msg import Bool as MsgBool
import agimus_cardboard.crbtools as crb
import agimus_cardboard.draw as draw

from agimus_cardboard.detector_parameters import detector_params
from agimus_controller_mod_msgs.msg import Hole
import yaml

import cv2
import numpy as np
import time
import cv_bridge
from agimus_cardboard.camera import Camera
import geometry.basic as gb
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from agimus_controller_mod_ros import node_utils as utils


class Detector(Node):
    """"""

    def __init__(self,
                 calib_file: str,
                 template_file: Optional[str] = None,
                 robot_calib_file: Optional[str] = None,
                 simulate_file: Optional[str] = None,
                 mask_file: Optional[str] = None,
                 detect_holder: bool = False,
                 camera_embedded: bool = True,
                 pose_client: bool = False):
        super().__init__("detector")

        self.camera_embedded = camera_embedded

        # do_work is used by init_spin_node
        if self.camera_embedded:
            self.do_work = self._do_work

        self.bridge = cv_bridge.CvBridge()

        # parameters
        self.param_listener = detector_params.ParamListener(self)
        self.params = self.param_listener.get_params()

        self.publish_debug = self.params.detector.publish_debug
        self.publish_debug_reduce = self.params.detector.publish_debug_reduce

        self.opt = crb.Opt()
        self.is_debug = self.get_logger().is_enabled_for(LoggingSeverity.DEBUG)
        self.detect_holder = detect_holder

        assert not detect_holder or not pose_client

        clist = ['empty', 'full', 'edge', 'template', 'edge_points']
        clr = self.params.detector.color
        self.color_u8 = {
            k: (int(getattr(clr, k)[0] * 255),
                int(getattr(clr, k)[1] * 255),
                int(getattr(clr, k)[2] * 255)
                ) for k in clist
        }

        self.color_rgba = {
            k: ColorRGBA(r=getattr(clr, k)[0],
                         g=getattr(clr, k)[1],
                         b=getattr(clr, k)[2],
                         a=1.0
                         ) for k in clist
        }

        # template
        with open(calib_file, 'r') as fh:
            calib_data = yaml.load(fh, Loader=yaml.SafeLoader)

        calib = crb.Calib.from_dict(calib_data)
        calib_u = calib.get_undistorted()

        if template_file is not None:
            with open(template_file, 'r') as fh:
                tmpl_dict = yaml.load(fh, Loader=yaml.SafeLoader)

            tmpl_m = crb.TemplateMetric.from_dict(tmpl_dict)
            tmpl = crb.Template.from_metric(calib_u, self.opt, tmpl_m)
            crb.opt_update(self.opt, tmpl)
            self.template = tmpl

            # draw template if in debug mode
            if self.is_debug:
                import matplotlib.pyplot as plt
                import matplotlib
                self.plt = plt

                matplotlib.use('qtagg')

                plt.ion()
                plt.figure(1)
                draw.template_metric(tmpl_m, plt.gca())

                plt.figure(2)
                draw.template(tmpl, plt.gca())

                plt.pause(0.01)

        else:
            self.template = None

        # robot calibration
        self.robot_calib: Optional[dict] = None
        if robot_calib_file is not None:
            with open(robot_calib_file, 'r') as fh:
                data = yaml.load(fh, Loader=yaml.SafeLoader)
                self.robot_calib = {
                    'rot': gb.a2r(data['rot_vec']),
                    'trn': np.array(data['trn']).reshape((3, 1)),
                    'scale': data['scale'],
                    'rot_w': gb.a2r(data['rot_vec_w']),
                    'trn_w': np.array(data['trn_w']).reshape((3, 1)),
                }

        self.img_u = None
        self.timestamp = None

        if self.camera_embedded:
            self.camera_node = Camera(calib_file, simulate_file,
                                      mask_file,
                                      name=self.get_name() + '_' + 'camera')
            self.camera_side_node = None
            if pose_client:
                calib_side_file = calib_file[:-5] + '_side.yaml'
                simulate_side_file = None
                if simulate_file is not None:
                    simulate_side_file = simulate_file[
                                             :-4] + '_side' + simulate_file[-4:]

                self.camera_side_node = Camera(
                    calib_side_file, simulate_side_file, None,
                    name=self.get_name() + '_' + 'camera_side')

        else:
            self.subscriber = self.create_subscription(
                MsgImage,
                "image_plane",
                self.image_callback,
                qos_profile=QoSProfile(
                    depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT,
                ),
            )

            if pose_client:
                raise NotImplementedError()

        if pose_client:
            # Workdir to exchange data with pose client
            self.pose_client_workdir = '/tmp/pose_client'
            Path(self.pose_client_workdir).mkdir(parents=True, exist_ok=True)
            self.get_logger().info(
                f'Pose client temp dir: {self.pose_client_workdir}')
            # Store calibration files there
            with open(self.pose_client_workdir + '/top.yml', 'w') as fh:
                calib_data = self.camera_node.calib_u_no_homo.to_dict()
                yaml.safe_dump(calib_data, fh)

            with open(self.pose_client_workdir + '/side.yml', 'w') as fh:
                calib_data = self.camera_side_node.calib_u_no_homo.to_dict()
                yaml.safe_dump(calib_data, fh)

            # subscriber for happy-pose requests
            # (message not used, each request just set pose_request to True)
            self.pose_request_subscriber = self.create_subscription(
                MsgBool,
                "pose_request",
                self.pose_request_callback,
                qos_profile=QoSProfile(
                    depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT,
                ),
            )
        self.pose_request = False

        # publisher for all holes
        self._hole_publisher = self.create_publisher(
            Hole,
            "hole",
            qos_profile=QoSProfile(depth=2,
                                   reliability=ReliabilityPolicy.RELIABLE),
        )

        if self.detect_holder or pose_client:
            # publisher for holder
            self._holder_part_publisher = self.create_publisher(
                Hole,
                "holder_part",
                qos_profile=QoSProfile(depth=2,
                                       reliability=ReliabilityPolicy.RELIABLE),
            )

            # debug publisher for markers for holder parts
            self._holder_part_marker_publisher = self.create_publisher(
                MarkerArray,
                "holder_part_marker",
                qos_profile=QoSProfile(
                    depth=1,
                    reliability=ReliabilityPolicy.RELIABLE,
                    history=HistoryPolicy.KEEP_LAST,
                ),
            )

        self.last_holder_trn = None

        # debug publisher for markers for holes
        self._hole_marker_publisher = self.create_publisher(
            MarkerArray,
            "hole_marker",
            qos_profile=QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
            ),
        )

        # publisher for debug image
        if self.publish_debug:
            self._publisher_debug = self.create_publisher(
                MsgImage,
                "image_segments",
                qos_profile=QoSProfile(depth=2,
                                       reliability=ReliabilityPolicy.RELIABLE),
            )

        self.get_logger().info(
            "Detector initialized:\n" +
            f"  camera={'embedded' if self.camera_embedded else 'topic'}\n" +
            f"  robot calib={'yes' if self.robot_calib is not None else 'no'}\n" +
            f"  debug={self.publish_debug}\n" +
            (f"  template segments: {len(self.template.seg)}\n" +
             f"  template pairs: {len(self.template.pairs)}\n"
             if self.template is not None else "")
        )

        self.mask = None
        self.t0: float = self.get_clock().now().nanoseconds / 1e9
        self.t: float = self.t0

    def pose_request_callback(self, msg_in):
        self.get_logger().info("Pose requested.")
        self.pose_request = True

    def image_callback(self, msg_in: MsgImage):
        assert not self.camera_embedded
        cur_t: float = self.get_clock().now().nanoseconds / 1e9
        self.timestamp = msg_in.header.stamp
        self.t = self.timestamp.sec + self.timestamp.nanosec / 1e9

        self.get_logger().debug(
            f"Callback ({cur_t - self.t0:.2f} s, latency {cur_t - self.t:.2f} s)")

        self.img_u = self.bridge.imgmsg_to_cv2(msg_in, "mono8")
        self.image_process()

    def capture(self):
        assert self.camera_embedded
        with utils.DebugTimer("Capture", self) as t:
            self.camera_node.capture()
            self.timestamp = self.camera_node.timestamp
            self.img_u = self.camera_node.img_u

    def holes_to_robot_space_msg_marker(
            self, hole_lines, hole_ids, hole_filled,
            marker_ns: str
    ) -> tuple[Hole, MarkerArray]:
        msg_ids = []
        msg_pose1 = []
        msg_pose2 = []
        msg_filled = []
        line_width = 0.005

        marker_array = MarkerArray()

        if self.robot_calib is not None:
            robot_a = self.robot_calib['scale'] * self.robot_calib['rot']
            robot_b = self.robot_calib['trn']

            for i in range(len(hole_lines)):
                msg_ids += [hole_ids[i]]
                u = hole_lines[i]

                x = robot_a @ gb.e2p(u) + robot_b

                msg_pose1 += [x[0, 0], x[1, 0], x[2, 0]]
                msg_pose2 += [x[0, 1], x[1, 1], x[2, 1]]
                msg_filled += [hole_filled[i]]

                marker = Marker()
                marker.header.frame_id = self.params.detector.base_frame
                marker.ns = marker_ns
                marker.id = i
                marker.type = Marker.ARROW
                marker.action = Marker.ADD
                marker.color = self.color_rgba[
                    'full' if hole_filled[i] else 'empty']
                marker.pose.orientation.w = 1.0

                p1 = Point(x=x[0, 0], y=x[1, 0], z=x[2, 0])
                p2 = Point(x=x[0, 1], y=x[1, 1], z=x[2, 1])
                marker.points.append(p1)
                marker.points.append(p2)

                marker.scale.x = line_width
                marker.scale.y = line_width * 3
                marker.scale.z = line_width * 4
                marker.lifetime = DurationMsg(sec=2)

                marker_array.markers.append(marker)

        msg = Hole()
        msg.id = msg_ids
        msg.pose1 = msg_pose1
        msg.pose2 = msg_pose2
        msg.filled = msg_filled
        msg.timestamp = self.timestamp.nanosec

        return msg, marker_array

    def pose_clent_holes_to_robot_space_msg_marker(
            self, pose_client_result, marker_ns: str
    ) -> tuple[Hole, MarkerArray]:
        msg_ids = []
        msg_pose1 = []
        msg_pose2 = []
        msg_filled = []
        line_width = 0.005

        marker_array = MarkerArray()

        if self.robot_calib is not None:
            robot_a = self.robot_calib['rot_w']
            robot_b = self.robot_calib['trn_w']

            for obj in pose_client_result['objects']:
                msg_ids += [obj['piece']]

                trn = np.array(obj['T_world_obj'])
                trn[:3, 3] = trn[:3, 3] * 0.001  # TODO: returned pose is in mm!

                # object is along x-axis, center and orientation is used,
                # the length is not used
                x = np.array([[-0.03, 0.03], [0.0, 0.0], [0.0, 0.0]])
                x = trn[:3, :3] @ x + trn[:3, [3]]
                x = robot_a @ x + robot_b

                msg_pose1 += [x[0, 0], x[1, 0], x[2, 0]]
                msg_pose2 += [x[0, 1], x[1, 1], x[2, 1]]
                msg_filled += [True]  # filled, object is there

                marker = Marker()
                marker.header.frame_id = self.params.detector.base_frame
                marker.ns = marker_ns
                marker.id = obj['piece']
                marker.type = Marker.ARROW
                marker.action = Marker.ADD
                marker.color = self.color_rgba['full']
                marker.pose.orientation.w = 1.0

                p1 = Point(x=x[0, 0], y=x[1, 0], z=x[2, 0])
                p2 = Point(x=x[0, 1], y=x[1, 1], z=x[2, 1])
                marker.points.append(p1)
                marker.points.append(p2)

                marker.scale.x = line_width
                marker.scale.y = line_width * 3
                marker.scale.z = line_width * 4
                marker.lifetime = DurationMsg(sec=2)

                marker_array.markers.append(marker)

        msg = Hole()
        msg.id = msg_ids
        msg.pose1 = msg_pose1
        msg.pose2 = msg_pose2
        msg.filled = msg_filled
        msg.timestamp = self.timestamp.nanosec

        return msg, marker_array


    def do_detect_holder(self):
        with utils.DebugTimer("Holder", self, False) as t:
            holder_trn = crb.detect_holder(self.img_u, self.opt)

            if holder_trn is not None:
                self.last_holder_trn = holder_trn

                part_lines, part_ids, part_filled = crb.holder_parts(self.img_u,
                                                                 holder_trn)
                msg, marker = self.holes_to_robot_space_msg_marker(
                    part_lines, part_ids, part_filled, marker_ns='holder_parts')

                self._holder_part_marker_publisher.publish(marker)
                self._holder_part_publisher.publish(msg)

                t.result = f"{part_ids}"

            else:
                self.get_logger().warning("No holder detected")

        if self.last_holder_trn is not None:
            self.img_u = crb.holder_remove(self.img_u, self.last_holder_trn)

    def draw_pose(self, ax, pose_client_result, calib, ax_size=0.03):
        if pose_client_result is not None:
            for obj in pose_client_result['objects']:
                trn = np.array(obj['T_world_obj'])
                trn[:3, 3] = trn[:3, 3] * 0.001  # TODO: returned pose is in mm!

                x = np.array([[0, ax_size, 0, 0, 0, 0],
                              [0, 0, 0, ax_size, 0, 0],
                              [0, 0, 0, 0, 0, ax_size]])
                x = trn[:3, :3] @ x + trn[:3, [3]]
                u = calib.transform_3d_points_to(x.T).T

                ax.plot(u[0, [0, 1]], u[1, [0, 1]], 'r', linewidth=2)
                ax.plot(u[0, [2, 3]], u[1, [2, 3]], 'g', linewidth=2)
                ax.plot(u[0, [4, 5]], u[1, [4, 5]], 'b', linewidth=2)

    def do_pose_client(self):
        # capture without homography
        assert self.camera_embedded
        self.timestamp = self.camera_node.timestamp

        with utils.DebugTimer("Capture top for pose client", self):
            self.camera_node.set_exposure_rel(0.5)
            self.camera_node.capture(use_homo=False)
            img_top = self.camera_node.img_u
            self.camera_node.set_exposure_rel(1.0)

        with utils.DebugTimer("Capture side for pose client", self):
            self.camera_side_node.capture(use_homo=False)
            img_side = self.camera_side_node.img_u

        with utils.InfoTimer("Pose client", self):
            workdir = Path(self.pose_client_workdir)
            for name, img in (("top", img_top), ("side", img_side)):
                image_path = workdir / f"{name}.png"
                if img is None or not cv2.imwrite(str(image_path), img):
                    raise RuntimeError(f"Failed to save pose client image: {image_path}")

            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().with_name("pose_client.py")),
                    str(workdir / "top.png"),
                    str(workdir / "top.yml"),
                    str(workdir / "side.png"),
                    str(workdir / "side.yml"),
                    "--connect", "tcp://192.168.100.33:5555",
                    "--json", str(workdir / "out.json"),
                ],
                check=True,
            )

            with (workdir / "out.json").open(encoding="utf-8") as fh:
                pose_client_result = json.load(fh)

            if pose_client_result['status'] != 'ok':
                pose_client_result = None

        if pose_client_result is not None:
            msg, marker = self.pose_clent_holes_to_robot_space_msg_marker(
                pose_client_result, 'holder_parts')

            self._holder_part_marker_publisher.publish(marker)
            self._holder_part_publisher.publish(msg)

        else:
            self.get_logger().warning("No part detected")

        if self.is_debug:
            fig = self.plt.figure(4)
            fig.clf()
            ax = fig.gca()
            ax.imshow(img_top, cmap='gray', vmin=0, vmax=255)
            ax.title.set_text("Top for pose client")

            self.draw_pose(ax, pose_client_result,
                           self.camera_node.calib_u_no_homo)
            fig.savefig(f'{self.timestamp.sec}_top.pdf')

            fig = self.plt.figure(5)
            fig.clf()
            ax = fig.gca()
            ax.imshow(img_side, cmap='gray', vmin=0, vmax=255)
            ax.title.set_text("Side for pose client")

            self.draw_pose(ax, pose_client_result,
                           self.camera_side_node.calib_u_no_homo)
            fig.savefig(f'{self.timestamp.sec}_side.pdf')


            # redraw figures
            fig.canvas.draw_idle()
            fig.canvas.start_event_loop(0.01)

    def do_detect_template(self):
        with utils.DebugTimer("Detecting template", self, False) as t:
            seg, img_e, u = crb.detect_all_segments(self.img_u, self.opt, self.mask)
            t.result = f"{len(seg)} segments"

        with utils.DebugTimer("Pairs", self, False) as t:
            pairs = crb.segment_pairs(seg, self.opt)
            t.result = f"{len(pairs)}"

        with utils.DebugTimer("Match", self, False) as t:
            rot, trn, pair_inl, dq = self.template.match(seg, pairs, u, self.opt)

        if rot is not None:
            self.get_logger().debug(f"Pair inl: {pair_inl}")
            self.get_logger().debug(f"Pt inl: {len(dq)}")
            self.get_logger().debug(f"Pt RMS: {np.sqrt(dq.mean())}")
        else:
            self.get_logger().debug(f"R,t: None")

        t0 = time.time()

        hole_lines, hole_ids, hole_filled = [], [], []
        if rot is not None:
            rng = np.percentile(self.img_u,
                                [self.opt.diff['perc_min'],
                                 self.opt.diff['perc_max']])
            hole_lines, hole_ids, hole_filled = self.template.check_holes(
                self.img_u, rot, trn, self.opt, rng)

        msg, marker = self.holes_to_robot_space_msg_marker(
            hole_lines, hole_ids, hole_filled, marker_ns='holes_needed')

        self._hole_marker_publisher.publish(marker)
        self._hole_publisher.publish(msg)

        if self.publish_debug:
            img_debug = cv2.cvtColor(self.img_u, cv2.COLOR_GRAY2RGB)
            red = img_debug[:, :, 0]
            green = img_debug[:, :, 1]
            blue = img_debug[:, :, 2]
            red[img_e > 0] = self.color_u8['edge_points'][0]
            green[img_e > 0] = self.color_u8['edge_points'][1]
            blue[img_e > 0] = self.color_u8['edge_points'][2]

            for s in seg:
                cv2.line(img_debug, s.u1[:, 0], s.u2[:, 0],
                         self.color_u8['edge'], 15)

            if rot is not None:
                for s in self.template.seg:
                    u1 = (rot @ s.u1 + trn).astype(int)
                    u2 = (rot @ s.u2 + trn).astype(int)

                    cv2.line(img_debug, u1[:, 0], u2[:, 0],
                             self.color_u8['template'], 5)

            for i in range(len(hole_lines)):
                u = hole_lines[i].astype(int)
                cv2.line(img_debug, u[:, 0], u[:, 1],
                         self.color_u8['full' if hole_filled[i] else 'empty'],
                         5)

            if self.publish_debug_reduce > 1:
                img_debug = img_debug[
                    ::self.publish_debug_reduce, ::self.publish_debug_reduce]

            msg = self.bridge.cv2_to_imgmsg(img_debug, "rgb8")

            msg.header.stamp = self.timestamp

            self._publisher_debug.publish(msg)
            t1 = time.time() - t0
            self.get_logger().debug(
                f"Publish: {len(seg)} segments [{t1:.2f} s]")

        if self.is_debug:
            self.plt.figure(3)
            self.plt.clf()
            self.plt.imshow(self.img_u, cmap='gray', vmin=0, vmax=255)
            draw.segments(seg)
            if rot is not None:
                draw.segments(self.template.seg, rot=rot, t=trn, linewidth=2,
                              color='w')

            # redraw figures
            self.plt.gcf().canvas.draw_idle()
            self.plt.gcf().canvas.start_event_loop(0.01)

    def image_process(self):
        self.get_logger().debug(f"Processing")

        if self.mask is None:
            self.mask = (self.img_u > 0).astype(np.uint8)
            kernel = np.ones((5, 5), np.uint8)
            self.mask = cv2.erode(self.mask, kernel, iterations=1)

        if self.detect_holder:
            self.do_detect_holder()

        if self.template is not None:
            self.do_detect_template()

        self.get_logger().debug(f"")

    def _do_work(self):
        # pose client takes very long, do only on request
        if self.pose_request:
            self.do_pose_client()
            self.pose_request = False

        self.capture()
        self.image_process()


def main(args=None):
    parser = argparse.ArgumentParser("detector")
    parser.add_argument("--template-file", type=str, required=False)
    parser.add_argument("--calib-file", type=str, required=True)
    parser.add_argument("--robot-calib-file", type=str, required=False)
    parser.add_argument("--simulate-file", type=str, required=False)
    parser.add_argument("--mask-file", type=str, required=False)
    parser.add_argument("--detect-holder", action="store_true")
    parser.add_argument("--camera-embedded", action="store_true")
    parser.add_argument("--pose-client", action="store_true")

    utils.init_spin_node(args, Detector, parser)

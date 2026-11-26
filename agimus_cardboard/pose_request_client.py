"""Periodically request a happy-pose estimation (to debug detector node)."""

import argparse
from rclpy.node import Node
from std_msgs.msg import Bool
from agimus_controller_mod_ros import node_utils as utils


class PoseRequestClient(Node):
    """Publish pose-estimation requests at a fixed interval."""

    def __init__(self, period: int) -> None:
        super().__init__('pose_request_client')
        self._publisher = self.create_publisher(Bool, 'pose_request', 10)
        self._timer = self.create_timer(period, self._publish_request)

    def _publish_request(self) -> None:
        self.get_logger().info("Requesting pose.")
        message = Bool()
        message.data = True
        self._publisher.publish(message)


def main(args=None) -> None:
    parser = argparse.ArgumentParser("detector")
    parser.add_argument("--period", type=int, default=30)

    utils.init_spin_node(args, PoseRequestClient, parser)

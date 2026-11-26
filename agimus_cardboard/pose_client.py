#!/usr/bin/env python3

r"""Ask `pose_server.py` for the poses in one frame. A stand-in for the ROS node.

    python pose_client.py  image1.png camera1.yml  image2.png camera2.yml \
        --connect tcp://127.0.0.1:5555

IMAGE CAMERA pairs in this order

Needs only:
    pip install --no-cache-dir \
        numpy==2.1.3 \
        pyzmq==26.2.0 \
        opencv-python-headless==4.10.0.84 \
        pyyaml==6.0.2

OpenCV and PyYAML are only for reading the files off disk; a ROS node gets
images and intrinsics from topics and needs neither.

`send_request` is the whole protocol, and is what to port into that node.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import zmq


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pairs", nargs="+", metavar="IMAGE CAMERA",
                   help="one image and one camera file per view, in rig order")
    p.add_argument("--connect", default="tcp://127.0.0.1:5555",
                   help="server address (default: tcp://127.0.0.1:5555)")
    p.add_argument("--views", nargs="+", default=["camera1", "camera2"],
                   metavar="NAME", help="view names, in the same order")
    p.add_argument("--only", nargs="+", metavar="VIEW",
                   help="override which views propose poses")
    p.add_argument("--single-view", action="store_true",
                   help="ask for each camera's own estimate, no combining")
    p.add_argument("--timeout", type=float, default=120.0,
                   help="seconds to wait for a reply (default: 120)")
    p.add_argument("--json", nargs="?", const="-", metavar="FILE",
                   help="emit the reply as JSON. No FILE writes it to stdout "
                        "and silences everything else, so it pipes into jq")
    return p.parse_args(argv)


def load_camera(path):
    """The rig's yml/json -> the dict the server expects.

    A ROS node would build this from CameraInfo plus the extrinsics it already
    has, rather than reading a file.
    """
    path = Path(path)
    if path.suffix.lower() in (".yml", ".yaml"):
        import yaml
        c = yaml.safe_load(path.read_text())
    else:
        c = json.loads(path.read_text())

    def pick(*names):
        for n in names:
            if n in c:
                return c[n]
        raise SystemExit(f"{path}: none of {names} found")

    cam = {"width": int(pick("width", "w", "ImageSizeX")),
           "height": int(pick("height", "h", "ImageSizeY")),
           "fx": float(pick("fx")), "fy": float(pick("fy")),
           "cx": float(pick("cx")), "cy": float(pick("cy"))}

    # r_vec/t_vec are what cv2.solvePnP wrote against the calibration target,
    # t_vec in metres. Without them the server can only do --single-view.
    if "r_vec" in c and "t_vec" in c:
        cam["rvec"] = [float(v) for v in np.asarray(c["r_vec"], float).ravel()]
        cam["tvec"] = [float(v) for v in np.asarray(c["t_vec"], float).ravel()]
        cam["t_unit"] = "m"
    return cam


def send_request(sock, views, images, cameras, only=None, single_view=False):
    """One round trip. `images` are BGR uint8 arrays, `cameras` the dicts above."""
    meta = {"views": [{"name": name,
                       "shape": list(img.shape),
                       "dtype": str(img.dtype),
                       "camera": cam}
                      for name, img, cam in zip(views, images, cameras)]}
    if only:
        meta["only"] = list(only)
    if single_view:
        meta["single_view"] = True

    parts = [json.dumps(meta).encode()]
    # zmq sends the buffer as-is, so it has to be C-contiguous or the bytes
    # would not match the shape the server reconstructs.
    parts += [np.ascontiguousarray(img) for img in images]
    sock.send_multipart(parts)
    return sock.recv_json()


def show(reply):
    """Print the poses as a table."""
    if reply.get("single_view"):
        for name, poses in reply["views"].items():
            print(f"\n{name}: {len(poses)} pose(s), that camera's frame")
            print(f"  {'det':>3} {'inliers':>8}   t (mm)")
            for p in poses:
                t = np.round(np.array(p["T_cam_obj"])[:3, 3], 1).tolist()
                print(f"  {p['det_id']:>3} {p['num_inliers']:>8}   {t}")
    else:
        objects = reply["objects"]
        print(f"\n{len(objects)} object(s), world frame, mm")
        print(f"  {'piece':>5} {'score':>6}   x       y       z")
        for o in objects:
            x, y, z = np.round(np.array(o["T_world_obj"])[:3, 3], 1)
            print(f"  {o['piece']:>5} {o['score']:>6.3f}  "
                  f"{x:>7.1f} {y:>7.1f} {z:>7.1f}")


def main(argv=None) -> int:
    args = parse_args(argv)
    if len(args.pairs) % 2:
        raise SystemExit("arguments go IMAGE CAMERA IMAGE CAMERA")

    image_paths, camera_paths = args.pairs[0::2], args.pairs[1::2]
    if len(image_paths) != len(args.views):
        raise SystemExit(f"{len(args.views)} view(s) {args.views} but "
                         f"{len(image_paths)} pair(s) given")

    images = []
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            raise SystemExit(f"could not read image: {p}")
        images.append(img)
    cameras = [load_camera(p) for p in camera_paths]

    to_stdout = args.json == "-"     # then JSON owns stdout, nothing else prints

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    # Without a timeout a REQ socket blocks forever if the server is not there.
    sock.setsockopt(int(zmq.RCVTIMEO), int(args.timeout * 1000))
    sock.setsockopt(int(zmq.LINGER), 0)
    sock.connect(args.connect)

    try:
        reply = send_request(sock, args.views, images, cameras,
                             only=args.only, single_view=args.single_view)
    except zmq.Again:
        reply = {"status": "error",
                 "error": f"no reply within {args.timeout:.0f}s -- is the "
                          f"server running at {args.connect}?"}
    finally:
        sock.close(linger=0)
        ctx.term()

    if args.json:
        text = json.dumps(reply, indent=2)
        if to_stdout:
            print(text)
        else:
            out = Path(args.json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text)
            print(f"-> {out}")

    if reply.get("status") != "ok":
        if not to_stdout:
            print(f"error: {reply.get('error')}", file=sys.stderr)
            if reply.get("traceback"):
                print(reply["traceback"].rstrip(), file=sys.stderr)
        return 1

    if not to_stdout:
        show(reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluation-only Gazebo pose recorder. The mission never reads this file."""
import json
import os
from pathlib import Path
import signal
import time
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION","python")
from gz.transport13 import Node
from gz.msgs10.pose_v_pb2 import Pose_V


def main():
    stream = Path("output/gazebo_truth.jsonl").open("w")
    node = Node()
    def record(message):
        for pose in message.pose:
            if pose.name == "local_iris":
                # Official Iris plugin uses ENU Gazebo world -> NED (N=Y,E=X,D=-Z).
                stream.write(json.dumps({"time":time.monotonic(),"n":pose.position.y,
                    "e":pose.position.x,"down":-pose.position.z})+"\n")
                stream.flush()
    if not node.subscribe(Pose_V,"/world/local_test_zone/pose/info",record):
        raise RuntimeError("Ground truth subscription failed")
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        while True:
            time.sleep(.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.unsubscribe("/world/local_test_zone/pose/info")
        stream.close()


if __name__ == "__main__":
    main()

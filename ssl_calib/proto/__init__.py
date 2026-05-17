"""Generated SSL protobuf bindings.

The protoc-generated _pb2 modules import each other by bare module name
(e.g. `import messages_robocup_ssl_detection_pb2`), so we put this directory
on sys.path before importing them and then re-export the message classes
under stable names.

Regenerate with:
    cd ssl_calib/proto
    uv run python -m grpc_tools.protoc -I. --python_out=. messages_robocup_ssl_*.proto
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from messages_robocup_ssl_wrapper_pb2 import SSL_WrapperPacket  # noqa: E402
from messages_robocup_ssl_detection_pb2 import (  # noqa: E402
    SSL_DetectionFrame,
    SSL_DetectionRobot,
    SSL_DetectionBall,
)
from messages_robocup_ssl_wrapper_tracked_pb2 import TrackerWrapperPacket  # noqa: E402
from messages_robocup_ssl_detection_tracked_pb2 import (  # noqa: E402
    TrackedFrame,
    TrackedRobot,
    TrackedBall,
    TeamColor,
)

__all__ = [
    "SSL_WrapperPacket",
    "SSL_DetectionFrame",
    "SSL_DetectionRobot",
    "SSL_DetectionBall",
    "TrackerWrapperPacket",
    "TrackedFrame",
    "TrackedRobot",
    "TrackedBall",
    "TeamColor",
]

"""Real-time lane: live X-ray lines and camera frames in, analysed passages out.

feed       a lane controller's events (`feeds.LaneFeed`: a real lane, `SimulatedLaneFeed`, `ReplayLaneFeed`)
assembler  events -> passage sample, calibrated and resampled as the program's data (`PassageAssembler`)
inspector  passage -> 3-D detector and lane pipeline in a worker thread (`LiveInspector`)
lane       runs the three (`Lane`)
"""

from xray_detector.realtime.acquisition import AssemblyError, LaneCalibration, PassageAssembler, ViewCalibration
from xray_detector.realtime.events import (
    BumperCrossed,
    CamerasCaptured,
    LaneEvent,
    LateralMeasured,
    LinesAcquired,
    PassageEnded,
    PassageStarted,
    SpeedMeasured,
)
from xray_detector.realtime.feeds import LaneFeed, OpenCvCameras, ReplayLaneFeed, SimulatedLaneFeed, passage_events
from xray_detector.realtime.live import Lane, LiveInspector, LiveResult

__all__ = [
    "AssemblyError",
    "BumperCrossed",
    "CamerasCaptured",
    "Lane",
    "LaneCalibration",
    "LaneEvent",
    "LaneFeed",
    "LateralMeasured",
    "LinesAcquired",
    "LiveInspector",
    "LiveResult",
    "OpenCvCameras",
    "PassageAssembler",
    "PassageEnded",
    "PassageStarted",
    "ReplayLaneFeed",
    "SimulatedLaneFeed",
    "SpeedMeasured",
    "ViewCalibration",
    "passage_events",
]

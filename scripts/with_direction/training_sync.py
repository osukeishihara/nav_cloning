"""Match the three training frames with one timestamped teacher command."""
import math
from threading import Lock
from types import SimpleNamespace

import message_filters
import rospy
from std_msgs.msg import Header


class TrainingSync:
    def __init__(self):
        slop = float(rospy.get_param("~training_sync_slop", 0.05))
        if not math.isfinite(slop) or slop <= 0:
            raise ValueError("training_sync_slop must be positive and finite")
        self.inputs = {name: message_filters.SimpleFilter()
                       for name in ("center", "left", "right", "velocity")}
        self.sync = message_filters.ApproximateTimeSynchronizer(
            list(self.inputs.values()), queue_size=10, slop=slop)
        self.lock = Lock()
        self.pending = None
        self.sync.registerCallback(self._matched)

    def add(self, name, stamp, value):
        if stamp != rospy.Time():
            self.inputs[name].signalMessage(SimpleNamespace(header=Header(stamp=stamp), value=value))

    def _matched(self, center, left, right, velocity):
        with self.lock:
            self.pending = (center.value, left.value, right.value, velocity.value, velocity.header.stamp)

    def take(self):
        with self.lock:
            sample = self.pending
            self.pending = None
            return sample

# SPDX-License-Identifier: Apache-2.0
"""The participant entry point. The event image supplies the shared OpenWAM client."""

from base_client import CAMERAS, JOINT_NAMES, BaseClient
from dexbench_policy_server import ServedPolicy


class Wrapper(ServedPolicy):
    def load(self, checkpoint, options):
        self.base = BaseClient()

    def info(self):
        return {
            "model_family": "openwam",
            "joint_names": JOINT_NAMES,
            "frame_hw": [360, 640],
            "camera_set": CAMERAS,
            "action_horizon": self.base.horizon,
            "action_representation": {"type": "absolute"},
        }

    def predict(self, images, state, prompt):
        """Return absolute joint targets from the four RGB views, measured joints and task text."""
        return self.base.predict(images, state, prompt)

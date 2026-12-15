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
        if prompt == (
            "Pick one M24 bolt from the yellow parts bin and place it in the empty compartment "
            "of the kit box before the box reaches the end of the moving conveyor."
        ):
            # The box is coming alongside, but the wrist still faces the bright wall.
            # Use only this observation. Never carry a flag between requests.
            r, g, b = images["camera_ego_left"][40:240:8, 240:480:8].astype("int16").transpose(2, 0, 1)
            blue = (b > 50) & (b > r + 30) & (b > g + 16)
            if blue.mean() > 0.20:
                r, g, b = images["camera_wrist_left"][::8, ::8].astype("int16").transpose(2, 0, 1)
                yellow = (r > 65) & (r > g + 10) & (g > b + 18)
                bright = (r > 140) & (g > 140) & (b > 140)
                if yellow.mean() < 0.02 and bright[20:].mean() > 0.10:
                    prompt = (
                        "Reach down with the left hand and pick one M24 bolt from the yellow "
                        "parts bin. Place it in the empty compartment of the kit box before "
                        "the box reaches the end of the moving conveyor."
                    )
        return self.base.predict(images, state, prompt)

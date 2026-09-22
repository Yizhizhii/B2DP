import importlib.util
import unittest
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts/augment_robomimic_lift_contact.py"
)


class ContactLabelTests(unittest.TestCase):
    def test_contact_requires_both_finger_pads_to_touch_the_cube(self):
        self.assertTrue(
            SCRIPT_PATH.is_file(),
            "contact augmentation script must exist",
        )
        spec = importlib.util.spec_from_file_location("lift_contact", SCRIPT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        left = "gripper0_right_finger1_pad_collision"
        right = "gripper0_right_finger2_pad_collision"
        cube = "cube_g0"

        self.assertEqual(module.contact_label([(left, cube), (right, cube)]), 1)
        self.assertEqual(module.contact_label([(left, cube)]), 0)
        self.assertEqual(module.contact_label([(right, cube)]), 0)
        self.assertEqual(module.contact_label([(left, "table_collision"), (right, cube)]), 0)


    def test_saved_state_splits_into_qpos_and_qvel(self):
        spec = importlib.util.spec_from_file_location("lift_contact", SCRIPT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertTrue(hasattr(module, "split_mujoco_state"))
        qpos, qvel = module.split_mujoco_state(range(32), nq=16, nv=16)
        self.assertEqual(list(qpos), list(range(16)))
        self.assertEqual(list(qvel), list(range(16, 32)))

    def test_saved_state_with_time_prefix_splits_into_qpos_and_qvel(self):
        spec = importlib.util.spec_from_file_location("lift_contact", SCRIPT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        try:
            qpos, qvel = module.split_mujoco_state(range(32), nq=16, nv=15)
        except ValueError:
            qpos, qvel = (), ()
        self.assertEqual(list(qpos), list(range(1, 17)))
        self.assertEqual(list(qvel), list(range(17, 32)))

if __name__ == "__main__":
    unittest.main()

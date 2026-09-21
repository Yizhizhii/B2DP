import importlib.util
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT_PATH = PROJECT_ROOT / "environments/RoboMimicLift/robomimic_lift.py"


def load_module():
    spec = importlib.util.spec_from_file_location("robomimic_lift_environment", ENVIRONMENT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RoboMimicLiftObservationSchemaTests(unittest.TestCase):
    def test_runtime_observation_keys_match_the_53d_hdf5_schema(self):
        module = load_module()
        self.assertEqual(
            module.LIFT_DATASET_OBSERVATION_KEYS,
            (
                "object-state",
                "robot0_eef_pos",
                "robot0_eef_quat",
                "robot0_eef_quat_site",
                "robot0_gripper_qpos",
                "robot0_gripper_qvel",
                "robot0_joint_pos",
                "robot0_joint_pos_cos",
                "robot0_joint_pos_sin",
                "robot0_joint_vel",
            ),
        )


if __name__ == "__main__":
    unittest.main()

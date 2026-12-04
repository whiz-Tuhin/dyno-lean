"""Gym-discoverable entrypoint for the fixed-schedule resources server.

Add ``reward/gym_plugin`` to NEMO_GYM_EXTRA_ROOTS and the campaign root to
PYTHONPATH, then configure the operator-owned manifest and checker paths.
"""

from nemo_gym.server_utils import is_nemo_gym_fastapi_entrypoint
from reward.nemo_gym_adapter import FixedScheduleResourcesServer


if __name__ == "__main__":
    FixedScheduleResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = FixedScheduleResourcesServer.run_webserver()

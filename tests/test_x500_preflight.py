import unittest
from types import SimpleNamespace
from unittest.mock import patch

from localnav.x500_preflight import bench_sample, bench_summary


PARAMETERS = {"ARMING_SKIPCHK": 0, "BATT_MONITOR": 1, "RC6_MIN": 1000, "RC6_MAX": 1980, "RC6_REVERSED": 1}
STATE = {"mode": "STABILIZE", "armed": False, "system_status": 3, "gps_fix_type": 3,
         "gps_hdop": 0.8, "ekf_flags": 639, "checks": {"normal_prearm_health_bit": True},
         "downward_slant_range_m": None}


class StationaryPreflightTest(unittest.TestCase):
    def capture(self, stale=False, unstable=False):
        rows = []
        for index in range(41):
            now = 100 + index * 0.25
            stamp = 100 if stale else now
            last = unstable and index == 40
            messages = {
                "SCALED_PRESSURE": {"press_abs": 910.0},
                "LOCAL_POSITION_NED": {"x": 0.55 if last else 0.0, "y": 0.0, "z": 0.0},
                "GLOBAL_POSITION_INT": {"relative_alt": 350 if last else 10},
                "RC_CHANNELS": {"chancount": 8, "chan3_raw": 1500, "chan6_raw": 1400 if last else 1975},
                "VIBRATION": {"clipping_0": int(last), "clipping_1": 0, "clipping_2": 0},
                "SYS_STATUS": {"voltage_battery": 15900, "onboard_control_sensors_present": (1 << 16) | 8,
                               "onboard_control_sensors_health": (1 << 16) | 8},
            }
            link = SimpleNamespace(latest={name: (stamp, fields) for name, fields in messages.items()})
            with patch("localnav.x500_preflight.time.monotonic", return_value=now):
                rows.append(bench_sample(link, 100, STATE, 6))
        return rows

    def test_uses_mapped_and_reversed_throttle_input(self):
        result = bench_summary(self.capture(), 10, PARAMETERS, 6)
        self.assertEqual(result["throttle_min_us"], 1975)
        self.assertEqual(result["throttle_calibrated_low_us"], 1980)
        self.assertTrue(all(result["checks"].values()))

    def test_stale_streams_remain_unavailable(self):
        result = bench_summary(self.capture(stale=True), 10, PARAMETERS, 6)
        self.assertEqual(result["samples"]["relative_altitude"], 1)
        for key in ("barometer_pressure_stream", "relative_altitude_stationary", "throttle_input_stationary"):
            self.assertIsNone(result["checks"][key])

    def test_flags_altitude_horizontal_and_rc_jumps(self):
        result = bench_summary(self.capture(unstable=True), 10, PARAMETERS, 6)
        for key in ("relative_altitude_stationary", "horizontal_position_stationary", "throttle_near_calibrated_low",
                    "throttle_input_stationary", "no_new_imu_clipping"):
            self.assertIs(result["checks"][key], False)


if __name__ == "__main__":
    unittest.main()

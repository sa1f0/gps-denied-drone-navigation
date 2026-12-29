"""Time-labelled telemetry snapshots, without assuming sensor synchronization."""
from collections import Counter, defaultdict, deque
import math
import statistics

PRESSURES = ('SCALED_PRESSURE', 'SCALED_PRESSURE2', 'SCALED_PRESSURE3')
ARMED = 128
ARMING_AGE_NS = 1_600_000_000  # Heartbeats normally arrive every second.


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, 'tolist'):
        return clean(value.tolist())
    return str(value)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def gps_coordinates(fields):
    """Decode a valid GPS_RAW_INT horizontal fix without using the fused FC position."""
    fix, lat, lon = (fields.get(key) for key in ('fix_type', 'lat', 'lon'))
    if (not all(finite(value) for value in (fix, lat, lon)) or fix < 3
            or abs(lat) > 900000000 or abs(lon) > 1800000000):
        return None
    return lat / 1e7, lon / 1e7


def gps_accuracy_m(fields):
    accuracy = fields.get('h_acc')
    return accuracy / 1000 if finite(accuracy) and 0 < accuracy < 4294967295 else None


def downward_range_m(fields):
    """Return the downward sensor's slant range only within its reported limits."""
    distance, low, high = (fields.get(key) for key in ('current_distance', 'min_distance', 'max_distance'))
    if (fields.get('orientation') == 25 and fields.get('signal_quality') not in (-1, 1)
            and all(finite(value) for value in (distance, low, high)) and high > low
            and low <= distance < high and distance > 0):
        return distance / 100
    return None


def camera_arm_timestamp(frame):
    received = frame['host_received_monotonic_ns']
    sensor = frame['sensor_timestamp_ns']
    return sensor if type(sensor) is int and 0 <= received - sensor < 1_000_000_000 else received


def frame_record(store, frame, filename, armed):
    attached = store.snapshot(frame['host_received_monotonic_ns'])
    return dict(image=filename, **frame, telemetry=attached, derived=store.derived(attached),
                armed_at_capture=armed, association='preceding_host_receipt_not_exposure_synchronized',
                alignment_verified=False)


class TelemetryStore:
    def __init__(self, max_age_ms=300, history=512):
        self.max_age_ns = int(max_age_ms * 1e6)
        self.histories = defaultdict(lambda: deque(maxlen=history))
        self.counts = Counter()
        self.first = {}
        self.last = {}
        self.baseline_samples = defaultdict(list)
        self.references = {}
        self.collect_baseline = True
        self.boot_times = {}
        self.reboots = 0

    def observe(self, name, fields, received_ns):
        key = name + ':' + str(fields.get('id', 0)) if name == 'DISTANCE_SENSOR' else name
        boot_ms = fields.get('time_boot_ms')
        if finite(boot_ms):
            old = self.boot_times.get(key)
            if old is not None and boot_ms < old - 1000:
                self.reboots += 1
                self.histories.clear()
                self.references.clear()
                self.baseline_samples.clear()
                self.collect_baseline = False  # A new baseline requires a new session.
                self.boot_times.clear()
            self.boot_times[key] = boot_ms
        fields = clean(fields)
        self.histories[key].append({'received_monotonic_ns': received_ns, 'fields': fields})
        self.counts[key] += 1
        self.first.setdefault(key, received_ns)
        self.last[key] = received_ns
        pressure = fields.get('press_abs')
        if self.collect_baseline and name in PRESSURES and finite(pressure) and pressure > 0:
            if len(self.baseline_samples[name]) < 1000:
                self.baseline_samples[name].append(pressure)

    def finish_baseline(self):
        self.references = {k: statistics.median(v) for k, v in self.baseline_samples.items() if len(v) >= 5}
        self.collect_baseline = False

    def armed_at(self, at_ns):
        for item in reversed(self.histories.get('HEARTBEAT', ())):
            if item['received_monotonic_ns'] > at_ns:
                continue
            fields = item['fields']
            if (at_ns - item['received_monotonic_ns'] <= ARMING_AGE_NS
                    and fields.get('autopilot') == 3 and fields.get('type') == 2):
                return bool(fields.get('base_mode', 0) & ARMED)
            break
        return None

    def snapshot(self, at_ns):
        result = {}
        for key, history in self.histories.items():
            # A telemetry message delivered after the frame cannot be its preceding sample.
            item = next((r for r in reversed(history) if r['received_monotonic_ns'] <= at_ns), None)
            if item:
                age = at_ns - item['received_monotonic_ns']
                limit = max(self.max_age_ns, 2_000_000_000) if key in (
                    'HEARTBEAT', 'SYS_STATUS', 'EKF_STATUS_REPORT', 'AUTOPILOT_VERSION',
                    'SYSTEM_TIME', 'GPS_RAW_INT', 'GPS_GLOBAL_ORIGIN', 'HOME_POSITION') else self.max_age_ns
                result[key] = {**item, 'age_ms': age / 1e6, 'stale': age > limit}
        return result

    def derived(self, snapshot):
        def fields(key):
            row = snapshot.get(key)
            return row['fields'] if row and not row['stale'] else {}
        attitude = fields('ATTITUDE')
        angles = None
        if all(finite(attitude.get(k)) for k in ('roll', 'pitch', 'yaw')):
            angles = {k + '_deg': math.degrees(attitude[k]) for k in ('roll', 'pitch', 'yaw')}
        else:
            q = fields('ATTITUDE_QUATERNION')
            if all(finite(q.get(k)) for k in ('q1', 'q2', 'q3', 'q4')):
                w, x, y, z = (q[k] for k in ('q1', 'q2', 'q3', 'q4'))
                norm = math.sqrt(w*w+x*x+y*y+z*z)
                if norm > 1e-6:
                    w,x,y,z = (v/norm for v in (w,x,y,z))
                    angles = dict(roll_deg=math.degrees(math.atan2(2*(w*x+y*z),1-2*(x*x+y*y))),
                                  pitch_deg=math.degrees(math.asin(max(-1,min(1,2*(w*y-z*x))))),
                                  yaw_deg=math.degrees(math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))))
        pressures = {}
        for name in PRESSURES:
            data = fields(name)
            pressure = data.get('press_abs')
            if finite(pressure) and pressure > 0:
                reference = self.references.get(name)
                temperature = data.get('temperature')
                pressures[name] = dict(pressure_hpa=pressure, reference_hpa=reference,
                    relative_height_m=44330*(1-(pressure/reference)**.190295) if reference else None,
                    temperature_c=temperature/100 if finite(temperature) and temperature != 32767 else None)
        position = fields('LOCAL_POSITION_NED')
        ned = {k: position[k] for k in ('x','y','z','vx','vy','vz') if finite(position.get(k))}
        global_position = fields('GLOBAL_POSITION_INT')
        relative_alt = global_position.get('relative_alt')
        ranges = []
        for key in snapshot:
            if not key.startswith('DISTANCE_SENSOR:'):
                continue
            data = fields(key)
            distance, low, high = (data.get(k) for k in ('current_distance','min_distance','max_distance'))
            valid = all(finite(v) for v in (distance,low,high)) and high > low and low <= distance <= high and distance > 0
            # signal_quality==0 means unknown; -1 means explicitly invalid.
            valid = valid and data.get('signal_quality') != -1
            ranges.append(dict(id=data.get('id'), orientation=data.get('orientation'),
                slant_range_m=distance/100 if valid else None, valid=valid,
                downward=data.get('orientation') == 25,
                interpretation='Sensor slant range, not tilt/lever-arm-corrected ground clearance'))
        heartbeat = fields('HEARTBEAT')
        gps = fields('GPS_RAW_INT')
        return dict(attitude_deg=angles, local_ned=ned or None,
            local_position_validity='Unvalidated FC estimate; not visual ground truth or map XY',
            ekf_height_up_m=-ned['z'] if 'z' in ned else None,
            fc_relative_altitude_m=relative_alt/1000 if finite(relative_alt) else None,
            barometers=pressures, ranges=ranges,
            armed=bool(heartbeat['base_mode'] & 128) if 'base_mode' in heartbeat else None,
            ekf_flags=fields('EKF_STATUS_REPORT').get('flags'),
            sensor_health=fields('SYS_STATUS').get('onboard_control_sensors_health'),
            gps=dict(fix_type=gps.get('fix_type'), satellites_visible=gps.get('satellites_visible'),
                     raw_position_valid=gps_coordinates(gps) is not None,
                     horizontal_accuracy_m=gps_accuracy_m(gps),
                     note='Reported GNSS status; not independent ground truth') if gps else None,
            baseline_ready=bool(self.references), reboot_events=self.reboots,
            altitude_note='Pressure-relative height and FC heights are not measured camera AGL')

    def rates(self):
        return {k: {'samples': count, 'observed_hz': (count-1)*1e9/(self.last[k]-self.first[k])
                    if count > 1 and self.last[k] > self.first[k] else None}
                for k, count in self.counts.items()}

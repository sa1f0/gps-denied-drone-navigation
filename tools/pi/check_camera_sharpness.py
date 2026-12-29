"""Stationary-target focus/exposure comparison. Camera only; no FC access."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from picamera2 import Picamera2
from libcamera import controls


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('Choose a new output folder')
    a.output.mkdir(parents=True)
    camera = Picamera2()
    camera.configure(camera.create_video_configuration(
        main={'size': (1280, 720), 'format': 'RGB888'},
        controls={'FrameRate': 20, 'AfMode': controls.AfModeEnum.Auto}, queue=False))
    report = {'stationary_target_required': True, 'results': [],
              'interpretation': 'Relative center-ROI focus score only; not a calibrated blur threshold. Different exposures are not directly comparable.'}

    def save(name):
        request = camera.capture_request()
        try:
            image = request.make_array('main')
            raw = request.get_metadata()
            metadata = {k: raw.get(k) for k in ('LensPosition', 'ExposureTime',
                'AnalogueGain', 'DigitalGain', 'AfState', 'SensorTimestamp', 'ColourGains')}
            gray = cv2.cvtColor(image[180:540, 320:960], cv2.COLOR_BGR2GRAY)
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if not cv2.imwrite(str(a.output / (name + '.jpg')), image):
                raise RuntimeError('Image write failed')
            row = {'name': name, 'metadata': metadata,
                   'center_laplacian_variance': score, 'center_mean_gray': float(np.mean(gray))}
            report['results'].append(row)
            print(name, json.dumps(row), flush=True)
            return raw
        finally:
            request.release()

    try:
        camera.start()
        time.sleep(1)
        report['autofocus_completed'] = bool(camera.autofocus_cycle())
        initial = save('autofocus')
        focus = float(initial['LensPosition'])
        exposure = int(initial['ExposureTime'])
        gain = float(initial['AnalogueGain'])
        camera.set_controls({'AeEnable': False, 'ExposureTime': exposure,
                             'AnalogueGain': gain, 'AfMode': controls.AfModeEnum.Manual})
        for value in sorted(set((0., .5, 1., 1.5, 2., 3., 4., focus))):
            camera.set_controls({'LensPosition': value})
            time.sleep(.7)
            save('focus_' + f'{value:.3f}'.replace('.', '_'))
        camera.set_controls({'LensPosition': focus})
        max_gain = float(camera.camera_controls['AnalogueGain'][1])
        for short_exposure in (10000, 2000):
            camera.set_controls({'ExposureTime': short_exposure,
                'AnalogueGain': min(max_gain, gain * exposure / short_exposure)})
            time.sleep(.7)
            save(f'exposure_{short_exposure}us')
    finally:
        camera.stop()
        camera.close()
        (a.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

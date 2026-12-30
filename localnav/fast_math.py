"""Compare two sets of descriptors quickly, also on the Raspberry Pi.

Ubuntu's NumPy on the Pi multiplies matrices with a slow, single-threaded library: 1.75 s for 4000 by 4000
SIFT points. ONNX Runtime, already needed for the network, has a fast multiplication. NumPy is the fallback.
"""
import base64
import os

import numpy as np

# A complete ONNX model with a single MatMul, so that no extra file or package is needed.
_MODEL = "CAgSADpbChEKAWEKAWISAWMiBk1hdE11bBIBZ1oVCgFhEhAKDggBEgoKAxIBbgoDEgFrWhUKAWISEAoOCAESCgoDEgFrCgMSAW1iFQoBYxIQCg4IARIKCgMSAW4KAxIBbUIECgAQDQ=="
_session = None


def _multiply():
    global _session
    if _session is None:
        try:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS") or 2)
            options.inter_op_num_threads = 1
            # Waiting threads must not take processor time from optical flow.
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            _session = ort.InferenceSession(base64.b64decode(_MODEL), options, providers=["CPUExecutionProvider"])
        except ImportError:
            _session = False
    return _session


def similarity(first, second):
    """`first @ second.T` for rows of float32."""
    if not (len(first) and len(second)):
        return np.zeros((len(first), len(second)), np.float32)
    session = _multiply()
    if not session:
        return first @ second.T
    return session.run(None, {"a": np.ascontiguousarray(first, np.float32), "b": np.ascontiguousarray(second.T, np.float32)})[0]

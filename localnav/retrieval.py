import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def preprocess(bgr):
    # Match torchvision training: RGB, PIL bilinear resize, ImageNet normalization.
    resampling = getattr(Image, "Resampling", Image)
    if bgr.ndim == 3 and bgr.shape[2] == 3 and bgr.dtype == np.uint8:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = bgr[:, :, ::-1]
    image = Image.fromarray(rgb).resize((256, 256), resampling.BILINEAR)
    x = np.asarray(image, dtype=np.float32) / 255
    x = (x - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


class Encoder:
    def __init__(self, path, threads=2, *, spinning=True):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        if not spinning:
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        input_spec = self.session.get_inputs()[0]
        if input_spec.shape != [1, 3, 256, 256]:
            raise ValueError("Encoder input contract must be [1,3,256,256]")
        self.input_name = input_spec.name

    def __call__(self, bgr):
        value = self.session.run(None, {self.input_name: preprocess(bgr)})[0]
        if value.shape != (1, 512) or not np.isfinite(value).all():
            raise ValueError("Invalid encoder output")
        norm = np.linalg.norm(value, axis=1, keepdims=True)
        if np.any(norm < 1e-8):
            raise ValueError("Zero embedding")
        return np.ascontiguousarray(value / norm, dtype=np.float32)


BALANCE_FROM = 512       # Map pieces needed to balance 512 numbers. On a map of 66 pieces it helped some networks and hurt others.


def balance(fingerprints, strength=.2):
    """Centre and matrix that stop a few directions, shared by nearly every piece of one map, from ruling the search."""
    centre = fingerprints.mean(0)
    size, way = np.linalg.eigh(np.cov(fingerprints.T.astype(np.float64), bias=True))
    return centre.astype(np.float32), (way * (size.clip(0) + 1e-8) ** -strength).astype(np.float32)


def balanced(fingerprints, centre, matrix):
    out = (fingerprints - centre) @ matrix
    return np.ascontiguousarray(out / np.linalg.norm(out, axis=1, keepdims=True), dtype=np.float32)


class Retriever:
    def __init__(self, directory, drone_encoder):
        import faiss
        directory = Path(directory)
        self.metadata = json.loads((directory / "metadata.json").read_text())
        if digest(drone_encoder) != self.metadata["drone_sha256"]:
            raise ValueError("Index and drone encoder do not belong to the same export")
        self.index = faiss.read_index(str(directory / "satellite.faiss"))
        if self.index.d != 512 or self.index.ntotal != len(self.metadata["tiles"]) or not self.index.ntotal:
            raise ValueError("Empty or inconsistent FAISS index")
        self.encoder = Encoder(drone_encoder)
        self.balance = None
        if self.metadata.get("balanced"):
            with np.load(directory / "balance.npz") as saved:
                self.balance = saved["centre"], saved["matrix"]

    def search(self, frame, k=5):
        fingerprint = self.encoder(frame)
        if self.balance:
            fingerprint = balanced(fingerprint, *self.balance)
        scores, ids = self.index.search(fingerprint, min(k, self.index.ntotal))
        return [(self.metadata["tiles"][i], float(score)) for i, score in zip(ids[0], scores[0])]

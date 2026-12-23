import io
import random

import numpy as np
from PIL import Image
from locust import HttpUser, task, between, tag


def _make_test_image_bytes():
    """
    A flat solid-color image is unrealistically easy to compress/decode and
    doesn't exercise the model the way a real satellite tile does. Use random
    noise instead so JPEG decode + preprocessing + model forward pass are all
    representative of real traffic.
    """
    arr = (np.random.rand(224, 224, 3) * 255).astype("uint8")
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class APIUser(HttpUser):
    wait_time = between(0.1, 0.5)

    def on_start(self):
        # Pre-generate a small pool of distinct images so repeated requests
        # aren't all byte-identical, which is closer to real usage and avoids
        # any accidental caching effects being mistaken for real throughput.
        self.images = [_make_test_image_bytes() for _ in range(5)]

    def _post(self, path):
        img_bytes = random.choice(self.images)
        files = {"file": ("test.jpg", img_bytes, "image/jpeg")}
        # catch_response lets us mark the request as a failure based on the
        # response body/status explicitly, and report it correctly in
        # Locust's stats instead of silently counting a 200-with-error-body
        # as a success (the bug in the original server.py).
        with self.client.post(path, files=files, catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"{path} returned HTTP {resp.status_code}: {resp.text}")
                return
            data = resp.json()
            if data.get("status") != "success":
                resp.failure(f"{path} returned status={data.get('status')}: {data}")

    @tag("student")
    @task(3)
    def predict_student(self):
        # Weighted 3:1 vs teacher — in the paper's deployment the student is
        # the one meant to carry production traffic; the teacher endpoint is
        # exercised too so its latency/throughput under load is measurable
        # for the Table comparison, just at lower volume.
        self._post("/predict/student")

    @tag("teacher")
    @task(1)
    def predict_teacher(self):
        self._post("/predict/teacher")
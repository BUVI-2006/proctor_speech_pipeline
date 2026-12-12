import argparse
import base64
import hashlib
import io
import json
import os
import tarfile
import urllib.request
import zipfile

ORT_VERSION = "1.31.1"
SILERO_VERSION = "6.2.3"
ORT_FILES = [
    "dist/ort.wasm.min.mjs",
    "dist/ort-wasm-simd-threaded.mjs",
    "dist/ort-wasm-simd-threaded.wasm",
]
MODEL_MEMBER = "silero_vad/data/silero_vad.onnx"


class AssetFetcher:
    def __init__(self, dest):
        self.dest = dest
        self.manifest = {}

    def get(self, url):
        with urllib.request.urlopen(url, timeout=300) as r:
            return r.read()

    def sha256(self, data):
        return hashlib.sha256(data).hexdigest()

    def write(self, rel, data):
        path = os.path.join(self.dest, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return {"path": rel, "bytes": len(data), "sha256": self.sha256(data)}

    def ort(self):
        meta = json.loads(self.get(f"https://registry.npmjs.org/onnxruntime-web/{ORT_VERSION}"))
        tarball = self.get(meta["dist"]["tarball"])
        algo, expected = meta["dist"]["integrity"].split("-", 1)
        actual = base64.b64encode(hashlib.new(algo, tarball).digest()).decode()
        if actual != expected:
            raise SystemExit("onnxruntime-web tarball integrity check failed")
        tf = tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz")
        files = []
        for name in ORT_FILES:
            data = tf.extractfile(f"package/{name}").read()
            files.append(self.write("vendor/ort/" + os.path.basename(name), data))
        self.manifest["onnxruntimeWeb"] = {"version": ORT_VERSION, "source": meta["dist"]["tarball"], "integrityVerified": True, "files": files}

    def silero(self):
        meta = json.loads(self.get(f"https://pypi.org/pypi/silero-vad/{SILERO_VERSION}/json"))
        wheel = next(u for u in meta["urls"] if u["filename"].endswith(".whl"))
        data = self.get(wheel["url"])
        if self.sha256(data) != wheel["digests"]["sha256"]:
            raise SystemExit("silero-vad wheel sha256 check failed")
        model = zipfile.ZipFile(io.BytesIO(data)).read(MODEL_MEMBER)
        self.manifest["sileroVad"] = {
            "version": SILERO_VERSION,
            "source": wheel["url"],
            "integrityVerified": True,
            "file": self.write("models/silero_vad.onnx", model),
        }

    def run(self):
        self.ort()
        self.silero()
        with open(os.path.join(self.dest, "assets_manifest.json"), "w") as f:
            json.dump(self.manifest, f, indent=2)
        for key, value in self.manifest.items():
            print(key, value["version"], "verified" if value["integrityVerified"] else "")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", default=os.path.dirname(os.path.abspath(__file__)))
    AssetFetcher(p.parse_args().dest).run()

"""Collect the pinned browser interpreter and wheels before publishing."""
import concurrent.futures
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import tarfile
import time
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
PY = HERE / "node_modules/pyodide"
CACHE = HERE / ".runtime"
OUT = CACHE / "python"
OUT.mkdir(exist_ok=True, parents=True)
version = json.loads((PY / "package.json").read_text())["version"]
lock = json.loads((PY / "pyodide-lock.json").read_text())["packages"]
wanted = set()

def add(name):
    name = name.replace("_", "-")
    if name not in wanted:
        wanted.add(name)
        for dep in lock[name]["depends"]:
            add(dep)

for name in "numpy pandas scipy matplotlib scikit-learn pillow autograd lightgbm xgboost fastapi httpcore setuptools".split():
    add(name)
for item in ["pyodide.mjs", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json"]:
    shutil.copyfile(PY / item, OUT / item)

def download(url, digest, target):
    if target.exists() and sha256(target.read_bytes()).hexdigest() == digest:
        return
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=65) as response:
                payload = response.read()
            if sha256(payload).hexdigest() != digest:
                raise ValueError("文件校验失败 " + target.name)
            target.write_bytes(payload)
            return
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)

def collect(name):
    entry = lock[name]
    file = entry["file_name"]
    download(f"https://cdn.jsdelivr.net/pyodide/v{version}/full/{file}", entry["sha256"], OUT / file)

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(collect, sorted(wanted)))
# Pure Python extensions are extracted in memory in the worker.
pypi = "https://files.pythonhosted.org/packages/"
for file, digest in [
    ("c0/da/977ded879c29cbd04de313843e76868e6e13408a94ed6b987245dc7c8506/openpyxl-3.1.5-py2.py3-none-any.whl",
     "5282c12b107bffeef825f4617dc029afaf41d0ea60823bbb665ef3079dc79de2"),
    ("c1/8b/5fe2cc11fee489817272089c4203e679c63b570a5aaeb18d852ae3cbba6a/et_xmlfile-2.0.0-py3-none-any.whl",
     "7a91720bc756843502c3b7504c77b8fe44217c85c537d85037f0f536151b2caa")
]:
    download(pypi+file, digest, OUT / (Path(file).name.split("-")[0]+".zip"))
download(pypi+"c6/cb/18eeb235f833b726522d7ebed54f2278ce28ba9438e3135ab0278d9792a2/jieba-0.42.1.tar.gz",
         "055ca12f62674fafed09427f176506079bc135638a14e23e25be909131928db2", CACHE / "jieba.tar.gz")
with tarfile.open(CACHE / "jieba.tar.gz") as src, zipfile.ZipFile(OUT / "jieba.zip", "w", zipfile.ZIP_DEFLATED) as dst:
    for item in src:
        local = item.name.removeprefix("jieba-0.42.1/")
        if item.isfile() and ((local.startswith("jieba/") and (local.count("/")==1 or local.startswith("jieba/finalseg/"))) or local.startswith("LICENSE")) and ".." not in local:
            dst.writestr(local, src.extractfile(item).read())
print(f"Pyodide {version}, {len(wanted)} wheels ready")

"""
Diagnostic helper (changes nothing).  Run from the project folder:

    python diagnose.py            # full check (takes about 30 seconds)
    python diagnose.py --quick    # skip the stop-signal watch

It answers:
  1. Which Python / package versions are in use?
  2. Is port 8000 free?
  3. Can every compiled file of scikit-learn (and NumPy / SciPy) be loaded?
     If Windows Application Control blocks a file, its exact path is printed.
  4. Does the SVM model load, and does it predict?
  5. Does this terminal send stop signals (Ctrl+C / Ctrl+Break) to Python by itself?
     (That is what makes uvicorn print "Shutting down" right after startup.)
Only plain ASCII is printed so it also works in the Windows console.
"""

import importlib.machinery
import importlib.metadata
import importlib.util
import os
import platform
import signal
import socket
import struct
import sys
import time
import traceback
import warnings
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "models" / "plate_color_svm.joblib"
PORT = 8000
BLOCK_WORDS = ("application control", "blocked", "4551", "0xc0e90002", "policy")


def section(title):
    print("\n=== " + title + " ===")


# ----------------------------------------------------------------------
# 1) Versions
# ----------------------------------------------------------------------
def show_versions():
    section("1. Python and package versions")
    print("Python      :", sys.version.split()[0], f"({struct.calcsize('P') * 8}-bit)", "|", platform.platform())
    print("Executable  :", sys.executable)
    for name in ["numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "narwhals",
                 "ultralytics", "torch", "opencv-python", "fastapi", "uvicorn"]:
        try:
            print(f"{name:13s}:", importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:
            print(f"{name:13s}: (not installed)")
    print("The model was saved with scikit-learn 1.9.0 -> install exactly that version.")


# ----------------------------------------------------------------------
# 2) Port
# ----------------------------------------------------------------------
def check_port():
    section(f"2. Is port {PORT} free?")
    test = socket.socket()
    try:
        test.bind(("127.0.0.1", PORT))
        print(f"OK: port {PORT} is free.")
    except OSError as error:
        print(f"PROBLEM: cannot use port {PORT}: [{error.errno}] {error.strerror}")
        print("  (10048 = already in use by another program, 10013 = blocked/reserved by Windows)")
        print("  Try another port, for example: --port 8080")
    finally:
        test.close()


# ----------------------------------------------------------------------
# 3) Compiled files
# ----------------------------------------------------------------------
def find_extension_files(package):
    """List the compiled files (.pyd on Windows, .so elsewhere) of a package WITHOUT importing it."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        return []
    root = Path(list(spec.submodule_search_locations)[0])
    suffixes = sorted(importlib.machinery.EXTENSION_SUFFIXES, key=len, reverse=True)
    found = []
    for path in root.rglob("*"):
        for suffix in suffixes:
            if path.name.endswith(suffix) and path.is_file():
                relative = path.relative_to(root.parent).as_posix()
                module_name = relative[: -len(suffix)].replace("/", ".")
                found.append((module_name, path))
                break
    return sorted(found)


def try_load_file(module_name, path):
    """Load ONE compiled file directly. Returns None if fine, or the error text."""
    try:
        loader = importlib.machinery.ExtensionFileLoader(module_name, str(path))
        spec = importlib.util.spec_from_file_location(module_name, str(path), loader=loader)
        importlib.util.module_from_spec(spec)
        return None
    except BaseException as error:               # noqa: BLE001 - we want to report everything
        return f"{type(error).__name__}: {error}"


def check_compiled_files(packages=("sklearn", "numpy", "scipy")):
    section("3. Can the compiled files be loaded?  (blocked files are listed with their exact path)")
    blocked, failed, total = [], [], 0
    for package in packages:
        files = find_extension_files(package)
        total += len(files)
        for module_name, path in files:
            problem = try_load_file(module_name, path)
            if problem is None:
                continue
            if any(word in problem.lower() for word in BLOCK_WORDS):
                blocked.append((module_name, path, problem))
            else:
                failed.append((module_name, path, problem))
    print(f"Checked {total} compiled files in {', '.join(packages)}.")
    if not blocked and not failed:
        print("OK: every compiled file can be loaded.")
    for module_name, path, problem in blocked:
        print(f"\nBLOCKED BY WINDOWS POLICY: {module_name}\n  file : {path}\n  error: {problem}")
    for module_name, path, problem in failed:
        print(f"\nFAILED TO LOAD (other reason): {module_name}\n  file : {path}\n  error: {problem}")
    if blocked:
        print("\nWhat this means: Windows (Smart App Control / WDAC / AppLocker) refuses to load the")
        print("files above. This is not a Python or version problem. See the README, section")
        print("'Troubleshooting', for how to see the policy and what to do.")
    return blocked, failed


# ----------------------------------------------------------------------
# 4) The SVM model
# ----------------------------------------------------------------------
def check_model():
    section("4. Does the SVM model load and predict?")
    try:
        import joblib
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bundle = joblib.load(MODEL_PATH)
        version_warnings = [str(w.message).split(".")[0] for w in caught if "Version" in type(w.message).__name__]
        print("Model loaded:", MODEL_PATH.name)
        print("Version warnings:", "none" if not version_warnings else version_warnings[0] + " (install scikit-learn==1.9.0)")
        model = bundle["model"]
        mean_vector = model.named_steps["standardscaler"].mean_.reshape(1, -1)
        print("Classes:", [str(c) for c in model.classes_])
        print("Test prediction on an average feature vector:", model.predict(mean_vector)[0],
              "(technical check only, not a real plate)")
    except ImportError as error:
        print(f"PROBLEM: ImportError: {error}")
        print(f"  failing module: {error.name} | failing file: {error.path}")
        print("  chain of imports that led to it:")
        for frame in traceback.extract_tb(error.__traceback__):
            if "sklearn" in frame.filename or "joblib" in frame.filename:
                print(f"    {frame.filename} line {frame.lineno}")
    except Exception as error:                      # noqa: BLE001
        print(f"PROBLEM: {type(error).__name__}: {error}")


# ----------------------------------------------------------------------
# 5) Stop signals
# ----------------------------------------------------------------------
def watch_signals(seconds=15):
    section(f"5. Does this terminal send stop signals by itself?  (watching {seconds} s, do not press anything)")
    received = []
    names = {"SIGINT": "Ctrl+C", "SIGTERM": "terminate request", "SIGBREAK": "Ctrl+Break / console closing"}
    started = time.time()

    def handler(number, frame):
        received.append((round(time.time() - started, 1), signal.Signals(number).name))

    for name in names:
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, handler)
    time.sleep(seconds)
    if not received:
        print("OK: no stop signal arrived. The terminal is not stopping Python by itself.")
    for when, name in received:
        print(f"PROBLEM: {name} ({names[name]}) arrived after {when} s without you pressing anything.")
        print("  Uvicorn reacts to this exactly by printing 'Shutting down'.")
        print("  Run the server from plain Command Prompt (cmd.exe), not from an IDE or a script runner.")


if __name__ == "__main__":
    print("Project:", Path(__file__).resolve().parent, "| cwd:", os.getcwd())
    show_versions()
    check_port()
    check_compiled_files()
    check_model()
    if "--quick" not in sys.argv:
        watch_signals()
    print("\nDone. Nothing was changed.")

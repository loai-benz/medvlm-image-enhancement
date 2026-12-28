"""Allocate one fresh MRI Colab session locally, or verify its GPU on the VM."""
import argparse
import os
import re
import subprocess

GPU_ORDER = ("A100", "L4", "T4")
SESSIONS = ("mri-nine", "mri-transfer")


def identity():
    if not (os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_BACKEND_VERSION")):
        raise RuntimeError("Run primary inference on Colab and additional VLMs in a separate Colab session")
    device = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    name, _, driver = device.partition(",")
    if (len(device.splitlines()) != 1 or not driver.strip()
            or not any(re.search(rf"\b{gpu}\b", name) for gpu in GPU_ORDER)):
        raise RuntimeError("Expected one Colab GPU with a driver version (A100, L4 or T4)")
    return device


def _cli(*args):
    return subprocess.run(["colab", *args], text=True, capture_output=True, check=False)


def _sessions():
    response = _cli("sessions")
    if response.returncode:
        raise RuntimeError("Cannot check Colab assignments. Inspect 'colab sessions' before allocating.")
    lines = response.stdout.strip().splitlines()
    if lines == ["[colab] No active sessions found on server."]:
        return {}
    found = {}
    for line in lines:
        match = re.match(r"^\[([^]]+)\] .+? \| Hardware: ([^ |]+) \|", line)
        if match:
            name, hardware = match.groups()
            if name == "?" or name in found:
                raise RuntimeError("Ambiguous Colab assignment. Inspect 'colab sessions' before retrying.")
            found[name] = hardware
    if not found:
        raise RuntimeError("Unrecognized session status. Inspect 'colab sessions' before retrying.")
    return found


def allocate(session, resume_gpu=None):
    """Never replace a running MRI session or downgrade an existing protocol."""
    if session not in SESSIONS or (resume_gpu and resume_gpu not in GPU_ORDER):
        raise ValueError("Unknown MRI session or GPU")
    active = _sessions()
    if any(name in active for name in SESSIONS):
        raise RuntimeError("An MRI session already exists. Check 'colab sessions' and reconnect.")
    for gpu in (resume_gpu,) if resume_gpu else GPU_ORDER:
        print(f"Requesting {gpu} for {session}", flush=True)
        result = _cli("new", "-s", session, "--gpu", gpu)
        # A failed client call may still have created a billable runtime.
        current = _sessions()
        if result.returncode == 0:
            if current.get(session) != gpu:
                raise RuntimeError("Allocation was not verified. Inspect 'colab sessions' and nvidia-smi.")
            print(f"Confirmed {session} on {gpu}. Verify nvidia-smi inside the VM.")
            return gpu
        if current != active:
            raise RuntimeError("Assignments changed during allocation. Inspect 'colab sessions' before retrying.")
        message = result.stderr + "\n" + result.stdout
        if not (f"Backend rejected accelerator '{gpu}'" in message
                or re.search(r"Backend returned HTTP (502|503|504) while allocating", message)
                or "Allocation refused (precondition failed)" in message):
            raise RuntimeError("Unconfirmed Colab failure. Check authentication and 'colab sessions' before retrying.")
    raise RuntimeError("No requested GPU available. No CPU fallback. Check quota and capacity.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", choices=SESSIONS)
    parser.add_argument("--resume-gpu", choices=GPU_ORDER, help="Request only the previously locked GPU type")
    args = parser.parse_args()
    try:
        allocate(args.session, args.resume_gpu)
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

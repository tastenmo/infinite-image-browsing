#!/usr/bin/env python3
"""Background JoyCaption worker for photo libraries.

Captions images in small chunks through the IIB job API (title + caption, written to XMP
sidecars). The model only lives on the GPU while a chunk runs. Before each chunk the worker
waits until no other process uses the GPU, and it cancels the running chunk as soon as another
process appears, so the GPU stays usable for other work.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg"}


def log(message):
    print(time.strftime("%F %T"), message, flush=True)


def api(base, path, payload=None):
    request = urllib.request.Request(
        base + path, method="POST" if payload is not None else "GET",
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"content-type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=60) as response:
        return json.load(response)


def other_gpu_processes(own_pids):
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    pids = {int(line) for line in result.stdout.split() if line.strip().isdigit()}
    return pids - own_pids


def own_pids(service_pid):
    if not service_pid:
        return set()
    result = subprocess.run(["pgrep", "-P", str(service_pid)],
                            capture_output=True, text=True, check=False)
    return {service_pid, *(int(p) for p in result.stdout.split() if p.isdigit())}


def iib_pid(port):
    result = subprocess.run(["pgrep", "-f", f"app.py.*--port={port}"],
                            capture_output=True, text=True, check=False)
    pids = [int(p) for p in result.stdout.split() if p.isdigit() and int(p) != os.getpid()]
    return pids[0] if pids else None


def pending_images(root, handled):
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not d.endswith(".dtrashinfo"))
        for name in sorted(files):
            path = os.path.join(directory, name)
            if os.path.splitext(name)[1].lower() in EXTENSIONS and path not in handled:
                yield path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/data/digikam")
    parser.add_argument("--base", default="http://127.0.0.1:7888/infinite_image_browsing")
    parser.add_argument("--chunk", type=int, default=15)
    parser.add_argument("--state", default=str(Path.home() / ".local/state/iib-caption"))
    parser.add_argument("--idle-seconds", type=int, default=60)
    args = parser.parse_args()

    state = Path(args.state)
    state.mkdir(parents=True, exist_ok=True)
    done_file, failed_file, pause_file = state / "done.txt", state / "failed.txt", state / "pause"
    read = lambda file: set(file.read_text().splitlines()) if file.exists() else set()  # noqa: E731
    done, failed = read(done_file), read(failed_file)

    while True:
        if pause_file.exists():
            time.sleep(args.idle_seconds)
            continue
        service = iib_pid(args.base.split(":")[2].split("/")[0])
        own = own_pids(service)
        if other_gpu_processes(own):
            time.sleep(args.idle_seconds)
            continue
        chunk = []
        for path in pending_images(args.root, done | failed):
            chunk.append(path)
            if len(chunk) >= args.chunk:
                break
        if not chunk:
            log("nothing left to caption; sleeping")
            time.sleep(3600)
            continue
        try:
            job = api(args.base, "/db/ai/jobs", {
                "paths": chunk, "tasks": ["caption"], "caption_model": "joycaption",
                "check_anatomy": False, "reprocess": False, "write_sidecar": True,
            })
        except Exception as exc:  # server down or busy
            log(f"cannot start job: {exc}")
            time.sleep(args.idle_seconds)
            continue
        log(f"job {job['id']} started for {len(chunk)} images, first: {chunk[0]}")
        yielded = False
        while job["status"] in ("queued", "running"):
            time.sleep(5)
            if not yielded and (pause_file.exists() or other_gpu_processes(own_pids(iib_pid(
                    int(args.base.split(":")[2].split("/")[0]))))):
                log("GPU needed elsewhere; cancelling chunk")
                try:
                    api(args.base, f"/db/ai/jobs/{job['id']}/cancel", {})
                except Exception as exc:
                    log(f"cancel failed: {exc}")
                yielded = True
            try:
                job = api(args.base, f"/db/ai/jobs/{job['id']}")
            except Exception as exc:
                log(f"status failed: {exc}")
        statuses = {}
        for item in job["items"]:
            statuses.setdefault(item["path"], []).append(item["status"])
        ok, bad = [], []
        for path, values in statuses.items():
            if all(value in ("completed", "skipped") for value in values):
                ok.append(path)
            elif any(value == "failed" for value in values):
                bad.append(path)
        with done_file.open("a") as stream:
            stream.writelines(path + "\n" for path in ok)
        with failed_file.open("a") as stream:
            stream.writelines(path + "\n" for path in bad)
        done.update(ok)
        failed.update(bad)
        for item in job["items"]:
            if item["status"] == "failed":
                log(f"failed: {item['path']}: {item['error']}")
        log(f"job {job['id']} {job['status']}: {len(ok)} ok, {len(bad)} failed, "
            f"{len(done)} total done")
        time.sleep(5 if not yielded else args.idle_seconds)


if __name__ == "__main__":
    sys.exit(main())

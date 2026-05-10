"""Spawn N PoWM node di host yang sama untuk meniru "beberapa VM".

Pemakaian:
    python scripts/run_multinode.py --n 4 --duration 60
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--duration", type=int, default=45)
    p.add_argument("--base-port", type=int, default=9001)
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    stakes = [500, 1200, 2000, 3500, 600, 900, 4000, 1500]
    procs = []
    bootstrap_addr = None

    try:
        for i in range(args.n):
            port = args.base_port + i
            cmd = [sys.executable, "-m", "node.p2p_node",
                   "--id", f"v{i}", "--port", str(port),
                   "--stake", str(stakes[i % len(stakes)])]
            if bootstrap_addr:
                cmd += ["--bootstrap", bootstrap_addr]
            logf = open(root / f"artifacts/node_v{i}.log", "w")
            proc = subprocess.Popen(cmd, cwd=root,
                                    stdout=logf, stderr=subprocess.STDOUT)
            procs.append((proc, logf))
            print(f"started v{i} pid={proc.pid} port={port}")
            time.sleep(3 if i == 0 else 1)
            # Baca log node pertama untuk dapat multiaddr
            if i == 0:
                deadline = time.time() + 10
                while time.time() < deadline and bootstrap_addr is None:
                    time.sleep(0.5)
                    try:
                        text = (root / f"artifacts/node_v0.log").read_text()
                    except FileNotFoundError:
                        continue
                    for line in text.splitlines():
                        if "listening on" in line:
                            bootstrap_addr = line.split("listening on")[-1].strip()
                            print(f"bootstrap = {bootstrap_addr}")
                            break
                if bootstrap_addr is None:
                    raise RuntimeError("gagal menangkap multiaddr node-0")

        print(f"running {args.duration}s ...")
        time.sleep(args.duration)
    finally:
        for proc, logf in procs:
            try:
                proc.send_signal(signal.SIGINT)
            except Exception:
                pass
        for proc, logf in procs:
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            logf.close()
        print("all nodes stopped. logs -> artifacts/node_v*.log")


if __name__ == "__main__":
    (Path(__file__).resolve().parent.parent / "artifacts").mkdir(exist_ok=True)
    main()

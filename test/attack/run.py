#!/usr/bin/env python3
"""Run a binary on the files of the make_NAME.py scripts: run.py BINARY [NAME ...]

The files are made in build/attack. A run ends after 45 s of processor time (CPU=...), 400 s of time (LIMIT=...) or
beyond 8 GB (GB=...). Prints the outcome, seconds, processor seconds, peak memory and what the program complained of.
An error in the program's own words is fine. Fails if a run crashes, hangs or takes too much memory.
On a busy machine use a binary with a longer time limit of its own: -DEMIPDF_TIMEOUT_SECONDS=3000."""

import glob
import json
import os
import resource
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, "..", "..", "build", "attack")
LIMIT = float(os.environ.get("LIMIT", 400))
CPU = int(os.environ.get("CPU", 45))
GB = float(os.environ.get("GB", 8))
SIDE = os.environ.get("SIDE", "1000")


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (CPU, CPU + 2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run(binary, pdf, pages=("1",)):
    prefix = pdf[:-4] + "." + os.path.basename(binary)
    start = time.time()
    proc = subprocess.Popen(
        [binary, pdf, SIDE, prefix, *pages], stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=limits
    )
    timer = threading.Timer(LIMIT, proc.kill)
    timer.start()
    large = []

    def watch():
        while proc.returncode is None and not large:
            try:
                with open("/proc/%d/statm" % proc.pid) as f:
                    if int(f.read().split()[1]) * 4096 > GB * 2**30:
                        large.append(True)
                        proc.kill()
            except (OSError, IndexError, ValueError):
                return
            time.sleep(0.05)

    threading.Thread(target=watch, daemon=True).start()
    texts = [b"", b""]
    reader = threading.Thread(target=lambda: texts.__setitem__(1, proc.stderr.read()))
    reader.start()
    texts[0] = proc.stdout.read()
    reader.join()
    _, status, use = os.wait4(proc.pid, 0)
    proc.returncode = 0
    timer.cancel()
    seconds = time.time() - start
    code = os.waitstatus_to_exitcode(status)
    lines = [json.loads(l) for l in texts[0].decode("utf-8", "replace").splitlines() if l.startswith("{")]
    last = next((l for l in reversed(lines) if l.get("paso") in ("pagina", "abrir")), {})
    if large:
        state = "MEMORY"
    elif seconds >= LIMIT or code in (-signal.SIGXCPU, -signal.SIGKILL):
        state = "HANG"
    elif code < 0:
        state = "CRASH " + signal.Signals(-code).name
    elif code:
        state = "EXIT %d" % code
    else:
        state = last.get("error", "ok")
    for path in glob.glob(glob.escape(prefix) + "_p*.ppm"):
        if not os.environ.get("KEEP"):
            os.remove(path)
    return (
        state,
        seconds,
        use.ru_utime + use.ru_stime,
        use.ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1024),
        texts[1].decode("utf-8", "replace"),
    )


def main():
    binary = os.path.abspath(sys.argv[1])
    names = sys.argv[2:] or sorted(os.path.basename(p)[5:-3] for p in glob.glob(os.path.join(HERE, "make_*.py")))
    os.makedirs(TMP, exist_ok=True)
    bad = []
    for name in names:
        pdf = os.path.join(TMP, name + ".pdf")
        script = os.path.join(HERE, "make_%s.py" % name)
        if not os.path.exists(pdf) or os.path.getmtime(pdf) < os.path.getmtime(script):
            subprocess.run([sys.executable, script, pdf], check=True)
        state, seconds, cpu, peak, err = run(binary, pdf)
        print(
            "%-26s %-14s %7.2f s %8.2f cpu %7.0f MB  %6.0f KB  %s"
            % (name, state, seconds, cpu, peak, os.path.getsize(pdf) / 1024, " ".join(err.split())[:160]),
            flush=True,
        )
        if state.startswith(("MEMORY", "HANG", "CRASH", "EXIT")):
            bad.append(name)
    if bad:
        sys.exit("failed: " + " ".join(bad))


if __name__ == "__main__":
    main()

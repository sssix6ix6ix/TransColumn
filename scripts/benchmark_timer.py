"""Measure one file conversion in isolation from the fixture generator."""
import subprocess
import sys
import tempfile

# Linux wait4 can include the parent's resident set at fork, even after exec.
# Fork from a fresh, single-threaded interpreter without the Arrow data or imports.
TIMER = """
import os, sys, time
start = time.perf_counter()
pid = os.fork()
if not pid:
    os.dup2(int(sys.argv[1]), 1)
    os.execv(sys.argv[2], sys.argv[2:])
_, status, usage = os.wait4(pid, 0)
elapsed = time.perf_counter() - start
if status:
    sys.exit(1)
print(elapsed, usage.ru_utime + usage.ru_stime, usage.ru_maxrss)
"""


def measure(command, output, decision=None, *, conversion_timer=False):
    # The worker may print more decisions than a pipe holds before wait4 returns.
    orc_timer = "orc-to-parquet" in command
    with tempfile.TemporaryFile() as log, tempfile.TemporaryFile() as stats:
        proc = subprocess.run([sys.executable, "-S", "-c", TIMER, str(log.fileno()), *command],
                              pass_fds=(log.fileno(),), stdout=subprocess.PIPE, stderr=stats if orc_timer else None)
        if proc.returncode:
            stats.seek(0)
            sys.stderr.buffer.write(stats.read())
            raise subprocess.CalledProcessError(proc.returncode, command)
        elapsed, cpu, rss = proc.stdout.split()
        sample = dict(seconds=float(elapsed), cpu_seconds=float(cpu),
                      peak_rss_bytes=int(rss) * (1 if sys.platform == "darwin" else 1024),
                      output_bytes=output.stat().st_size)
        if conversion_timer or decision:
            log.seek(0)
            lines = log.read().splitlines()
            if conversion_timer:
                sample["conversion_seconds"] = float(lines[-1].removeprefix(b"seconds "))
            if decision and lines[:-1] != [f"0 country {decision}".encode()]:
                raise ValueError(f"{command}: unexpected path {lines}")
        if orc_timer:
            stats.seek(0)
            values = dict(item.split("=") for item in stats.read().decode().split())
            sample.update(reused_bytes=int(values["reused_bytes"]), length_seconds=float(values["length_seconds"]))
        return sample

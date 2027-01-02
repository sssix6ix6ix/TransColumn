"""Run the verified release benchmarks and build an offline HTML report."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "target/benchmarks"


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def measure(script, flag, runs):
    print(f"Running {script} {flag} {runs}", flush=True)
    output = command(sys.executable, ROOT / "scripts" / script, flag, str(runs))
    return [json.loads(line) for line in output.splitlines() if line.startswith("{")]


def series(samples, runs):
    if len(samples) != runs:
        raise ValueError(f"Expected {runs} samples, got {len(samples)}")
    keys = samples[0].keys()
    if not keys & {"seconds", "conversion_seconds"}:
        raise ValueError("Missing timer")
    for sample in samples:
        if sample.keys() != keys or any(not math.isfinite(v) or v < 0 for v in sample.values()):
            raise ValueError(f"Invalid sample: {sample}")
        if sample.get("seconds") == 0 or sample.get("conversion_seconds") == 0:
            raise ValueError("Invalid elapsed time")
    median = {key: statistics.median(s[key] for s in samples) for key in keys}
    return dict(median=median, samples=samples)


def comparison(suite, title, records, runs, tools, **criteria):
    """Only compare the expected paths on identical inputs, independent of log order."""
    variants = {}
    inputs = None
    for record in records:
        if not all(record.get(k) == v for k, v in criteria.items()):
            continue
        tool = record.get("tool", record.get("mode"))
        params = {k: v for k, v in record.items() if k not in ("tool", "mode", "samples", "median")}
        if tool in variants or (inputs is not None and params != inputs):
            raise ValueError(f"{suite}: duplicate or mismatched input for {tool}")
        inputs = params
        variants[tool] = series(record["samples"], runs)
    if set(variants) != set(tools):
        raise ValueError(f"{suite} {title}: expected {tools}, got {list(variants)}")
    timers = [{"seconds", "conversion_seconds"} & s["median"].keys() for s in variants.values()]
    if any(t != timers[0] for t in timers) or inputs["rows"] <= 0:
        raise ValueError(f"{suite} {title}: mismatched timers or invalid row count")
    return dict(suite=suite, title=title, input=inputs, tools={k: variants[k] for k in tools})


def vortex_cases(vortex, runs):
    for case, title in [("table", "Таблица"), ("compact", "Битовый флаг"), ("hash", "Хеш")]:
        yield comparison("compression", title, vortex, runs, ["auto", "flat", "stock"], case=case)
    yield comparison("packed", "Две страны · 1 бит на код", [r for r in vortex if "tool" in r],
                     runs, ["packed", "u32", "stock"])
    # The RunEnd script emits both timers in one record instead of one record per tool.
    codes = []
    for record in vortex:
        if "run_length" in record:
            for tool, times in record["seconds"].items():
                codes.append(dict(tool=tool, rows=record["rows"], run_length=record["run_length"],
                                  packed_share=record["packed_share"],
                                  samples=[dict(conversion_seconds=t) for t in times]))
    for length in (16, 256, 4096):
        for share in (0, 0.5, 1):
            yield comparison("run_end", f"Серия {length} · упаковка {share:.0%}", codes, runs,
                             ["auto", "arrow"], run_length=length, packed_share=share)


def codec_sample(line):
    # The Linux examples report milliseconds per conversion and VmHWM in KiB.
    stats = dict(field.split("=") for field in line.split() if "=" in field)
    sample = dict(conversion_seconds=float(stats["wall_ms"]) / 1000,
                  cpu_seconds=float(stats["cpu_ms"]) / 1000, peak_rss_bytes=int(stats["peak"]) * 1024)
    if "output" in stats:
        sample["output_bytes"] = int(stats["output"])
    if "patches" in stats:
        sample["patches"] = int(stats["patches"])
    return sample


def linux_cases(runs):
    lance = measure("lance-delta-check.py", "--runs", runs)
    yield comparison("lance", "Flat · Int32", lance, runs, ["direct", "full"])
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "transcolumn", "--features", "fsst,alp",
                    "--example", "fsst", "--example", "alp"], cwd=ROOT, check=True)
    for suite, title, tools, args in [
        ("fsst", "Совместимые таблицы", ["shared", "full"], []),
        ("fsst", "Конфликт кодов", ["split", "conflict"], []),
        ("alp", "Целые числа", ["direct", "full"], ["integers"]),
        ("alp", "Шаг 0,25", ["direct", "full"], ["quarters"]),
    ]:
        samples = {tool: [] for tool in tools}
        for i in range(runs):
            for tool in (reversed(tools) if i % 2 else tools):
                line = command(ROOT / "target/release/examples" / suite, tool, *args)
                samples[tool].append(codec_sample(line))
        yield dict(suite=suite, title=title, input=dict(rows=131072),
                   tools={tool: series(data, runs) for tool, data in samples.items()})


def cpu_model():
    if sys.platform == "darwin":
        return command("sysctl", "-n", "machdep.cpu.brand_string")
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.machine()


def collect(runs, linux, profile, datasets):
    from benchmark_matrix import matrix

    packages = ["duckdb", "pyarrow", "polars", "datafusion", "vortex-data"] + (["pylance"] if linux else [])
    system = f"macOS {platform.mac_ver()[0]}" if sys.platform == "darwin" else platform.system()
    info = dict(commit=command("git", "rev-parse", "HEAD"), dirty=bool(command("git", "status", "--porcelain")),
                system=f"{system} {platform.machine()}", python=platform.python_version(), cpu=cpu_model(),
                rust=command("rustc", "--version"), packages={p: version(p) for p in packages}, runs=runs,
                profile=profile, protocol=1)
    examples = ["--example", "run_end"] if profile != "smoke" else []
    subprocess.run(["cargo", "build", "--locked", "--release", "--features", "ipc,vortex", "--bin", "transcolumn",
                    "--example", "arrow_rewrite", *examples], cwd=ROOT, check=True)
    cases = []
    for suite, title, params, samples in matrix(profile, runs, datasets):
        records = [dict(tool=tool, samples=values, **params) for tool, values in samples.items()]
        cases.append(comparison(suite, title, records, runs, list(samples)))
    if linux:
        cases.extend(linux_cases(runs))
    if profile != "smoke":
        cases.extend(vortex_cases(measure("run-end-check.py", "--all-runs", runs), runs))
    for case in cases:
        case["category"] = ("internal" if case["suite"] in {"compression", "packed", "run_end", "fsst", "alp"}
                            else "external")
    info["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return dict(info=info, cases=cases)


def add_history(report, previous):
    """Keep the last 30 comparable successes; never merge different inputs or environments."""
    info = report["info"]
    stable = {key: value for key, value in info.items() if key not in ("timestamp", "commit", "dirty")}
    layout = [(case["suite"], case["title"], case["input"], list(case["tools"])) for case in report["cases"]]
    history = []
    if previous.is_file():
        old = json.loads(previous.read_text(encoding="utf-8"))
        if (all(old["info"].get(k) == v for k, v in stable.items()) and
                [(c["suite"], c["title"], c["input"], list(c["tools"])) for c in old["cases"]] == layout):
            history = old.get("history", [])[-29:]
    medians = [{tool: data["median"] for tool, data in case["tools"].items()} for case in report["cases"]]
    history.append(dict(commit=info["commit"], dirty=info["dirty"], timestamp=info["timestamp"], medians=medians))
    report["history"] = history


def summary(report):
    lines = [f"## TransColumn · медианы, мс · повторов: {report['info']['runs']}", "",
             "Сценарий | Таймер | Варианты", "--- | --- | ---"]
    for case in report["cases"]:
        tools = case["tools"]
        process = "conversion_seconds" not in next(iter(tools.values()))["median"]
        key = "seconds" if process else "conversion_seconds"
        timer = "Процесс" if process else "Преобразование"
        values = [f"`{tool}` {s['median'][key]*1000:.3f}" for tool, s in tools.items()]
        lines.append(f"`{case['suite']}` {case['title']} | {timer} | {' · '.join(values)}")
    return "\n".join(lines) + "\n\n"


def publish(report, output):
    data = json.dumps(report, ensure_ascii=False, allow_nan=False)
    template = Path(__file__).with_name("benchmark_report.html").read_text(encoding="utf-8")
    html = template.replace("__REPORT_JSON__", data.replace("<", r"\u003c"))
    # A failed run must not truncate the last working offline report.
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        staged = Path(temp)
        (staged / "index.html").write_text(html, encoding="utf-8")
        (staged / "results.json").write_text(data + "\n", encoding="utf-8")
        for name in ("results.json", "index.html"):
            os.replace(staged / name, output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5, help="samples after warmup (default: 5)")
    parser.add_argument("--linux-experiments", action="store_true", help="include Lance, FSST and ALP")
    parser.add_argument("--profile", choices=["smoke", "standard", "extended", "release"], default="standard")
    parser.add_argument("--dataset", action="append", type=Path, default=[], help="local Parquet input for streaming comparisons")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.linux_experiments and sys.platform != "linux":
        parser.error("--linux-experiments requires Linux /proc")
    if args.profile == "smoke" and (args.linux_experiments or args.dataset):
        parser.error("smoke is a fixed short matrix")
    if any(not p.is_file() for p in args.dataset):
        parser.error("--dataset requires a readable local Parquet file")
    output = OUTPUT if args.profile == "standard" else OUTPUT.with_name(f"benchmarks-{args.profile}")
    report = collect(args.runs, args.linux_experiments, args.profile, args.dataset)
    add_history(report, output / "results.json")
    publish(report, output)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(summary(report))
    print(output / "index.html")

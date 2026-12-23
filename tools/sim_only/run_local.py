"""Run each test against a new, isolated ArduCopter SITL process, with synthetic camera input."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from tools.sitl_full_mission_test import ALL_SCENARIOS, run_sitl_scenarios


def isolated(simulator, defaults, scenario, port, log):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, log.open("wb") as stream:
        shutil.copyfile(defaults, Path(tmp) / "copter.parm")
        cmd = [str(simulator.resolve()), "-M", "quad", "--defaults", "copter.parm",
               "--speedup", "1.5", "--home", "-35.363261,149.165230,584,0",
               "--serial0", f"udpclient:127.0.0.1:{port}", "--serial1", "none",
               "--serial2", "none", "-I", str(port % 100)]
        sim = subprocess.Popen(cmd, cwd=tmp, stdout=stream, stderr=subprocess.STDOUT)
        try:
            return run_sitl_scenarios(f"udp:127.0.0.1:{port}", scenario)["outcomes"][0]
        finally:
            if sim.poll() is None:
                sim.terminate()
                sim.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulator", type=Path)
    parser.add_argument("defaults", type=Path)
    parser.add_argument("--base-port", type=int, default=14760, help="First loopback UDP port for this run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenario", nargs="+", choices=ALL_SCENARIOS, default=ALL_SCENARIOS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"simulator_sha256": hashlib.sha256(args.simulator.read_bytes()).hexdigest(),
              "defaults_sha256": hashlib.sha256(args.defaults.read_bytes()).hexdigest(), "outcomes": []}
    for scenario in args.scenario:
        try:
            row = isolated(args.simulator, args.defaults, scenario, args.base_port + ALL_SCENARIOS.index(scenario),
                           args.out / f"{scenario}.log")
        except Exception as exc:
            row = dict(scenario=scenario, passed=False, error=str(exc))
        print(row, flush=True)
        report["outcomes"].append(row)
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return int(any(not row["passed"] for row in report["outcomes"]))


if __name__ == "__main__":
    raise SystemExit(main())

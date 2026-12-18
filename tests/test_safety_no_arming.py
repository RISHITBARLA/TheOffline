"""Keep launch packets confined to the operator path. Forbid actuator and RC overrides."""

from __future__ import annotations

import ast
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {".git", ".venv", ".venv-gpu", "venv", "env", "__pycache__", "tests", "logs", "results", "models"}

# Exact-path allow-list ONLY for localhost SITL helpers in tools/sim_only/.
# Runtime folders (core, flight, mission, navigation, vision, main.py) MUST NEVER appear here.
ALLOWED_SIM_ONLY_FILES = frozenset(
    {
        "tools/sim_only/sitl_helper.py",
    }
)

FORBIDDEN_IDENTIFIERS = {
    "MAV_CMD_COMPONENT_ARM_DISARM",
    "MAV_CMD_NAV_TAKEOFF",
    "MAV_CMD_NAV_TAKEOFF_LOCAL",
    "MAV_CMD_DO_MOTOR_TEST",
    "MAV_CMD_DO_SET_SERVO",
    "MAV_CMD_DO_SET_ACTUATOR",
    "arducopter_arm",
    "arducopter_disarm",
    "rc_channels_override_send",
    "set_servo",
}

FORBIDDEN_NUMERIC_COMMANDS = {
    400: "MAV_CMD_COMPONENT_ARM_DISARM",
    22: "MAV_CMD_NAV_TAKEOFF",
    24: "MAV_CMD_NAV_TAKEOFF_LOCAL",
    209: "MAV_CMD_DO_MOTOR_TEST",
    183: "MAV_CMD_DO_SET_SERVO",
    187: "MAV_CMD_DO_SET_ACTUATOR",
}

FORBIDDEN_FUNCTION_OR_METHOD_NAMES = {
    "arm",
    "arm_vehicle",
    "arm_and_takeoff",
    "sitl_arm",
    "sitl_takeoff",
    "takeoff",
    "disarm_in_air",
    "motor_test",
}

SIM_ONLY_IMPORT_ALLOWED_PREFIXES = ("tools/sim_only/", "tools/sitl_")

LAUNCH_IDS = {"MAV_CMD_COMPONENT_ARM_DISARM": 400, "MAV_CMD_NAV_TAKEOFF": 22}
LAUNCH_CALLERS = {
    "send_web_launch_command": ("flight/movement_controller.py", "request_web_launch"),
    "request_web_launch": ("mission/web_launch.py", "tick"),
}


def _iter_runtime_python_files(root: Path = REPO_ROOT) -> list[Path]:
    files: list[Path] = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        files.extend(Path(folder) / name for name in names if name.endswith(".py"))
    return sorted(files)


def scan_python_sources(
    files: Iterable[Path],
    base_root: Path = REPO_ROOT,
    allowed_sim_paths: frozenset[str] = ALLOWED_SIM_ONLY_FILES,
) -> list[str]:
    """Scan Python source files and return human-readable safety violations."""
    for allowed in allowed_sim_paths:
        if not allowed.startswith("tools/sim_only/"):
            raise AssertionError(f"Non-sim_only path '{allowed}' cannot be allow-listed!")

    violations: list[str] = []
    for py_file in files:
        rel_path = py_file.relative_to(base_root).as_posix()
        if rel_path in allowed_sim_paths:
            continue

        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        # Permit only the two constant definitions and their use inside the
        # fixed-packet sender. All other checks still cover that entire file.
        launch_refs: set[ast.AST] = set()
        if rel_path == "flight/pixhawk_connection.py":
            for stmt in tree.body:
                if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Constant)
                        and stmt.targets[0].id in LAUNCH_IDS and stmt.value.value == LAUNCH_IDS[stmt.targets[0].id]):
                    launch_refs.add(stmt.targets[0])
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            for ref in ast.walk(fn):
                if (rel_path == "flight/pixhawk_connection.py" and fn.name == "send_web_launch_command"
                        and isinstance(ref, ast.Name) and ref.id in LAUNCH_IDS):
                    launch_refs.add(ref)
                if isinstance(ref, ast.Attribute) and LAUNCH_CALLERS.get(ref.attr) == (rel_path, fn.name):
                    launch_refs.add(ref)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "sim_only" in alias.name and not rel_path.startswith(SIM_ONLY_IMPORT_ALLOWED_PREFIXES):
                        violations.append(
                            f"{rel_path}:{node.lineno}: forbidden import of sim_only ('{alias.name}')"
                        )

            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "sim_only" in mod and not rel_path.startswith(SIM_ONLY_IMPORT_ALLOWED_PREFIXES):
                    violations.append(
                        f"{rel_path}:{node.lineno}: forbidden import from sim_only ('{mod}')"
                    )

            elif isinstance(node, ast.Name) and node.id in FORBIDDEN_IDENTIFIERS and node not in launch_refs:
                violations.append(f"{rel_path}:{node.lineno}: forbidden identifier '{node.id}'")

            elif isinstance(node, ast.Attribute) and node.attr in LAUNCH_CALLERS and node not in launch_refs:
                violations.append(f"{rel_path}:{node.lineno}: unauthorized launch path '{node.attr}'")

            elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_IDENTIFIERS:
                violations.append(f"{rel_path}:{node.lineno}: forbidden attribute '{node.attr}'")

            elif isinstance(node, ast.FunctionDef) and node.name in FORBIDDEN_FUNCTION_OR_METHOD_NAMES:
                violations.append(f"{rel_path}:{node.lineno}: forbidden function '{node.name}'")

            elif isinstance(node, ast.Call):
                func = node.func
                call_name = (
                    func.attr
                    if isinstance(func, ast.Attribute)
                    else (func.id if isinstance(func, ast.Name) else "")
                )
                if call_name in FORBIDDEN_FUNCTION_OR_METHOD_NAMES:
                    violations.append(f"{rel_path}:{node.lineno}: forbidden call '{call_name}()'")

                # Inspect command_long_send / command_int_send numeric command IDs
                if call_name in {"command_long_send", "command_int_send"}:
                    cmd_arg = None
                    if len(node.args) >= 3:
                        cmd_arg = node.args[2]
                    else:
                        for kw in node.keywords:
                            if kw.arg == "command":
                                cmd_arg = kw.value
                                break
                    if isinstance(cmd_arg, ast.Constant) and isinstance(cmd_arg.value, int):
                        if cmd_arg.value in FORBIDDEN_NUMERIC_COMMANDS:
                            cmd_label = FORBIDDEN_NUMERIC_COMMANDS[cmd_arg.value]
                            violations.append(
                                f"{rel_path}:{node.lineno}: forbidden MAVLink command {cmd_arg.value} ({cmd_label})"
                            )

                # Ensure heartbeat_send never sends MAV_MODE_FLAG_SAFETY_ARMED
                if call_name == "heartbeat_send":
                    for arg in list(node.args) + [kw.value for kw in node.keywords]:
                        for sub in ast.walk(arg):
                            if isinstance(sub, ast.Name) and sub.id == "MAV_MODE_FLAG_SAFETY_ARMED":
                                violations.append(
                                    f"{rel_path}:{node.lineno}: MAV_MODE_FLAG_SAFETY_ARMED used in heartbeat_send"
                                )

    return violations


class SafetyNoArmingTest(unittest.TestCase):
    """AST-level checks on the operator-only launch path and runtime motor control."""

    def test_no_unapproved_arming_or_takeoff_code_paths(self) -> None:
        runtime_files = _iter_runtime_python_files(REPO_ROOT)
        self.assertGreater(len(runtime_files), 0, "Expected runtime Python files to scan.")
        violations = scan_python_sources(runtime_files, base_root=REPO_ROOT)
        self.assertEqual(
            violations,
            [],
            "Safety rule violation(s) found:\n" + "\n".join(violations),
        )

    def test_no_launch_shortcuts_even_in_packet_sender_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "flight" / "pixhawk_connection.py"
            path.parent.mkdir()
            for code in ("send(MAV_CMD_COMPONENT_ARM_DISARM)", "send(MAV_CMD_NAV_TAKEOFF)",
                         "mav.command_long_send(1, 1, 400)", "controller.request_web_launch('arm', snap)",
                         "conn.send_web_launch_command('arm')", "mav.rc_channels_override_send()"):
                with self.subTest(code=code):
                    path.write_text(code, encoding="utf-8")
                    self.assertTrue(scan_python_sources([path], base_root=root))

    def test_sim_only_helper_fails_scan_in_runtime_folders(self) -> None:
        sim_helper = REPO_ROOT / "tools" / "sim_only" / "sitl_helper.py"
        self.assertTrue(sim_helper.is_file(), "Expected tools/sim_only/sitl_helper.py to exist.")

        for forbidden_rel in ("flight/sitl_helper.py", "mission/sitl_helper.py", "main.py"):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_root = Path(tmp)
                dest = tmp_root / forbidden_rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sim_helper, dest)

                violations = scan_python_sources([dest], base_root=tmp_root)
                self.assertGreater(
                    len(violations),
                    0,
                    f"Expected arming/takeoff scanner to FAIL if sim_only helper is placed at {forbidden_rel}",
                )

    def test_importing_sim_only_from_runtime_fails_scan(self) -> None:
        for forbidden_rel in ("flight/bad.py", "mission/bad.py", "main.py"):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_root = Path(tmp)
                dest = tmp_root / forbidden_rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text("from tools.sim_only.sitl_helper import prepare_sitl_hover\n", encoding="utf-8")

                violations = scan_python_sources([dest], base_root=tmp_root)
                self.assertGreater(
                    len(violations),
                    0,
                    f"Expected scanner to FAIL when importing sim_only in {forbidden_rel}",
                )


if __name__ == "__main__":
    unittest.main()

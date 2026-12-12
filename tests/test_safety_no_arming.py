"""Non-negotiable safety test: fail if any arming, takeoff, or motor/PWM code exists.

Safety Rules enforced:
1. The Pi never controls motors, ESCs, or PWM directly.
2. The software must NEVER arm the aircraft and must NEVER take off on its own.
   There must be no code path that arms.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", "tests", "logs", "results", "models"}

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
    "takeoff",
    "disarm_in_air",
    "motor_test",
}


def _iter_runtime_python_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*.py")):
        rel_parts = set(path.relative_to(REPO_ROOT).parts)
        if rel_parts & SKIP_DIRS:
            continue
        files.append(path)
    return files


class SafetyNoArmingTest(unittest.TestCase):
    """AST-level check verifying no arming, takeoff, or motor control exists."""

    def test_no_arming_or_takeoff_code_paths(self) -> None:
        violations: list[str] = []
        runtime_files = _iter_runtime_python_files()
        self.assertGreater(len(runtime_files), 0, "Expected runtime Python files to scan.")

        for py_file in runtime_files:
            rel_path = py_file.relative_to(REPO_ROOT).as_posix()
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))

            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id in FORBIDDEN_IDENTIFIERS:
                    violations.append(f"{rel_path}:{node.lineno}: forbidden identifier '{node.id}'")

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

        self.assertEqual(
            violations,
            [],
            "Safety rule violation(s) found:\n" + "\n".join(violations),
        )


if __name__ == "__main__":
    unittest.main()

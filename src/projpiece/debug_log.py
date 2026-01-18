"""Debug logging for full observability."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any


class DebugLogger:
    """Logs detailed debug info to a file for each run."""

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)

        # Create timestamped log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"game_{timestamp}.log"
        self.file = open(self.log_file, "w", encoding="utf-8")

        self._write_header()

    def _write_header(self):
        self.file.write("=== Game Debug Log ===\n")
        self.file.write(f"Started: {datetime.now().isoformat()}\n")
        self.file.write(f"{'=' * 60}\n\n")
        self.file.flush()

    def _timestamp(self) -> str:
        return datetime.now().strftime("%H:%M:%S.%f")[:-3]

    def _write(self, category: str, message: str, data: Any = None):
        self.file.write(f"[{self._timestamp()}] [{category}] {message}\n")
        if data is not None:
            if isinstance(data, str):
                # Indent multiline strings
                indented = "\n".join(f"  {line}" for line in data.split("\n"))
                self.file.write(f"{indented}\n")
            else:
                # JSON for structured data
                try:
                    formatted = json.dumps(data, indent=2, default=str)
                    indented = "\n".join(f"  {line}" for line in formatted.split("\n"))
                    self.file.write(f"{indented}\n")
                except Exception:
                    self.file.write(f"  {data}\n")
        self.file.write("\n")
        self.file.flush()

    def section(self, title: str):
        """Start a new section."""
        self.file.write(f"\n{'─' * 60}\n")
        self.file.write(f"  {title}\n")
        self.file.write(f"{'─' * 60}\n\n")
        self.file.flush()

    def round_start(self, round_num: int):
        """Log round start."""
        self.file.write(f"\n{'═' * 60}\n")
        self.file.write(f"  ROUND {round_num}\n")
        self.file.write(f"{'═' * 60}\n\n")
        self.file.flush()

    def state(self, label: str, xml_state: str):
        """Log game state."""
        self._write("STATE", label, xml_state[:2000] + "..." if len(xml_state) > 2000 else xml_state)

    def state_full(self, label: str, xml_state: str):
        """Log full game state (no truncation)."""
        self._write("STATE", label, xml_state)

    def llm_request(self, phase: str, prompt: str, model: str):
        """Log LLM request."""
        self._write("LLM_REQ", f"Phase: {phase}, Model: {model}")
        self._write("PROMPT", "Request prompt:", prompt)

    def llm_response(self, phase: str, parts: list):
        """Log LLM response parts."""
        for i, part in enumerate(parts):
            if hasattr(part, "function_call") and part.function_call:
                fc = part.function_call
                self._write("LLM_TOOL", f"Function call: {fc.name}", dict(fc.args) if fc.args else None)
            elif hasattr(part, "text") and part.text:
                is_thought = bool(getattr(part, "thought", False))
                label = "LLM_THOUGHT" if is_thought else "LLM_TEXT"
                self._write(label, f"Response part {i}:", part.text)

    def tool_result(self, tool_name: str, result: Any):
        """Log tool result."""
        self._write("TOOL_RESULT", f"Tool: {tool_name}", result)

    def sigil(self, phase: str, sigil_type: str, content: str, parent_tag: str = None):
        """Log sigil processing."""
        extra = f" (parent: {parent_tag})" if parent_tag else ""
        self._write("SIGIL", f"Phase: {phase}, Type: {sigil_type}{extra}", content)

    def sigil_result(self, hints: list, tasks: list, auto_count: int = 0):
        """Log sigil processing results."""
        self._write("SIGIL_RESULT", f"Hints: {len(hints)}, Tasks: {len(tasks)}, Auto: {auto_count}", {
            "hints": hints,
            "tasks": tasks,
        })

    def patch_ops(self, ops: list):
        """Log patch operations."""
        self._write("PATCH_OPS", f"Operations: {len(ops)}", ops)

    def patch_result(self, success: bool, changes: list = None, error: str = None, warnings: list = None):
        """Log patch result."""
        self._write("PATCH_RESULT", f"Success: {success}", {
            "changes": [str(c) for c in changes] if changes else [],
            "error": error,
            "warnings": warnings,
        })

    def action_tree(self, dsl: str):
        """Log action tree DSL."""
        self._write("ACTION_TREE", "Generated DSL:", dsl)

    def enemy_actions(self, actions: dict):
        """Log enemy planned actions."""
        self._write("ENEMY_ACTIONS", "Planned actions:", actions)

    def player_selection(self, char_id: str, chosen: list, auto: bool = False):
        """Log player action selection."""
        method = "auto-selected" if auto else "player-selected"
        self._write("SELECTION", f"{char_id} ({method}):", " > ".join(chosen))

    def action_resolve(self, actor: str, action_path: str, actor_type: str):
        """Log action resolution start."""
        self._write("RESOLVE", f"Actor: {actor} ({actor_type})", action_path)

    def eval_formula(self, code: str, result: Any, error: str = None):
        """Log formula evaluation."""
        self._write("EVAL", f"Code: {code}", {"result": result, "error": error})

    def error(self, message: str, exception: Exception = None):
        """Log error."""
        self._write("ERROR", message, str(exception) if exception else None)

    def info(self, message: str, data: Any = None):
        """Log general info."""
        self._write("INFO", message, data)

    def close(self):
        """Close the log file."""
        self.file.write(f"\n{'=' * 60}\n")
        self.file.write(f"Ended: {datetime.now().isoformat()}\n")
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# Global logger instance (set during game init)
_logger: DebugLogger | None = None


def init_logger(log_dir: str = "logs") -> DebugLogger:
    """Initialize the global debug logger."""
    global _logger
    _logger = DebugLogger(log_dir)
    return _logger


def get_logger() -> DebugLogger | None:
    """Get the global debug logger."""
    return _logger


def log_section(title: str):
    if _logger:
        _logger.section(title)


def log_round_start(round_num: int):
    if _logger:
        _logger.round_start(round_num)


def log_state(label: str, xml_state: str, full: bool = False):
    if _logger:
        if full:
            _logger.state_full(label, xml_state)
        else:
            _logger.state(label, xml_state)


def log_llm_request(phase: str, prompt: str, model: str):
    if _logger:
        _logger.llm_request(phase, prompt, model)


def log_llm_response(phase: str, parts: list):
    if _logger:
        _logger.llm_response(phase, parts)


def log_tool_result(tool_name: str, result: Any):
    if _logger:
        _logger.tool_result(tool_name, result)


def log_sigil(phase: str, sigil_type: str, content: str, parent_tag: str = None):
    if _logger:
        _logger.sigil(phase, sigil_type, content, parent_tag)


def log_sigil_result(hints: list, tasks: list, auto_count: int = 0):
    if _logger:
        _logger.sigil_result(hints, tasks, auto_count)


def log_patch_ops(ops: list):
    if _logger:
        _logger.patch_ops(ops)


def log_patch_result(success: bool, changes: list = None, error: str = None, warnings: list = None):
    if _logger:
        _logger.patch_result(success, changes, error, warnings)


def log_action_tree(dsl: str):
    if _logger:
        _logger.action_tree(dsl)


def log_enemy_actions(actions: dict):
    if _logger:
        _logger.enemy_actions(actions)


def log_player_selection(char_id: str, chosen: list, auto: bool = False):
    if _logger:
        _logger.player_selection(char_id, chosen, auto)


def log_action_resolve(actor: str, action_path: str, actor_type: str):
    if _logger:
        _logger.action_resolve(actor, action_path, actor_type)


def log_eval_formula(code: str, result: Any, error: str = None):
    if _logger:
        _logger.eval_formula(code, result, error)


def log_error(message: str, exception: Exception = None):
    if _logger:
        _logger.error(message, exception)


def log_info(message: str, data: Any = None):
    if _logger:
        _logger.info(message, data)

"""Lua-based formula evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import random
import re
from typing import Any

from lupa import LuaRuntime
from lxml import etree

from .util import DiceContext, dice


@dataclass
class FormulaContext:
    self_obj: Any = None
    target: Any = None
    state: Any = None
    rng: random.Random | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    result: Any = None
    stdout: str = ""
    locals: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


_EXPR_RE = re.compile(r"^[^\n;]+$")
_LUA_TABLE_TYPE = type(LuaRuntime().eval("{}"))
_MAX_CONVERT_DEPTH = 6
_LUA_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NON_IDENT_RE = re.compile(r"[^A-Za-z0-9_]")


class EntityView:
    def __init__(self, elem: etree._Element | None):
        self._elem = elem
        # Stats may be directly on element or nested (backwards compat)
        self._stats = elem.find("stats") if elem is not None else None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if self._elem is None:
            return 0
        # Check element first (flattened stats), then nested <stats>
        if name in self._elem.attrib:
            return _coerce_value(self._elem.get(name))
        if self._stats is not None and name in self._stats.attrib:
            return _coerce_value(self._stats.get(name))
        return 0

    def __getitem__(self, name: str) -> Any:
        return self.__getattr__(name)

    def __repr__(self) -> str:
        if self._elem is None:
            return "<EntityView none>"
        entity_id = self._elem.get("id") or "?"
        return f"<EntityView {entity_id}>"


class StateView:
    def __init__(self, root: etree._Element):
        self._root = root

    def xpath(self, path: str) -> list[Any]:
        results = self._root.xpath(path)
        return [_wrap_xpath_result(r) for r in results]

    def get(self, entity_id: str) -> EntityView:
        if not entity_id:
            return EntityView(None)
        results = self._root.xpath(f"//*[@id='{entity_id}']")
        if not results:
            return EntityView(None)
        return EntityView(results[0])


def _wrap_xpath_result(value: Any) -> Any:
    if isinstance(value, etree._Element):
        return EntityView(value)
    return value


def _coerce_value(value: str | None) -> Any:
    if value is None:
        return 0
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def _build_env(context: FormulaContext | None) -> tuple[LuaRuntime, dict[str, Any]]:
    ctx = context or FormulaContext()
    rng = ctx.rng or random.Random()
    dice_ctxt = DiceContext(rng=rng)

    def chance(pct: float) -> bool:
        return rng.randint(1, 100) <= pct

    def roll(expr_or_n: int | str, sides: int | None = None) -> int:
        return dice(expr_or_n, sides, ctxt=dice_ctxt)

    lua = LuaRuntime(unpack_returned_tuples=True)
    version = lua.eval("_VERSION")
    if version != "Lua 5.4":
        raise RuntimeError(f"Lua 5.4 required, got {version}")
    g = lua.globals()
    g.self = ctx.self_obj
    g.target = ctx.target
    g.state = ctx.state
    g.rng = rng
    g.dice = roll
    g.chance = chance
    g.clamp = lambda x, lo, hi: max(lo, min(hi, x))
    g.min = min
    g.max = max
    g.abs = abs
    g.floor = int
    g.ceil = lambda x: int(x) if int(x) == x else int(x) + 1
    stdout = io.StringIO()

    def lua_print(*args: Any) -> None:
        print(*args, file=stdout)

    g.print = lua_print
    for key, value in ctx.extra.items():
        g[key] = value

    return lua, {"stdout": stdout}


def _convert_lua_value(value: Any, depth: int = 0, seen: set[int] | None = None) -> Any:
    if depth > _MAX_CONVERT_DEPTH:
        return "<max-depth>"
    if seen is None:
        seen = set()
    if isinstance(value, (EntityView, StateView)):
        return repr(value)
    if isinstance(value, _LUA_TABLE_TYPE):
        value_id = id(value)
        if value_id in seen:
            return "<cycle>"
        seen.add(value_id)
        items = list(value.items())
        keys = [k for k, _ in items]
        if keys and all(isinstance(k, int) for k in keys):
            sorted_keys = sorted(keys)
            if sorted_keys == list(range(1, len(keys) + 1)):
                return [
                    _convert_lua_value(value[i], depth + 1, seen)
                    for i in range(1, len(keys) + 1)
                ]
        return {
            _convert_lua_value(k, depth + 1, seen): _convert_lua_value(v, depth + 1, seen)
            for k, v in items
        }
    return value


def build_context_from_xml(
    state_xml: str,
    *,
    self_id: str | None = None,
    target_id: str | None = None,
    seed: int | None = None,
    extra: dict[str, Any] | None = None,
) -> FormulaContext:
    root = etree.fromstring(state_xml.encode())
    state = StateView(root)
    self_obj = state.get(self_id) if self_id else EntityView(None)
    target = state.get(target_id) if target_id else EntityView(None)
    rng = random.Random(seed) if seed is not None else None
    extra_map = dict(extra or {})
    for elem in root.xpath("//*[@id]"):
        entity_id = elem.get("id")
        if not entity_id:
            continue
        if _LUA_IDENT_RE.match(entity_id):
            extra_map.setdefault(entity_id, EntityView(elem))
            continue
        alias = _NON_IDENT_RE.sub("_", entity_id)
        if alias and alias[0].isdigit():
            alias = f"_{alias}"
        if not alias:
            continue
        unique = alias
        suffix = 2
        while unique in extra_map:
            unique = f"{alias}_{suffix}"
            suffix += 1
        extra_map[unique] = EntityView(elem)
    return FormulaContext(
        self_obj=self_obj,
        target=target,
        state=state,
        rng=rng,
        extra=extra_map,
    )


def eval_formula(code: str, *, context: FormulaContext | None = None) -> EvalResult:
    """Evaluate a formula snippet with a restricted environment."""
    lua, aux = _build_env(context)
    stdout = aux["stdout"]
    snippet = code.strip()
    if not snippet:
        return EvalResult(result=None, stdout="")
    if _EXPR_RE.match(snippet) and "return" not in snippet:
        chunk = f"return ({snippet})"
    else:
        chunk = f"return (function()\n{snippet}\nend)()"
    try:
        result = lua.execute(chunk)
        result = _convert_lua_value(result)
        return EvalResult(result=result, stdout=stdout.getvalue(), locals={})
    except Exception as exc:
        return EvalResult(stdout=stdout.getvalue(), error=str(exc), locals={})

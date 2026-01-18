"""Sigil System - Auto-modifications and LLM hints/tasks.

Sigil types:
- auto: Deterministic state changes (code executes)
- hint: Passive context injection (LLM reads)
- task: Active request (LLM must act)

Phases:
- round-start: Beginning of round (global)
- round-end: End of round (global)
- planning: Action tree generation
- enemy-ai: Enemy decision making
- resolution: Action execution
- actor-turn-start: Start of a specific actor's turn (per-actor)
- actor-turn-end: End of a specific actor's turn (per-actor)

For actor-specific phases, pass actor=<actor_id> to process_sigils.
Only sigils belonging to that actor (inside their element tree) will be processed.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from lxml import etree

from .xml_patch import interpolate

XML_PARSE_EXCEPTIONS = (etree.XMLSyntaxError, ValueError)
XPATH_EXCEPTIONS = (etree.XPathEvalError, etree.XPathSyntaxError)


@dataclass
class Sigil:
    when: str  # phase
    auto: str | None = None
    hint: str | None = None
    task: str | None = None
    condition: str | None = None  # if attribute
    element: Any = None  # source XML element
    parent: Any = None  # parent XML element (for context)


@dataclass
class SigilResult:
    hints: list[str] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    state: str | None = None
    warnings: list[str] = field(default_factory=list)


# Shorthand patterns
ATTR_MODIFY = re.compile(r"^@([\w-]+)\s*([-+]?=)\s*(.+)$")
DAMAGE = re.compile(r"^damage:(.+?):(.+)$")
HEAL = re.compile(r"^heal:(.+?):(.+)$")
APPLY_STATUS = re.compile(r"^apply:(.+?):(.+)$")
REMOVE_SELF = re.compile(r"^remove-self$")


def _is_quarantined(elem: etree._Element) -> bool:
    """Check if element or any ancestor has quarantine='true'."""
    current = elem
    while current is not None:
        if current.get("quarantine") == "true":
            return True
        current = current.getparent()
    return False


def _belongs_to_actor(elem: etree._Element, actor_id: str) -> bool:
    """Check if element belongs to an actor (is inside their element tree).

    Walks up the tree looking for a character/enemy/summon with the given id.
    """
    current = elem
    while current is not None:
        if current.tag in ("character", "enemy", "summon"):
            return current.get("id") == actor_id
        current = current.getparent()
    return False


# Actor-specific phases that require filtering by actor
ACTOR_PHASES = {"actor-turn-start", "actor-turn-end"}


def parse_sigils(root: etree._Element) -> list[Sigil]:
    """Extract all sigils from an XML tree.

    Skips sigils inside elements with quarantine="true" attribute.
    """
    sigils = []

    for sigil_elem in root.iter("sigil"):
        when = sigil_elem.get("when")
        if not when:
            continue

        # Skip quarantined sigils (e.g., inside templates)
        if _is_quarantined(sigil_elem):
            continue

        sigil = Sigil(
            when=when,
            auto=sigil_elem.get("auto"),
            hint=sigil_elem.get("hint"),
            task=sigil_elem.get("task"),
            condition=sigil_elem.get("if"),
            element=sigil_elem,
            parent=sigil_elem.getparent(),
        )

        if sigil.auto or sigil.hint or sigil.task:
            sigils.append(sigil)

    return sigils


def _format_sigil_context(node: etree._Element) -> str:
    tag = node.tag
    node_id = node.get("id")
    if node_id:
        return f"{tag}#{node_id}"
    return tag


def evaluate_condition(
    condition: str,
    node: etree._Element,
    root: etree._Element,
    warnings: list[str] | None = None,
) -> bool:
    """Evaluate a condition string like '@hp < 250 and @phase = 1'."""
    if not condition:
        return True

    # Interpolate any {{ }} expressions first
    condition = interpolate(condition, node, root)

    # Resolve @attr references
    def resolve_attr(m: re.Match) -> str:
        attr = m.group(1)
        val = node.get(attr, "0")
        try:
            float(val)
        except ValueError:
            return f'"{val}"'
        return val

    condition = re.sub(r"@([\w-]+)", resolve_attr, condition)

    # Resolve $xpath references
    def resolve_xpath(m: re.Match) -> str:
        xpath = m.group(1)
        try:
            result = root.xpath(xpath)
        except XPATH_EXCEPTIONS:
            if warnings is not None:
                warnings.append(
                    f"Sigil condition xpath failed for {_format_sigil_context(node)}: {xpath}"
                )
            return "0"
        if isinstance(result, list):
            if not result:
                return "0"
            result = result[0]
        if hasattr(result, "text"):
            return result.text or "0"
        return str(result)

    condition = re.sub(r"\$([^\s]+)", resolve_xpath, condition)

    # Normalize operators for Python eval
    condition = condition.replace(" = ", " == ")
    condition = condition.replace(" and ", " and ")
    condition = condition.replace(" or ", " or ")

    try:
        return bool(eval(condition))
    except Exception:
        if warnings is not None:
            warnings.append(
                f"Sigil condition eval failed for {_format_sigil_context(node)}: {condition}"
            )
        return False


def parse_shorthand_action(
    action: str,
    parent: etree._Element,
    root: etree._Element,
    warnings: list[str] | None = None,
) -> list[dict]:
    """Parse a single shorthand action into patch ops."""
    action = action.strip()

    # Handle inline condition: "action if condition"
    condition = None
    if " if " in action:
        action, condition = action.rsplit(" if ", 1)
        action = action.strip()
        if not evaluate_condition(condition, parent, root, warnings=warnings):
            return []  # Condition not met, skip

    ops = []

    # @attr -= N or @attr += N or @attr = EXPR
    attr_match = ATTR_MODIFY.match(action)
    if attr_match:
        attr = attr_match.group(1)
        op_type = attr_match.group(2)
        expr = attr_match.group(3).strip()

        # Check if attribute exists (Option B: skip if missing)
        if parent.get(attr) is None:
            return []

        if op_type == "-=":
            value = f"{{{{ @{attr} - {expr} }}}}"
        elif op_type == "+=":
            value = f"{{{{ @{attr} + {expr} }}}}"
        else:  # =
            value = expr if "{{" in expr else expr

        ops.append({
            "op": "set_attr",
            "_target": parent,
            "attr": attr,
            "value": value,
        })
        return ops

    # remove-self
    if REMOVE_SELF.match(action):
        ops.append({
            "op": "remove",
            "_target": parent,
        })
        return ops

    # damage:TARGET:EXPR
    damage_match = DAMAGE.match(action)
    if damage_match:
        target_expr = damage_match.group(1).strip()
        amount_expr = damage_match.group(2).strip()

        # Evaluate the amount expression in parent context FIRST
        amount_str = interpolate(amount_expr, parent, root)
        try:
            amount = eval(amount_str)
        except Exception:
            if warnings is not None:
                warnings.append(
                    f"Sigil damage amount eval failed for {_format_sigil_context(parent)}: {amount_str}"
                )
            amount = 0

        # Interpolate target expression
        target_path = interpolate(target_expr, parent, root)

        # Find target nodes
        try:
            if target_path.startswith("//"):
                targets = root.xpath(target_path)
            else:
                targets = root.xpath(f"//*[@id='{target_path}']")
        except XPATH_EXCEPTIONS:
            if warnings is not None:
                warnings.append(
                    f"Sigil damage target xpath failed for {_format_sigil_context(parent)}: {target_path}"
                )
            return []  # Target not found, skip

        if not targets:
            return []  # Target not found, skip

        for target in targets:
            # Find the element with hp (might be target or child stats)
            hp_elem = target
            if target.get("hp") is None:
                stats = target.find("stats")
                if stats is not None and stats.get("hp") is not None:
                    hp_elem = stats
                else:
                    continue  # No HP attribute found, skip

            ops.append({
                "op": "set_attr",
                "_target": hp_elem,
                "attr": "hp",
                "value": f"{{{{ @hp - {amount} | min: 0 }}}}",
            })
        return ops

    # heal:TARGET:EXPR
    heal_match = HEAL.match(action)
    if heal_match:
        target_expr = heal_match.group(1).strip()
        amount_expr = heal_match.group(2).strip()

        # Evaluate the amount expression in parent context FIRST
        amount_str = interpolate(amount_expr, parent, root)
        try:
            amount = eval(amount_str)
        except Exception:
            if warnings is not None:
                warnings.append(
                    f"Sigil heal amount eval failed for {_format_sigil_context(parent)}: {amount_str}"
                )
            amount = 0

        target_path = interpolate(target_expr, parent, root)

        try:
            if target_path.startswith("//"):
                targets = root.xpath(target_path)
            else:
                targets = root.xpath(f"//*[@id='{target_path}']")
        except XPATH_EXCEPTIONS:
            if warnings is not None:
                warnings.append(
                    f"Sigil heal target xpath failed for {_format_sigil_context(parent)}: {target_path}"
                )
            return []

        if not targets:
            return []

        for target in targets:
            # Find the element with hp (might be target or child stats)
            hp_elem = target
            if target.get("hp") is None:
                stats = target.find("stats")
                if stats is not None and stats.get("hp") is not None:
                    hp_elem = stats
                else:
                    continue  # No HP attribute found, skip

            max_hp = hp_elem.get("max-hp")
            if max_hp:
                ops.append({
                    "op": "set_attr",
                    "_target": hp_elem,
                    "attr": "hp",
                    "value": f"{{{{ @hp + {amount} | max: @max-hp }}}}",
                })
            else:
                ops.append({
                    "op": "set_attr",
                    "_target": hp_elem,
                    "attr": "hp",
                    "value": f"{{{{ @hp + {amount} }}}}",
                })
        return ops

    # apply:STATUS:TARGET (creates a status element)
    apply_match = APPLY_STATUS.match(action)
    if apply_match:
        status_id = apply_match.group(1).strip()
        target_expr = apply_match.group(2).strip()

        target_path = interpolate(target_expr, parent, root)

        try:
            targets = root.xpath(f"//*[@id='{target_path}']/status")
        except XPATH_EXCEPTIONS:
            if warnings is not None:
                warnings.append(
                    f"Sigil apply target xpath failed for {_format_sigil_context(parent)}: {target_path}"
                )
            return []

        if not targets:
            return []

        for target in targets:
            ops.append({
                "op": "insert",
                "_target": target,
                "position": "append",
                "xml": f'<status id="{status_id}"/>',
            })
        return ops

    return []


def execute_auto_sigil(
    sigil: Sigil,
    root: etree._Element,
    warnings: list[str] | None = None,
) -> etree._Element:
    """Execute a sigil's auto actions on the XML tree."""
    if not sigil.auto:
        return root

    parent = sigil.parent
    if parent is None:
        return root

    # Split by semicolon
    actions = [a.strip() for a in sigil.auto.split(";") if a.strip()]

    for action in actions:
        ops = parse_shorthand_action(action, parent, root, warnings=warnings)

        for op in ops:
            target = op.pop("_target", parent)

            if op["op"] == "set_attr":
                value = interpolate(op["value"], target, root)
                target.set(op["attr"], value)

            elif op["op"] == "remove":
                target_parent = target.getparent()
                if target_parent is not None:
                    target_parent.remove(target)

            elif op["op"] == "insert":
                xml_str = interpolate(op.get("xml", ""), target, root)
                try:
                    new_elem = etree.fromstring(xml_str.encode())
                    pos = op.get("position", "append")
                    if pos == "append":
                        target.append(new_elem)
                    elif pos == "prepend":
                        target.insert(0, new_elem)
                except XML_PARSE_EXCEPTIONS:
                    if warnings is not None:
                        warnings.append(
                            f"Sigil insert parse failed for {_format_sigil_context(target)}: {xml_str}"
                        )
                    pass

    return root


def interpolate_hint(text: str, parent: etree._Element, root: etree._Element) -> str:
    """Interpolate {{ }} expressions in hint/task text."""
    return interpolate(text, parent, root)


def process_sigils(state: str, phase: str, actor: str | None = None) -> SigilResult:
    """Process all sigils for a given phase.

    Args:
        state: Current XML game state
        phase: The phase to process (round-start, actor-turn-end, etc.)
        actor: For actor-specific phases (actor-turn-start, actor-turn-end),
               only process sigils belonging to this actor

    Returns:
        SigilResult with:
        - hints: List of hint texts to inject into prompts
        - tasks: List of task texts for LLM to execute
        - state: Modified XML state (if auto sigils ran)
    """
    warnings: list[str] = []
    try:
        root = etree.fromstring(state.encode())
    except XML_PARSE_EXCEPTIONS:
        warnings.append("Sigil processing failed: invalid XML state")
        return SigilResult(state=state, warnings=warnings)

    sigils = parse_sigils(root)
    hints = []
    tasks = []

    # Check if this is an actor-specific phase
    is_actor_phase = phase in ACTOR_PHASES

    for sigil in sigils:
        if sigil.when != phase:
            continue

        parent = sigil.parent
        if parent is None:
            continue

        # For actor-specific phases, filter to only this actor's sigils
        if is_actor_phase:
            if actor is None:
                continue  # Actor required for actor-specific phases
            if not _belongs_to_actor(sigil.element, actor):
                continue

        # Check sigil-level condition
        if sigil.condition and not evaluate_condition(
            sigil.condition, parent, root, warnings=warnings
        ):
            continue

        # Execute auto actions
        if sigil.auto:
            root = execute_auto_sigil(sigil, root, warnings=warnings)

        # Collect hints
        if sigil.hint:
            hint_text = interpolate_hint(sigil.hint, parent, root)
            hints.append(hint_text)

        # Collect tasks
        if sigil.task:
            task_text = interpolate_hint(sigil.task, parent, root)
            tasks.append(task_text)

    new_state = etree.tostring(root, pretty_print=True, encoding="unicode")
    return SigilResult(hints=hints, tasks=tasks, state=new_state, warnings=warnings)


def gather_hints(state: str, phase: str) -> tuple[list[str], list[str]]:
    """Gather only hints for a phase (no auto execution)."""
    warnings: list[str] = []
    try:
        root = etree.fromstring(state.encode())
    except XML_PARSE_EXCEPTIONS:
        warnings.append("Sigil hint gathering failed: invalid XML state")
        return [], warnings

    sigils = parse_sigils(root)
    hints = []

    for sigil in sigils:
        if sigil.when != phase:
            continue

        parent = sigil.parent
        if parent is None:
            continue

        if sigil.condition and not evaluate_condition(
            sigil.condition, parent, root, warnings=warnings
        ):
            continue

        if sigil.hint:
            hint_text = interpolate_hint(sigil.hint, parent, root)
            hints.append(hint_text)

    return hints, warnings


def gather_tasks(state: str, phase: str) -> tuple[list[str], list[str]]:
    """Gather only tasks for a phase."""
    warnings: list[str] = []
    try:
        root = etree.fromstring(state.encode())
    except XML_PARSE_EXCEPTIONS:
        warnings.append("Sigil task gathering failed: invalid XML state")
        return [], warnings

    sigils = parse_sigils(root)
    tasks = []

    for sigil in sigils:
        if sigil.when != phase:
            continue

        parent = sigil.parent
        if parent is None:
            continue

        if sigil.condition and not evaluate_condition(
            sigil.condition, parent, root, warnings=warnings
        ):
            continue

        if sigil.task:
            task_text = interpolate_hint(sigil.task, parent, root)
            tasks.append(task_text)

    return tasks, warnings


def process_auto_sigils(state: str, phase: str) -> str:
    """Run only auto sigils for a phase, return modified state."""
    result = process_sigils(state, phase)
    return result.state or state


if __name__ == "__main__":
    # Test
    test_xml = """
    <game-state turn="1">
      <party>
        <character id="hero" name="Aether">
          <stats hp="120" max-hp="150" mp="45" />
          <status>
            <status id="protect" turns="2" on="hero">
              <sigil when="round-end" auto="@turns -= 1; remove-self if @turns = 0"/>
              <sigil when="resolution" hint="hero: physical damage halved"/>
            </status>
            <status id="regen" amount="10" turns="3" on="hero">
              <sigil when="round-start" auto="heal:hero:{{ @amount }}"/>
              <sigil when="round-start" hint="hero regenerates {{ @amount }} HP"/>
              <sigil when="round-end" auto="@turns -= 1; remove-self if @turns = 0"/>
            </status>
          </status>
        </character>
      </party>
      <battlefield>
        <enemies>
          <enemy id="goblin-1" hp="35" max-hp="35">
            <status>
              <status id="poison" stacks="3" on="goblin-1">
                <sigil when="round-start" auto="damage:goblin-1:{{ @stacks * 5 }}"/>
                <sigil when="round-start" task="Narrate: goblin-1 takes {{ @stacks * 5 }} poison damage"/>
                <sigil when="round-end" auto="@stacks -= 1; remove-self if @stacks = 0"/>
              </status>
            </status>
            <sigil when="resolution" hint="goblin-1: weak to fire (2x damage)"/>
          </enemy>
        </enemies>
      </battlefield>
    </game-state>
    """

    state = test_xml
    for round_num in range(1, 4):
        print(f"\n{'='*50}")
        print(f"ROUND {round_num}")
        print(f"{'='*50}")

        print("\n--- Round Start ---")
        result = process_sigils(state, "round-start")
        print(f"Hints: {result.hints}")
        print(f"Tasks: {result.tasks}")
        state = result.state

        print("\n--- Resolution Hints ---")
        hints = gather_hints(state, "resolution")
        print(f"Available: {hints}")

        print("\n--- Round End ---")
        result = process_sigils(state, "round-end")
        print(f"Hints: {result.hints}")
        print(f"Tasks: {result.tasks}")
        state = result.state

        # Show key stats
        from lxml import etree
        root = etree.fromstring(state.encode())
        hero_hp = root.xpath("//character[@id='hero']/stats/@hp")
        goblin_hp = root.xpath("//enemy[@id='goblin-1']/@hp")
        protect = root.xpath("//status[@id='protect']/@turns")
        poison = root.xpath("//status[@id='poison']/@stacks")
        regen = root.xpath("//status[@id='regen']/@turns")
        print(f"\nState: hero HP={hero_hp}, goblin HP={goblin_hp}")
        print(f"       protect turns={protect}, poison stacks={poison}, regen turns={regen}")

"""XML Patch Engine with Jinja-style expression evaluation."""

import re
from dataclasses import dataclass
from typing import Any

from lxml import etree

EXPR_PATTERN = re.compile(r"\{\{\s*(.+?)\s*\}\}")


@dataclass
class PatchChange:
    """Record of a single change made by a patch operation."""
    op: str
    path: str
    attr: str | None = None
    old_value: str | None = None
    new_value: str | None = None
    xml_snippet: str | None = None  # For insert ops


@dataclass
class PatchResult:
    success: bool
    xml: str | None = None
    error: str | None = None
    op_index: int | None = None
    changes: list[PatchChange] | None = None
    warnings: list[str] | None = None


def _get_owner_id(node: etree._Element) -> str:
    """Walk up the tree to find the owning entity (character/enemy/summon) id."""
    current = node
    while current is not None:
        if current.tag in ("character", "enemy", "summon"):
            return current.get("id", "")
        current = current.getparent()
    return ""


def _resolve_refs(text: str, node: etree._Element, root: etree._Element) -> str:
    """Resolve @attr and $xpath references in text.

    Special references:
    - @owner: the id of the parent character/enemy/summon
    - @attr: any attribute on the current node or its ancestors
    - $xpath: xpath expression evaluated from root
    """

    # Resolve $xpath references first
    def resolve_xpath(m: re.Match) -> str:
        xpath = m.group(1)
        try:
            result = root.xpath(xpath)
            if isinstance(result, list):
                result = result[0] if result else "0"
            if hasattr(result, "text"):
                return result.text or "0"
            return str(result)
        except Exception:
            return "0"

    text = re.sub(r"\$([^\s|,\}]+)", resolve_xpath, text)

    # Resolve @attr references (handles hyphenated attrs like @max-hp)
    # Walks up the tree to find attributes (e.g., @stacks on parent <status>)
    def resolve_attr(m: re.Match) -> str:
        attr = m.group(1)
        # Special case: @owner returns the parent entity's id
        if attr == "owner":
            return _get_owner_id(node)
        # Walk up tree to find attribute
        current = node
        while current is not None:
            val = current.get(attr)
            if val is not None:
                return val
            current = current.getparent()
        return "0"

    text = re.sub(r"@([\w-]+)", resolve_attr, text)

    return text


def eval_expr(expr: str, node: etree._Element, root: etree._Element) -> str:
    """Evaluate a {{ expr }} expression in context of a node."""

    # Parse pipes: {{ @hp - 25 | max: 0 }}
    parts = [p.strip() for p in expr.split("|")]
    base_expr = parts[0]
    filters = parts[1:]

    # Resolve all references in the base expression
    base_expr = _resolve_refs(base_expr, node, root)

    # Evaluate the math expression (simple eval, would sanitize in prod)
    try:
        value = eval(base_expr)
    except Exception:
        value = base_expr

    # Apply filters (also resolve refs in filter values)
    # "min: 0" = floor at 0 (don't go below)
    # "max: 100" = ceiling at 100 (don't go above)
    for f in filters:
        if f.startswith("min:"):
            floor_expr = _resolve_refs(f.split(":", 1)[1].strip(), node, root)
            try:
                floor = float(eval(floor_expr))
                value = max(float(value), floor)
            except Exception:
                pass
        elif f.startswith("max:"):
            ceil_expr = _resolve_refs(f.split(":", 1)[1].strip(), node, root)
            try:
                ceiling = float(eval(ceil_expr))
                value = min(float(value), ceiling)
            except Exception:
                pass
        elif f.startswith("clamp:"):
            bounds_expr = _resolve_refs(f.split(":", 1)[1].strip(), node, root)
            try:
                bounds = bounds_expr.split(",")
                lo, hi = float(eval(bounds[0])), float(eval(bounds[1]))
                value = max(lo, min(hi, float(value)))
            except Exception:
                pass

    # Return as int if whole number
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def interpolate(text: str, node: etree._Element, root: etree._Element) -> str:
    """Replace all {{ expr }} in text with evaluated values."""

    def replacer(m: re.Match) -> str:
        return eval_expr(m.group(1), node, root)

    return EXPR_PATTERN.sub(replacer, text)


def _interpolate_element_tree(elem: etree._Element, root: etree._Element) -> None:
    """Recursively interpolate all {{ expr }} in an element tree.

    For each element, expressions are evaluated with that element as context,
    allowing @attr to reference attributes on the element itself or walk up to parents.
    """
    # Interpolate attributes on this element
    for attr_name, attr_value in list(elem.attrib.items()):
        if "{{" in attr_value:
            elem.set(attr_name, interpolate(attr_value, elem, root))

    # Interpolate text content
    if elem.text and "{{" in elem.text:
        elem.text = interpolate(elem.text, elem, root)

    # Interpolate tail text
    if elem.tail and "{{" in elem.tail:
        elem.tail = interpolate(elem.tail, elem, root)

    # Recurse into children
    for child in elem:
        _interpolate_element_tree(child, root)


def apply_patch(xml_str: str, ops: list[dict[str, Any]]) -> PatchResult:
    """Apply a list of patch operations to an XML document."""

    try:
        root = etree.fromstring(xml_str.encode())
    except Exception as e:
        return PatchResult(success=False, error=f"Invalid XML: {e}")

    changes: list[PatchChange] = []
    warnings: list[str] = []

    # Track set_attr ops to detect duplicates (path+attr combination)
    seen_set_attr: set[tuple[str, str]] = set()

    for i, op in enumerate(ops):
        try:
            op_type = op.get("op")
            if not op_type:
                return PatchResult(
                    success=False, error="Missing 'op' field", op_index=i
                )

            path = op.get("path", "")
            try:
                nodes = root.xpath(path) if path else []
            except Exception as e:
                return PatchResult(
                    success=False, error=f"Invalid xpath '{path}': {e}", op_index=i
                )

            if op_type == "set_attr":
                if "attr" not in op:
                    return PatchResult(
                        success=False,
                        error="set_attr requires 'attr' field",
                        op_index=i,
                    )
                if "value" not in op:
                    return PatchResult(
                        success=False,
                        error="set_attr requires 'value' field",
                        op_index=i,
                    )
                # Check for duplicate set_attr on same path+attr - skip if seen
                key = (path, op["attr"])
                if key in seen_set_attr:
                    warnings.append(f"DUPLICATE set_attr (skipped): {path} @{op['attr']}")
                    continue
                seen_set_attr.add(key)

                for node in nodes:
                    old_value = node.get(op["attr"])
                    new_value = interpolate(op["value"], node, root)
                    node.set(op["attr"], new_value)
                    # Build a descriptive path identifier
                    node_id = node.get("id") or node.get("name")
                    if not node_id:
                        # For nested elements like <stats>, include parent id
                        parent = node.getparent()
                        parent_id = parent.get("id") if parent is not None else None
                        node_id = f"{parent_id}/{node.tag}" if parent_id else node.tag
                    changes.append(PatchChange(
                        op=op_type,
                        path=node_id,
                        attr=op["attr"],
                        old_value=old_value,
                        new_value=new_value,
                    ))

            elif op_type == "set_text":
                if "value" not in op:
                    return PatchResult(
                        success=False,
                        error="set_text requires 'value' field",
                        op_index=i,
                    )
                for node in nodes:
                    node.text = interpolate(op["value"], node, root)

            elif op_type == "insert":
                if "xml" not in op:
                    return PatchResult(
                        success=False, error="insert requires 'xml' field", op_index=i
                    )
                for parent in nodes:
                    # Parse the raw XML first (don't interpolate yet)
                    try:
                        new_elem = etree.fromstring(op["xml"].encode())
                    except Exception as e:
                        return PatchResult(
                            success=False,
                            error=f"Invalid XML in insert: {op['xml']!r} - {e}",
                            op_index=i,
                        )

                    # Insert into tree first (so @owner can walk up to find parent entity)
                    pos = op.get("position", "append")
                    if pos == "append":
                        parent.append(new_elem)
                    elif pos == "prepend":
                        parent.insert(0, new_elem)
                    elif pos == "before":
                        grandparent = parent.getparent()
                        if grandparent is not None:
                            idx = list(grandparent).index(parent)
                            grandparent.insert(idx, new_elem)
                    elif pos == "after":
                        grandparent = parent.getparent()
                        if grandparent is not None:
                            idx = list(grandparent).index(parent) + 1
                            grandparent.insert(idx, new_elem)

                    # NOW interpolate the new element tree (after it's in the tree)
                    _interpolate_element_tree(new_elem, root)

                    parent_id = parent.get("id") or parent.tag
                    # Get interpolated XML for the change record
                    xml_snippet = etree.tostring(new_elem, encoding="unicode")
                    changes.append(PatchChange(
                        op=op_type,
                        path=parent_id,
                        xml_snippet=xml_snippet,
                    ))

            elif op_type == "remove":
                for node in nodes:
                    node_id = node.get("id") or node.get("name") or node.tag
                    parent = node.getparent()
                    if parent is not None:
                        parent.remove(node)
                        changes.append(PatchChange(
                            op=op_type,
                            path=node_id,
                        ))

            elif op_type == "move":
                if "to" not in op:
                    return PatchResult(
                        success=False, error="move requires 'to' field", op_index=i
                    )
                for node in nodes:
                    try:
                        to_nodes = root.xpath(op["to"])
                    except Exception as e:
                        return PatchResult(
                            success=False, error=f"Invalid 'to' xpath: {e}", op_index=i
                        )
                    if not to_nodes:
                        continue
                    target = to_nodes[0]
                    parent = node.getparent()
                    if parent is not None:
                        parent.remove(node)

                    pos = op.get("position", "append")
                    if pos == "append":
                        target.append(node)
                    elif pos == "prepend":
                        target.insert(0, node)

            else:
                return PatchResult(
                    success=False, error=f"Unknown op type: {op_type}", op_index=i
                )

        except Exception as e:
            return PatchResult(
                success=False, error=f"Unexpected error: {e}", op_index=i
            )

    xml_out = etree.tostring(root, pretty_print=True, encoding="unicode")
    return PatchResult(success=True, xml=xml_out, changes=changes, warnings=warnings if warnings else None)


if __name__ == "__main__":
    # Quick test
    xml = """
    <game-state turn="3">
      <party>
        <character id="hero" name="Aether">
          <stats hp="120" max-hp="150" mp="45" />
        </character>
      </party>
      <battlefield>
        <enemies>
          <enemy id="goblin-1" hp="35" />
          <enemy id="slime-1" hp="50" />
        </enemies>
        <turn-order>
          <next actor="hero" />
          <queued actor="goblin-1" />
        </turn-order>
      </battlefield>
      <action-log />
    </game-state>
    """

    ops = [
        # Hero uses skill, costs 8 MP
        {
            "op": "set_attr",
            "path": "//character[@id='hero']/stats",
            "attr": "mp",
            "value": "{{ @mp - 8 }}",
        },
        # Deal 28 damage to goblin
        {
            "op": "set_attr",
            "path": "//enemy[@id='goblin-1']",
            "attr": "hp",
            "value": "{{ @hp - 28 | min: 0 }}",
        },
        # Log the event
        {
            "op": "insert",
            "path": "//action-log",
            "position": "append",
            "xml": '<event turn="{{ $//game-state/@turn }}">Aether used Crescent Arc! Dealt 28 damage.</event>',
        },
        # Advance turn - remove current
        {"op": "remove", "path": "//turn-order/next"},
        # Add hero to back of queue
        {
            "op": "insert",
            "path": "//turn-order",
            "position": "append",
            "xml": '<queued actor="hero" />',
        },
    ]

    result = apply_patch(xml, ops)
    if result.success:
        print(result.xml)
    else:
        print(f"Error at op {result.op_index}: {result.error}")

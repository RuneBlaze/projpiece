"""
Action Tree Parser

Format:
  $ref = val1, val2, val3     # define a reference

  node-name:                  # branch node (has children)
    ? description text        # help text for parent node
    child-node:               # nested branch
      $ref                    # expands to leaves from reference
    leaf-node                 # leaf (no colon, no children)
    leaf [annotation]         # leaf with annotation like [8 MP]
    multi-strike {2}:         # facet constraint for targets (pick exactly 2)
      $ref                    # children are selectable options

Facet constraint syntax:
  {2}         - pick exactly 2
  {1..3}      - pick 1 to 3
  {+}         - pick any non-empty subset (1+)
  {2..}       - pick at least 2, no upper bound
"""

import re
from dataclasses import dataclass, field
from typing import Optional

AUTO_TOKEN = "__AUTO__"


@dataclass
class Facet:
    """The universal selection primitive: Pick(options, min, max)."""
    name: str
    options: tuple[str, ...]
    min: int = 1
    max: int | None = None  # None means len(options)

    @property
    def max_effective(self) -> int:
        return self.max if self.max is not None else len(self.options)

    def validate(self, selection: set[str]) -> bool:
        return (
            selection <= set(self.options)
            and self.min <= len(selection) <= self.max_effective
        )

    def is_trivial(self) -> bool:
        n = len(self.options)
        if n == 0:
            return True
        if n == 1 and self.min >= 1:
            return True
        if self.min == self.max_effective == n:
            return True
        return False

    def cardinality(self) -> int:
        from math import comb

        return sum(
            comb(len(self.options), k)
            for k in range(self.min, self.max_effective + 1)
        )

    def describe(self) -> str:
        if self.max is None:
            if self.min == 1:
                return "pick any"
            return f"pick {self.min}+"
        if self.min == self.max:
            return f"pick {self.min}"
        return f"pick {self.min}-{self.max}"


@dataclass
class ActionSchema:
    """Product of facets defining an action's full selection space."""
    path: list[str]
    facets: dict[str, Facet]
    description: str | None = None

    def validate(self, selection: dict[str, set[str]]) -> bool:
        return all(
            facet.validate(selection.get(name, set()))
            for name, facet in self.facets.items()
        )

    def total_cardinality(self) -> int:
        result = 1
        for facet in self.facets.values():
            result *= facet.cardinality()
        return result

    def trivial_facets(self) -> dict[str, set[str]]:
        result: dict[str, set[str]] = {}
        for name, facet in self.facets.items():
            if facet.is_trivial():
                if len(facet.options) == 0:
                    result[name] = set()
                elif len(facet.options) == 1:
                    result[name] = {facet.options[0]}
                else:
                    result[name] = set(facet.options)
        return result


@dataclass
class Selection:
    """A complete, validated action selection."""
    path: list[str]
    facets: dict[str, set[str]]

    def _get_auto_info(self, values: set[str]) -> tuple[int | None, int | None, list[str]] | None:
        if len(values) != 1:
            return None
        value = next(iter(values))
        return parse_auto_value(value)

    def format_for_llm(self) -> str:
        parts = [" > ".join(self.path)]
        for name, values in self.facets.items():
            if not values:
                continue
            auto_info = self._get_auto_info(values)
            if auto_info:
                min_sel, max_sel, options = auto_info
                max_label = max_sel if max_sel is not None else "?"
                options_label = ", ".join(options) if options else "?"
                if name == "target":
                    parts.append(f"[AUTO {min_sel}..{max_label}: {options_label}]")
                else:
                    parts.append(f"{name}=AUTO({min_sel}..{max_label}: {options_label})")
                continue
            if name == "target":
                parts.append(f"[{', '.join(sorted(values))}]")
            else:
                parts.append(f"{name}={','.join(str(v) for v in sorted(values))}")
        return " ".join(parts)

    def format_for_display(self) -> list[str]:
        parts = list(self.path)
        for name, values in self.facets.items():
            if not values:
                continue
            auto_info = self._get_auto_info(values)
            if auto_info:
                min_sel, max_sel, options = auto_info
                max_label = max_sel if max_sel is not None else "?"
                options_label = ", ".join(options) if options else "?"
                if name == "target":
                    parts.append(f"[AUTO {min_sel}..{max_label}: {options_label}]")
                else:
                    parts.append(f"{name}=AUTO({min_sel}..{max_label}: {options_label})")
                continue
            if name == "target":
                parts.append(f"[{', '.join(sorted(values))}]")
            else:
                parts.append(f"{name}={','.join(str(v) for v in sorted(values))}")
        return parts

    def format_path(self) -> str:
        return self.format_for_llm()

    def format_for_log(self) -> str:
        if not self.path:
            return ""
        if len(self.path) <= 2:
            base = " › ".join(self.path)
        else:
            base = " › ".join(self.path[-2:])
        extras = []
        for name, values in self.facets.items():
            if not values:
                continue
            auto_info = self._get_auto_info(values)
            if auto_info:
                extras.append(f"{name}=auto")
                continue
            if name == "target":
                extras.append(f"×{len(values)}")
            else:
                extras.append(f"{name}={','.join(sorted(values))}")
        if extras:
            return f"{base} {' '.join(extras)}"
        return base


@dataclass
class ActionNode:
    name: str
    description: Optional[str] = None
    annotation: Optional[str] = None  # e.g., "8 MP", "HP < 50%"
    children: list["ActionNode"] = field(default_factory=list)
    facet_blocks: list[str] = field(default_factory=list)

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def __repr__(self) -> str:
        return self._repr(0)

    def _repr(self, indent: int) -> str:
        pad = "  " * indent
        parts = [f"{pad}{self.name}"]
        if self.annotation:
            parts[0] += f" [{self.annotation}]"
        if self.facet_blocks:
            for block in self.facet_blocks:
                parts[0] += f" {{{block}}}"
        if self.description:
            parts.append(f"{pad}  ? {self.description}")
        for child in self.children:
            parts.append(child._repr(indent + 1))
        return "\n".join(parts)


@dataclass
class ActionTree:
    roots: list[ActionNode] = field(default_factory=list)
    refs: dict[str, list[str]] = field(default_factory=dict)

    def __repr__(self) -> str:
        lines = []
        for name, vals in self.refs.items():
            lines.append(f"${name} = {', '.join(vals)}")
        if self.refs:
            lines.append("")
        for root in self.roots:
            lines.append(root._repr(0))
        return "\n".join(lines)


REF_DEF = re.compile(r"^\$(\w[\w-]*)\s*=\s*(.+)$")
DESC_LINE = re.compile(r"^(\s*)\?\s*(.+)$")
REF_USE = re.compile(r"^(\s*)\$([\w][\w-]*)$")
SUBTREE_DEF = re.compile(r"^@(\w[\w-]*)\s*:$")
SUBTREE_USE = re.compile(r"^(\s*)@(\w[\w-]*)$")

CONSTRAINT_TOKEN = re.compile(r"^\d+\.\.?\d*$|^\+$|^\?$|^\*$")


def encode_auto_facet(facet: Facet) -> str:
    max_val = "" if facet.max is None else str(facet.max)
    options = ",".join(facet.options)
    return f"{AUTO_TOKEN}:{facet.min}:{max_val}:{options}"


def parse_auto_value(value: str) -> tuple[int | None, int | None, list[str]] | None:
    if not value.startswith(f"{AUTO_TOKEN}:"):
        return None
    parts = value.split(":", 3)
    if len(parts) != 4:
        return None
    min_sel = int(parts[1]) if parts[1] else None
    max_sel = int(parts[2]) if parts[2] else None
    options = [opt for opt in parts[3].split(",") if opt]
    return min_sel, max_sel, options


def _parse_node_line(raw_line: str) -> tuple[int, str, str | None, list[str], bool] | None:
    stripped = raw_line.strip()
    if not stripped:
        return None

    has_children = stripped.endswith(":")
    if has_children:
        stripped = stripped[:-1].rstrip()

    name_match = re.match(r"^([\w][\w-]*)", stripped)
    if not name_match:
        return None
    name = name_match.group(1)
    rest = stripped[name_match.end():].strip()

    annotation: str | None = None
    facet_blocks: list[str] = []

    for token in re.findall(r"\[[^\]]+\]|\{[^}]+\}", rest):
        if token.startswith("["):
            ann = token[1:-1].strip()
            if ann:
                annotation = f"{annotation} {ann}".strip() if annotation else ann
        else:
            facet_blocks.append(token[1:-1].strip())

    indent_spaces = len(raw_line) - len(raw_line.lstrip())
    indent = indent_spaces // 2
    return indent, name, annotation, facet_blocks, has_children


def parse_constraint(spec: str) -> tuple[int, int | None]:
    spec = spec.strip()
    if spec == "+":
        return (1, None)
    if spec == "?":
        return (0, 1)
    if spec == "*":
        return (0, None)
    if ".." in spec:
        parts = spec.split("..", 1)
        lo = int(parts[0])
        hi = int(parts[1]) if parts[1] else None
        return (lo, hi)
    n = int(spec)
    return (n, n)


def parse_options(spec: str, refs: dict[str, list[str]]) -> list[str]:
    spec = spec.strip()
    if re.match(r"^\d+\.\.\d+$", spec):
        lo, hi = map(int, spec.split(".."))
        return [str(i) for i in range(lo, hi + 1)]
    if spec.startswith("$"):
        return refs.get(spec[1:], [])
    return [v.strip() for v in spec.split(",") if v.strip()]


def parse_node_facets(
    facet_blocks: list[str],
    children: list[str],
    refs: dict[str, list[str]],
) -> dict[str, Facet]:
    facets: dict[str, Facet] = {}

    for block in facet_blocks:
        content = block.strip()
        if ":" in content:
            name, rest = content.split(":", 1)
            name = name.strip()
            rest = rest.strip()
            if name and re.match(r"^[A-Za-z_]\w*$", name):
                if ":" in rest:
                    possible_constraint, options_str = rest.split(":", 1)
                    if CONSTRAINT_TOKEN.match(possible_constraint.strip()):
                        min_sel, max_sel = parse_constraint(possible_constraint.strip())
                        options = parse_options(options_str, refs)
                        facets[name] = Facet(
                            name=name,
                            options=tuple(options),
                            min=min_sel,
                            max=max_sel,
                        )
                        continue
                options = parse_options(rest, refs)
                facets[name] = Facet(name=name, options=tuple(options), min=1, max=1)
                continue

        if CONSTRAINT_TOKEN.match(content):
            min_sel, max_sel = parse_constraint(content)
            facets["target"] = Facet(
                name="target",
                options=tuple(children),
                min=min_sel,
                max=max_sel,
            )

    if children and "target" not in facets:
        facets["target"] = Facet(
            name="target",
            options=tuple(children),
            min=1,
            max=1,
        )

    return facets


def _extract_subtrees(text: str) -> tuple[str, dict[str, str]]:
    """Extract @subtree definitions and return remaining text + subtree map."""
    lines = text.split("\n")
    subtrees: dict[str, str] = {}
    result_lines: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Check for subtree definition: @name:
        subtree_match = SUBTREE_DEF.match(stripped)
        if subtree_match:
            subtree_name = subtree_match.group(1)
            subtree_lines: list[str] = []
            i += 1

            # Collect all indented lines that belong to this subtree
            while i < len(lines):
                next_line = lines[i]
                # Empty lines are included
                if next_line.strip() == "":
                    subtree_lines.append("")
                    i += 1
                    continue
                # Check if still indented (part of subtree)
                if next_line.startswith("  ") or next_line.startswith("\t"):
                    subtree_lines.append(next_line)
                    i += 1
                else:
                    break

            subtrees[subtree_name] = "\n".join(subtree_lines)
            continue

        result_lines.append(line)
        i += 1

    return "\n".join(result_lines), subtrees


def _expand_subtrees(text: str, subtrees: dict[str, str]) -> str:
    """Expand @subtree references inline.

    @items expands to:
      items:
        <subtree content>
    """
    lines = text.split("\n")
    result_lines: list[str] = []

    for line in lines:
        # Check for subtree use: @name (with leading whitespace)
        subtree_use_match = SUBTREE_USE.match(line)
        if subtree_use_match:
            indent = subtree_use_match.group(1)
            subtree_name = subtree_use_match.group(2)
            if subtree_name in subtrees:
                # Create a wrapper node with the subtree name
                result_lines.append(f"{indent}{subtree_name}:")

                # Insert subtree content with proper indentation
                subtree_content = subtrees[subtree_name]
                for subtree_line in subtree_content.split("\n"):
                    if subtree_line.strip():
                        # Adjust indentation: subtree is defined with 2-space indent,
                        # we add current indent + 2 (for being inside the wrapper)
                        stripped = subtree_line.lstrip()
                        original_indent = len(subtree_line) - len(stripped)
                        # Keep original relative indent, add wrapper indent
                        new_indent = original_indent // 2
                        result_lines.append(
                            indent + "  " + "  " * new_indent + stripped
                        )
                    else:
                        result_lines.append("")
                continue

        result_lines.append(line)

    return "\n".join(result_lines)


def parse_action_tree(text: str, subtrees: dict[str, str] | None = None) -> ActionTree:
    """Parse action tree DSL into structured ActionTree."""

    # Extract subtree definitions if not provided
    if subtrees is None:
        text, subtrees = _extract_subtrees(text)

    # Expand subtree references
    if subtrees:
        text = _expand_subtrees(text, subtrees)

    lines = text.split("\n")
    refs: dict[str, list[str]] = {}
    roots: list[ActionNode] = []

    # Stack of (indent_level, node)
    stack: list[tuple[int, ActionNode]] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        raw_line = line
        i += 1

        # Skip empty lines and comments
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        # Reference definition: $name = val1, val2
        ref_match = REF_DEF.match(stripped)
        if ref_match:
            ref_name = ref_match.group(1)
            ref_vals = [v.strip() for v in ref_match.group(2).split(",")]
            refs[ref_name] = ref_vals
            continue

        # Calculate indent level (count leading spaces, 2 spaces = 1 level)
        indent_spaces = len(raw_line) - len(raw_line.lstrip())
        indent = indent_spaces // 2

        # Description line: ? text
        desc_match = DESC_LINE.match(raw_line)
        if desc_match:
            desc_text = desc_match.group(2)
            # Apply to the most recent node at parent level
            if stack:
                parent_indent, parent_node = stack[-1]
                if indent > parent_indent:
                    parent_node.description = desc_text
            continue

        # Reference use: $name (expands to leaves)
        ref_use_match = REF_USE.match(raw_line)
        if ref_use_match:
            ref_name = ref_use_match.group(2)
            if ref_name in refs:
                # Expand reference to leaf nodes
                for val in refs[ref_name]:
                    leaf = ActionNode(name=val)
                    _attach_node(leaf, indent, stack, roots)
            continue

        node_info = _parse_node_line(raw_line)
        if node_info:
            indent, name, annotation, facet_blocks, has_children = node_info
            node = ActionNode(name=name, annotation=annotation, facet_blocks=facet_blocks)
            _attach_node(node, indent, stack, roots)

            if has_children:
                stack.append((indent, node))
            continue

        # If we get here, line didn't match - could be a simple leaf
        # Try as a plain leaf node
        leaf_name = stripped.rstrip(":")
        if (
            leaf_name
            and not leaf_name.startswith("$")
            and not leaf_name.startswith("?")
        ):
            # Check for annotation
            ann_match = re.match(r"^([\w][\w-]*)\s*\[([^\]]+)\]$", leaf_name)
            if ann_match:
                node = ActionNode(
                    name=ann_match.group(1), annotation=ann_match.group(2)
                )
            else:
                node = ActionNode(name=leaf_name)
            _attach_node(node, indent, stack, roots)

    return ActionTree(roots=roots, refs=refs)


def _attach_node(
    node: ActionNode,
    indent: int,
    stack: list[tuple[int, ActionNode]],
    roots: list[ActionNode],
) -> None:
    """Attach a node to the tree at the correct level."""
    # Pop stack until we find parent at indent - 1
    while stack and stack[-1][0] >= indent:
        stack.pop()

    if stack:
        parent = stack[-1][1]
        parent.children.append(node)
    else:
        roots.append(node)


def is_action_node(node: ActionNode) -> bool:
    if node.is_leaf():
        return True
    if node.facet_blocks:
        return True
    if node.children and all(child.is_leaf() for child in node.children):
        return True
    return False


def build_action_schema(
    node: ActionNode,
    path: list[str],
    refs: dict[str, list[str]],
) -> ActionSchema:
    children = [child.name for child in node.children]
    facets = parse_node_facets(node.facet_blocks, children, refs)
    return ActionSchema(path=path, facets=facets, description=node.description)


def get_action_nodes(tree: ActionTree) -> list[tuple[list[str], ActionNode]]:
    """Get action nodes with their paths (excluding target children)."""
    results: list[tuple[list[str], ActionNode]] = []

    def walk(node: ActionNode, path: list[str]):
        current = node.name
        if node.annotation:
            current += f" [{node.annotation}]"
        new_path = path + [current]

        if is_action_node(node):
            results.append((new_path, node))
            return
        for child in node.children:
            walk(child, new_path)

    for root in tree.roots:
        walk(root, [])

    return results


def parse_multi_action_trees(text: str) -> dict[str, ActionTree]:
    """Parse multiple action trees from DSL with shared refs and subtrees.

    Format:
      $ref = val1, val2    # shared refs at top

      @subtree:            # shared subtree definition
        node:
          children...

      ---
      character-id:
        action tree...
        @subtree           # use shared subtree

      ---
      another-id:
        action tree...

    Returns dict of character_id -> ActionTree
    """
    # Split into sections by ---
    sections = re.split(r"\n---\s*\n", text)

    # First section contains shared refs and subtrees
    first_section = sections[0] if sections else ""

    # Extract subtrees from first section
    first_section_clean, shared_subtrees = _extract_subtrees(first_section)

    # Extract refs from first section
    shared_refs_lines: list[str] = []
    for line in first_section_clean.split("\n"):
        stripped = line.strip()
        if REF_DEF.match(stripped):
            shared_refs_lines.append(stripped)

    shared_refs_text = (
        "\n".join(shared_refs_lines) + "\n\n" if shared_refs_lines else ""
    )

    result: dict[str, ActionTree] = {}

    # Parse each subsequent section
    tree_sections = sections[1:] if len(sections) > 1 else []

    # If no --- separators, check if first section has a tree
    if not tree_sections:
        # Remove ref lines and subtree defs from first section and parse
        non_ref_lines = [
            line
            for line in first_section_clean.split("\n")
            if not REF_DEF.match(line.strip())
        ]
        remaining = "\n".join(non_ref_lines)
        if remaining.strip():
            tree_sections = [remaining]

    for section in tree_sections:
        if not section.strip():
            continue

        # Prepend shared refs so they're available during parsing
        full_section = shared_refs_text + section

        # Expand shared subtrees in this section
        if shared_subtrees:
            full_section = _expand_subtrees(full_section, shared_subtrees)

        # Parse this section (subtrees already expanded)
        tree = parse_action_tree(
            full_section, subtrees={}
        )  # Pass empty to skip re-extraction

        # The root node's name is the character id
        if tree.roots:
            char_id = tree.roots[0].name
            # Flatten: the character's children become the new roots
            tree.roots = tree.roots[0].children
            result[char_id] = tree

    return result


def get_paths(tree: ActionTree) -> list[list[str]]:
    """Get all paths from root to action nodes (complete actions)."""
    return [path for path, _ in get_action_nodes(tree)]


if __name__ == "__main__":
    # Test multi-tree parsing with shared refs AND subtrees AND facets
    example = """
$enemies = goblin-1, slime-1
$allies = hero, mira, rikku
$mixables = potion, ether, antidote, bomb-fragment

@items:
  ? Use an item from inventory
  potion [3 left]:
    ? Restore 50 HP
    $allies
  ether [2 left]:
    ? Restore 30 MP
    $allies

---
hero:
  ? Aether, the Blade Dancer
  attack:
    ? Strike with your blade
    $enemies
  skills:
    ? Spend MP for special abilities
    crescent-arc [8 MP]:
      ? Sweeping slash hitting all foes
      all-enemies
    blade-storm [20 MP]:
      ? Devastating flurry on one enemy
      $enemies
    multi-strike [12 MP] {2}:
      ? Hit exactly two targets
      $enemies
      $allies
  @items
  defend

---
rikku:
  ? Rikku, the Alchemist
  attack:
    $enemies
  skills:
    concoct [4 MP] {2}:
      ? Combine two items for a special effect
      $mixables
    throw {+}:
      ? Hurl items at the enemy - more items, more damage
      $mixables
    multi-heal [10 MP] {1..3}:
      ? Heal 1 to 3 allies
      $allies
  @items
  defend
"""

    trees = parse_multi_action_trees(example)
    for char_id, tree in trees.items():
        print(f"\n=== {char_id}'s Tree ===")
        print("Roots:", [r.name for r in tree.roots])
        print("\nAll Action Paths:")
        for path in get_paths(tree):
            print(f"  {' > '.join(path)}")

        print("\nAction nodes:")
        for path, node in get_action_nodes(tree):
            schema = build_action_schema(node, path, tree.refs)
            facet_names = ", ".join(schema.facets.keys()) or "(none)"
            print(f"  {' > '.join(path)}: facets={facet_names}")

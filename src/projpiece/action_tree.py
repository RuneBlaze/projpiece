"""
Action Tree Parser

Format:
  $ref = val1, val2, val3     # define a reference

  node-name:                   # branch node (has children)
    ? description text         # help text for parent node
    child-node:                # nested branch
      $ref                     # expands to leaves from reference
    leaf-node                  # leaf (no colon, no children)
    leaf [annotation]          # leaf with annotation like [8 MP]
"""

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ActionNode:
    name: str
    description: Optional[str] = None
    annotation: Optional[str] = None  # e.g., "8 MP", "HP < 50%"
    children: list["ActionNode"] = field(default_factory=list)

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def __repr__(self) -> str:
        return self._repr(0)

    def _repr(self, indent: int) -> str:
        pad = "  " * indent
        parts = [f"{pad}{self.name}"]
        if self.annotation:
            parts[0] += f" [{self.annotation}]"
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


# Regex patterns
REF_DEF = re.compile(r"^\$(\w[\w-]*)\s*=\s*(.+)$")
NODE_LINE = re.compile(r"^(\s*)([\w][\w-]*)\s*(?:\[([^\]]+)\])?\s*(:)?$")
DESC_LINE = re.compile(r"^(\s*)\?\s*(.+)$")
REF_USE = re.compile(r"^(\s*)\$([\w][\w-]*)$")
SUBTREE_DEF = re.compile(r"^@(\w[\w-]*)\s*:$")
SUBTREE_USE = re.compile(r"^(\s*)@(\w[\w-]*)$")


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

        # Node line: name or name [annotation] or name: (branch)
        node_match = NODE_LINE.match(raw_line)
        if node_match:
            name = node_match.group(2)
            annotation = node_match.group(3)  # might be None
            has_children = node_match.group(4) == ":"

            node = ActionNode(name=name, annotation=annotation)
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
            l for l in first_section_clean.split("\n") if not REF_DEF.match(l.strip())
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
    """Get all paths from root to leaves (complete actions)."""
    paths = []

    def walk(node: ActionNode, path: list[str]):
        current = node.name
        if node.annotation:
            current += f" [{node.annotation}]"
        new_path = path + [current]

        if node.is_leaf():
            paths.append(new_path)
        else:
            for child in node.children:
                walk(child, new_path)

    for root in tree.roots:
        walk(root, [])

    return paths


if __name__ == "__main__":
    # Test multi-tree parsing with shared refs AND subtrees
    example = """
$enemies = goblin-1, slime-1
$allies = hero, mira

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
  @items
  defend

---
mira:
  ? Mira, the White Mage
  attack:
    $enemies
  skills:
    cure [12 MP]:
      ? Restore HP to an ally
      $allies
    protect [10 MP]:
      ? Raise defense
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

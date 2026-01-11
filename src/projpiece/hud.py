"""Terminal HUD for JRPG Battle System.

Data-driven display based on <ui-hints> in XML.
Keyboard navigation for action tree selection.
"""

import os
import sys
from dataclasses import dataclass, field
from lxml import etree
import readchar
from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text
from rich.panel import Panel
from rich.table import Table
from rich import box

from .action_tree import ActionNode, ActionTree, get_paths

console = Console()


@dataclass
class StatHint:
    id: str
    attr: str
    max_attr: str
    symbol: str = ""
    color: str = "white"
    for_row: str | None = None  # None = all rows


@dataclass
class RowHint:
    id: str
    xpath: str
    label: str = ""


@dataclass
class UIHints:
    rows: list[RowHint] = field(default_factory=list)
    stats: list[StatHint] = field(default_factory=list)


@dataclass
class BattleLog:
    entries: list[tuple[str, str, bool]] = field(default_factory=list)  # (marker, text, is_markdown)
    max_visible: int = 12

    def add(self, text: str, marker: str = "", is_markdown: bool = False):
        self.entries.append((marker, text, is_markdown))

    def render(self, dim: bool = False) -> list:
        visible = self.entries[-self.max_visible:]
        lines = []
        for marker, text, is_markdown in visible:
            if is_markdown:
                prefix = f"{marker} " if marker else "  "
                lines.append(Markdown(f"{prefix}{text}"))
                continue
            style = "dim" if dim else ""
            if marker == "★":
                style = "bold cyan"
            elif marker == "▶":
                style = "bold yellow"
            elif marker == "δ":
                style = "dim magenta"
            elif marker == "⚠":
                style = "bold red"
            prefix = f"{marker} " if marker else "  "
            lines.append(Text(f"{prefix}{text}", style=style))
        return lines


def parse_ui_hints(root: etree._Element) -> UIHints:
    """Parse <ui-hints> from XML."""
    hints = UIHints()

    ui_elem = root.find(".//ui-hints")
    if ui_elem is None:
        # Default hints if not specified
        hints.rows = [
            RowHint(id="enemies", xpath="//enemy", label="front"),
            RowHint(id="party", xpath="//character", label="back"),
        ]
        hints.stats = [
            StatHint(id="hp", attr="hp", max_attr="max-hp"),
        ]
        return hints

    for row_elem in ui_elem.findall("row"):
        hints.rows.append(RowHint(
            id=row_elem.get("id", ""),
            xpath=row_elem.get("xpath", ""),
            label=row_elem.get("label", ""),
        ))

    for stat_elem in ui_elem.findall("stat"):
        hints.stats.append(StatHint(
            id=stat_elem.get("id", ""),
            attr=stat_elem.get("attr", ""),
            max_attr=stat_elem.get("max", ""),
            symbol=stat_elem.get("symbol", ""),
            color=stat_elem.get("color", "white"),
            for_row=stat_elem.get("for"),
        ))

    return hints


def format_status(status_elem: etree._Element) -> str:
    """Format a status element for display."""
    name = status_elem.get("id", "?")
    stacks = status_elem.get("stacks")
    turns = status_elem.get("turns")
    if stacks:
        return f"{name}×{stacks}"
    elif turns:
        return f"{name}:{turns}"
    return name


def get_entity_stats(entity: etree._Element, stat_hints: list[StatHint], row_id: str) -> list[Text]:
    """Get formatted stats for an entity based on hints."""
    parts = []

    # Stats are directly on the entity element (or nested <stats> for backwards compat)
    stats_elem = entity.find("stats")
    source = stats_elem if stats_elem is not None else entity

    for hint in stat_hints:
        # Skip if this stat is for a different row
        if hint.for_row and hint.for_row != row_id:
            continue

        current = source.get(hint.attr)
        maximum = source.get(hint.max_attr)

        if current is not None:
            if maximum:
                # Add space after symbol for alignment
                text = f"{hint.symbol} {current}/{maximum}" if hint.symbol else f"{current}/{maximum}"
            else:
                text = f"{hint.symbol} {current}" if hint.symbol else current
            parts.append(Text(text, style=hint.color))

    return parts


def get_entity_statuses(entity: etree._Element) -> list[str]:
    """Get all status effects on an entity."""
    statuses = []
    for status in entity.xpath(".//status/status"):
        statuses.append(format_status(status))
    return statuses


def render_entity(
    entity: etree._Element,
    stat_hints: list[StatHint],
    row_id: str,
    is_current: bool = False,
    selected_action: str | None = None,
) -> Text:
    """Render a single entity."""
    name = entity.get("name") or entity.get("id", "???")

    # Build the display
    result = Text()

    # Name
    if is_current:
        result.append("▶ ", style="bold green")
    result.append(name, style="bold")
    result.append(" ")

    # Stats
    stats = get_entity_stats(entity, stat_hints, row_id)
    for i, stat in enumerate(stats):
        result.append(stat)
        if i < len(stats) - 1:
            result.append(" ")

    # Statuses
    statuses = get_entity_statuses(entity)
    if statuses:
        result.append(" ")
        result.append(f"[{' '.join(statuses)}]", style="yellow")

    # Selected action (below name)
    if selected_action:
        result.append(f"\n   → {selected_action}", style="dim")

    return result


def render_row(
    root: etree._Element,
    row_hint: RowHint,
    stat_hints: list[StatHint],
    current_actor: str | None = None,
    selected_actions: dict[str, str] | None = None,
) -> Text:
    """Render a row of entities."""
    selected_actions = selected_actions or {}
    entities = root.xpath(row_hint.xpath)

    result = Text()
    for i, entity in enumerate(entities):
        entity_id = entity.get("id", "")
        is_current = entity_id == current_actor
        selected = selected_actions.get(entity_id)

        entity_text = render_entity(entity, stat_hints, row_hint.id, is_current, selected)
        result.append(entity_text)

        if i < len(entities) - 1:
            result.append("    ")  # spacing between entities

    return result


def render_battle_hud(
    state: str,
    log: BattleLog,
    current_actor: str | None = None,
    selected_actions: dict[str, str] | None = None,
    phase: str = "resolve",  # "select" or "resolve"
) -> None:
    """Render the full battle HUD."""
    root = etree.fromstring(state.encode())
    hints = parse_ui_hints(root)

    console.clear()

    # Build content for the battlefield box
    battlefield_lines = []
    for i, row_hint in enumerate(hints.rows):
        row_text = render_row(root, row_hint, hints.stats, current_actor, selected_actions)
        battlefield_lines.append(row_text)
        # Add separator between rows (but not after last)
        if i < len(hints.rows) - 1:
            battlefield_lines.append(Text("─" * 50, style="dim"))

    # Combine into a single Text object
    combined = Text()
    for i, line in enumerate(battlefield_lines):
        combined.append(line)
        if i < len(battlefield_lines) - 1:
            combined.append("\n")

    # Render as boxed panel
    battlefield_panel = Panel(
        combined,
        box=box.ROUNDED,
        padding=(0, 1),
    )
    console.print(battlefield_panel)

    # Render log
    log_lines = log.render(dim=(phase == "select"))
    for line in log_lines:
        console.print(line)

    if not log_lines:
        console.print()  # Empty line if no log


def render_action_menu(
    node: ActionNode,
    cursor: int,
    path: list[str],
    character_name: str,
) -> None:
    """Render the action selection menu."""
    # Build breadcrumb
    breadcrumb = character_name
    if path:
        breadcrumb += " › " + " › ".join(path)

    lines = []
    for i, child in enumerate(node.children):
        prefix = "▶ " if i == cursor else "  "
        name = child.name
        suffix = ""
        desc = child.description

        if child.annotation:
            suffix = f"  [{child.annotation}]"

        style = "bold" if i == cursor else ""
        lines.append((prefix, name, suffix, style, desc, i == cursor))

    # Calculate width
    max_name = max(len(line[1]) for line in lines) if lines else 10
    max_suffix = max(len(line[2]) for line in lines) if lines else 0
    width = max(len(breadcrumb) + 4, max_name + max_suffix + 8, 50)

    # Render panel
    content = Text()
    for prefix, name, suffix, style, desc, is_selected in lines:
        content.append(prefix, style="green" if prefix.strip() else "")
        content.append(name.ljust(max_name + 2), style=style)
        content.append(suffix, style="dim")
        content.append("\n")

    # Show description of selected item at bottom
    selected_desc = None
    for line in lines:
        if line[5]:  # is_selected
            selected_desc = line[4]
            break

    if selected_desc:
        content.append("─" * (width - 6) + "\n", style="dim")
        content.append(f"  {selected_desc}", style="italic dim")

    panel = Panel(
        content,
        title=breadcrumb,
        title_align="left",
        box=box.ROUNDED,
        width=min(width, console.width - 4),
    )
    console.print(panel)
    console.print("     ↑↓ move   z/→/↵ select   x/←/esc back", style="dim")


def select_action_keyboard(
    tree: ActionTree,
    character_name: str,
    state: str,
    log: BattleLog,
    current_actor: str,
    selected_actions: dict[str, str],
) -> list[str] | None:
    """Navigate action tree with keyboard, return selected path."""

    # Create a virtual root that contains tree.roots as children
    virtual_root = ActionNode(name="root", children=tree.roots)

    def navigate(node: ActionNode, path: list[str]) -> list[str] | None:
        if not node.children:
            return path  # Leaf node, selection complete

        cursor = 0

        while True:
            # Render full screen
            render_battle_hud(state, log, current_actor, selected_actions, phase="select")
            render_action_menu(node, cursor, path, character_name)

            # Read key
            key = readchar.readkey()

            if key == readchar.key.UP:
                cursor = (cursor - 1) % len(node.children)
            elif key == readchar.key.DOWN:
                cursor = (cursor + 1) % len(node.children)
            elif key in (readchar.key.RIGHT, readchar.key.ENTER, "\r", "\n", "z", "Z"):
                # Select / drill in
                selected = node.children[cursor]
                new_path = path + [selected.name]

                if selected.is_leaf():
                    return new_path
                else:
                    result = navigate(selected, new_path)
                    if result is not None:
                        return result
                    # If None, user pressed back, continue this menu
            elif key in (readchar.key.LEFT, readchar.key.BACKSPACE, "\x7f", "x", "X", "\x1b"):
                # Back (includes Esc which is \x1b)
                return None
            elif key in ("q", "\x03"):  # q or Ctrl+C
                raise KeyboardInterrupt

    return navigate(virtual_root, [])


def abbreviate_action(path: list[str], max_len: int = 20) -> str:
    """Abbreviate an action path for display."""
    full = "›".join(path)
    if len(full) <= max_len:
        return full

    # Try abbreviating middle parts
    if len(path) >= 3:
        return f"{path[0][:3]}›..›{path[-1]}"
    elif len(path) == 2:
        return f"{path[0][:4]}›{path[-1]}"
    else:
        return path[0][:max_len]


def get_path_description(tree: ActionTree, path: list[str]) -> str:
    """Extract descriptions from nodes along the action path.

    Returns the most relevant description (first non-empty one found
    while traversing the path, prioritizing skill/action nodes over targets).
    """
    if not path:
        return ""

    descriptions = []
    nodes = tree.roots

    for step in path:
        found = None
        for node in nodes:
            if node.name == step:
                found = node
                break

        if found is None:
            break

        if found.description:
            descriptions.append(found.description)

        nodes = found.children

    # Return first meaningful description (usually the skill, not the target)
    return descriptions[0] if descriptions else ""


# === Demo / Test ===

if __name__ == "__main__":
    from .action_tree import parse_multi_action_trees

    test_state = """
    <game-state turn="1">
      <ui-hints>
        <row id="enemies" xpath="//enemy" label="front"/>
        <row id="party" xpath="//character" label="back"/>
        <stat id="hp" attr="hp" max="max-hp" symbol="♥" color="red"/>
        <stat id="mp" attr="mp" max="max-mp" symbol="◆" color="blue" for="party"/>
      </ui-hints>
      <party>
        <character id="hero" name="Aether" hp="120" max-hp="150" mp="45" max-mp="60">
          <status/>
        </character>
        <character id="mira" name="Mira" hp="80" max-hp="80" mp="100" max-mp="100">
          <status/>
        </character>
      </party>
      <battlefield>
        <enemies>
          <enemy id="goblin1" name="Goblin Scout" hp="25" max-hp="35">
            <status>
              <status id="poison" stacks="2"/>
            </status>
          </enemy>
          <enemy id="slime1" name="Blue Slime" hp="50" max-hp="50">
            <status/>
          </enemy>
        </enemies>
      </battlefield>
    </game-state>
    """

    test_tree_dsl = """
$enemies = goblin1, slime1
$allies = hero, mira

---
hero:
  attack:
    $enemies
  skills:
    crescent-arc [8 MP]:
      all-enemies
    blade-storm [20 MP]:
      $enemies
  items:
    potion [3 left]:
      $allies
  defend
"""

    trees = parse_multi_action_trees(test_tree_dsl)
    hero_tree = trees.get("hero")

    log = BattleLog()
    log.add("Poison sears the goblin's blood! (-10 HP)")
    log.add("Battle begins!", marker="★")

    if hero_tree:
        try:
            selected = select_action_keyboard(
                tree=hero_tree,
                character_name="Aether",
                state=test_state,
                log=log,
                current_actor="hero",
                selected_actions={},
            )
            console.clear()
            console.print(f"Selected: {' › '.join(selected)}" if selected else "Cancelled")
        except KeyboardInterrupt:
            console.clear()
            console.print("Quit")

"""Terminal HUD for JRPG Battle System.

Data-driven display based on <ui-hints> in XML.
Keyboard navigation for action tree selection.
"""

import re
from dataclasses import dataclass, field

import readchar
from lxml import etree
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from .action_tree import (
    ActionNode,
    ActionSchema,
    ActionTree,
    Facet,
    Selection,
    build_action_schema,
    is_action_node,
)

console = Console()


def xml_to_compact(xml_str: str, indent_size: int = 2) -> str:
    """Convert XML to a compact indentation-based format that omits closing tags.

    Example output:
        game-state turn="1"
          party
            character id="hero" name="Aether" hp="120" max-hp="150"
              skills
                skill id="attack" name="Attack"
              status
          battlefield
            enemies
              enemy id="goblin1" hp="35"
    """
    from lxml import etree

    try:
        root = etree.fromstring(xml_str.encode())
    except Exception as e:
        return f"XML parse error: {e}"

    lines = []

    def format_element(elem: etree._Element, depth: int = 0):
        # Skip comments and other non-element nodes
        if not isinstance(elem.tag, str):
            return

        indent = " " * (depth * indent_size)

        # Build the element line: tag + attributes
        parts = [elem.tag]
        for attr, value in elem.attrib.items():
            # Truncate long values
            if len(value) > 40:
                value = value[:37] + "..."
            parts.append(f'{attr}="{value}"')

        line = indent + " ".join(parts)

        # Add text content if present (truncated)
        if elem.text and elem.text.strip():
            text = " ".join(elem.text.strip().split())  # normalize whitespace
            if len(text) > 60:
                text = text[:57] + "..."
            line += f" :: {text}"

        lines.append(line)

        # Recurse into children
        for child in elem:
            format_element(child, depth + 1)

    format_element(root)
    return "\n".join(lines)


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
class LogEntry:
    marker: str
    text: str
    is_markdown: bool = False
    indent: int | None = None


@dataclass
class BattleLog:
    entries: list[LogEntry] = field(default_factory=list)
    max_visible: int | None = None

    def add(self, text: str, marker: str = "", is_markdown: bool = False, indent: int | None = None):
        self.entries.append(LogEntry(marker=marker, text=text, is_markdown=is_markdown, indent=indent))

    def add_patch_changes(self, changes: list[str]):
        for change in changes:
            self.add(change, marker="├─", indent=2)

    def reset(self):
        self.entries.clear()

    def _default_indent(self, entry: LogEntry, prev_entry: LogEntry | None) -> int:
        marker = entry.marker
        if marker in {"│", "├─", "└─"}:
            return 2
        if marker in {"⚠"}:
            return 2 if prev_entry else 0
        if marker == "★":
            if prev_entry and (prev_entry.indent == 2 or prev_entry.marker in {"▶", "◎"}):
                return 2
            return 0
        return 0

    def render(self, dim: bool = False) -> list:
        visible = self.entries if self.max_visible is None else self.entries[-self.max_visible:]
        lines = []
        prev_entry: LogEntry | None = None
        for entry in visible:
            marker = entry.marker
            text = entry.text
            indent = entry.indent
            if indent is None:
                indent = self._default_indent(entry, prev_entry)
                entry.indent = indent

            prefix = " " * indent
            style = "dim" if dim else ""

            if marker == "★" and indent > 0:
                prefix = f"{prefix}└─ ★ "
                style = "bold cyan"
            elif marker in {"├─", "└─"}:
                prefix = f"{prefix}{marker} "
                style = "dim"
            elif marker == "│":
                prefix = f"{prefix}│ "
                style = "dim"
            else:
                if marker:
                    prefix = f"{prefix}{marker} "
                if marker == "★":
                    style = "bold cyan"
                elif marker == "▶":
                    style = "bold yellow"
                elif marker == "◎":
                    style = "bold magenta"
                elif marker == "⚠":
                    style = "bold red"
                elif marker == "→":
                    style = "dim cyan"
                elif marker == "✓":
                    style = "bold green"
                elif marker == "✗":
                    style = "bold red"

            if entry.is_markdown:
                lines.append(Markdown(f"{prefix}{text}"))
            else:
                lines.append(Text(f"{prefix}{text}", style=style))
            prev_entry = entry
        return lines


@dataclass
class FacetWidgetState:
    cursor: int = 0
    selected: set[int] = field(default_factory=set)


@dataclass
class FacetSelectionState:
    schema: ActionSchema
    interactive: list[str]
    active_index: int = 0
    selections: dict[str, set[str]] = field(default_factory=dict)
    widget_states: dict[str, FacetWidgetState] = field(default_factory=dict)


def is_numeric_range(options: tuple[str, ...]) -> bool:
    if not options:
        return False
    if not all(o.isdigit() for o in options):
        return False
    numbers = [int(o) for o in options]
    numbers.sort()
    return numbers == list(range(numbers[0], numbers[-1] + 1))


def derive_widget(facet: Facet) -> str:
    n = len(facet.options)
    min_sel = facet.min
    max_sel = facet.max_effective

    if n == 0:
        return "EMPTY"
    if n == 1 and min_sel >= 1:
        return "IMPLICIT"
    if min_sel == max_sel == n:
        return "IMPLICIT"
    if min_sel == 1 and max_sel == 1:
        if is_numeric_range(facet.options):
            return "SLIDER"
        if n <= 4:
            return "RADIO_INLINE"
        return "RADIO_LIST"
    if n <= 8:
        return "CHECKBOX_INLINE"
    return "CHECKBOX_LIST"


def _facet_label(name: str) -> str:
    if name == "target":
        return "Targets"
    return name.replace("_", " ").title()


def _facet_pick_desc(facet: Facet) -> str:
    return facet.describe()


def _init_facet_selection_state(schema: ActionSchema) -> FacetSelectionState:
    selections = schema.trivial_facets()
    interactive = [name for name, facet in schema.facets.items() if not facet.is_trivial()]
    widget_states = {name: FacetWidgetState() for name in interactive}
    return FacetSelectionState(
        schema=schema,
        interactive=interactive,
        active_index=0,
        selections=selections,
        widget_states=widget_states,
    )


def _facet_is_single_select(facet: Facet) -> bool:
    return facet.min == 1 and facet.max_effective == 1


def _facet_valid(facet: Facet, selection: set[str]) -> bool:
    return facet.validate(selection)


def _all_facets_valid(schema: ActionSchema, selections: dict[str, set[str]]) -> bool:
    return schema.validate(selections)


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


def ellipsize(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    return text[: max_len - 3] + "..."


def _format_round_header(round_num: int | None, width: int) -> str:
    label = f"Round {round_num}" if round_num is not None else "Round ?"
    prefix = f"─── {label} "
    fill = max(0, width - len(prefix))
    return prefix + ("─" * fill)


def _get_round_number(root: etree._Element, round_num: int | None) -> int | None:
    if round_num is not None:
        return round_num
    turn = root.get("turn")
    if turn and turn.isdigit():
        return int(turn)
    return None


def _build_entity_lookup(root: etree._Element, hints: UIHints) -> dict[str, tuple[etree._Element, str]]:
    lookup: dict[str, tuple[etree._Element, str]] = {}
    for row in hints.rows:
        for entity in root.xpath(row.xpath):
            entity_id = entity.get("id")
            if entity_id:
                lookup[entity_id] = (entity, row.id)
    return lookup


def _format_entity_stats(entity: etree._Element, stat_hints: list[StatHint], row_id: str) -> str:
    stats = get_entity_stats(entity, stat_hints, row_id)
    return "  ".join(stat.plain for stat in stats if stat.plain)


def _format_selection_path(path: list[str]) -> str:
    if not path:
        return ""
    if len(path) <= 2:
        return " › ".join(path)
    return " › ".join(path[-2:])


def render_entity(
    entity: etree._Element,
    stat_hints: list[StatHint],
    row_id: str,
    is_current: bool = False,
    selected_action: list[str] | None = None,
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
        result.append(f"\n   → {' › '.join(selected_action)}", style="dim")

    return result


def render_row(
    root: etree._Element,
    row_hint: RowHint,
    stat_hints: list[StatHint],
    current_actor: str | None = None,
    selected_actions: dict[str, list[str]] | None = None,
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


def get_event_log(root: etree._Element, max_events: int = 8) -> list[str]:
    """Extract recent events from <action-log>."""
    events = []
    action_log = root.find(".//action-log")
    if action_log is not None:
        for event in action_log.findall("event"):
            text = event.text or ""
            turn = event.get("turn", "")
            if turn:
                events.append(f"[{turn}] {text}")
            else:
                events.append(text)
    return events[-max_events:]  # Return most recent


def build_battle_hud_renderables(
    state: str,
    log: BattleLog,
    current_actor: str | None = None,
    selected_actions: dict[str, list[str]] | None = None,
    phase: str = "resolve",  # "select" or "resolve"
    round_num: int | None = None,
) -> list:
    """Build renderables for the full battle HUD."""
    root = etree.fromstring(state.encode())
    hints = parse_ui_hints(root)
    renderables: list = []

    width = max(40, min(console.width, 80))
    round_display = _get_round_number(root, round_num)
    header = _format_round_header(round_display, width)
    renderables.append(Text(header, style="bold"))
    renderables.append(Text(""))

    all_entities = []
    for row in hints.rows:
        all_entities.extend(root.xpath(row.xpath))
    max_name_len = max((len(e.get("name") or e.get("id", "???")) for e in all_entities), default=10)
    max_name_len = min(max_name_len, max(10, width // 3))
    front_divider_indent = max(6, min(18, max_name_len))

    for i, row_hint in enumerate(hints.rows):
        for entity in root.xpath(row_hint.xpath):
            name = entity.get("name") or entity.get("id", "???")
            line = Text("  ")
            entity_id = entity.get("id", "")
            if entity_id and entity_id == current_actor:
                line.append("▶ ", style="bold yellow")
            line.append(ellipsize(name, max_name_len).ljust(max_name_len), style="bold")
            stats = get_entity_stats(entity, hints.stats, row_hint.id)
            if stats:
                line.append("  ")
                for idx, stat in enumerate(stats):
                    line.append(stat)
                    if idx < len(stats) - 1:
                        line.append("  ")
            statuses = get_entity_statuses(entity)
            if statuses:
                line.append("  ")
                line.append(f"[{' '.join(statuses)}]", style="yellow")
            renderables.append(line)
        if i < len(hints.rows) - 1:
            renderables.append(Text(" " * front_divider_indent + "─ ─ ─", style="dim"))

    inventory = root.xpath("//party/inventory/item")
    if inventory:
        items = []
        for item in inventory:
            name = item.get("name") or item.get("id", "item")
            qty = item.get("qty", "0")
            items.append(f"{name.lower()} ×{qty}")
        if items:
            renderables.append(Text("  " + "   ".join(items)))

    renderables.append(Text(""))
    renderables.append(Text("─" * width, style="dim"))

    selected_actions = selected_actions or {}
    if selected_actions:
        for row in hints.rows:
            for entity in root.xpath(row.xpath):
                entity_id = entity.get("id", "")
                if entity_id not in selected_actions:
                    continue
                name = entity.get("name") or entity_id
                path = _format_selection_path(selected_actions[entity_id])
                line = Text("▶ ", style="bold yellow")
                line.append(f"{name} › {path}  ", style="bold")
                line.append("✓", style="bold green")
                renderables.append(line)

    log_lines = log.render(dim=(phase == "select"))
    for line in log_lines:
        renderables.append(line)
    return renderables


def render_battle_hud(
    state: str,
    log: BattleLog,
    current_actor: str | None = None,
    selected_actions: dict[str, list[str]] | None = None,
    phase: str = "resolve",  # "select" or "resolve"
    round_num: int | None = None,
    clear: bool = True,
) -> None:
    """Render the full battle HUD."""
    if clear:
        console.clear()
    for renderable in build_battle_hud_renderables(
        state,
        log,
        current_actor=current_actor,
        selected_actions=selected_actions,
        phase=phase,
        round_num=round_num,
    ):
        console.print(renderable)


def render_debug_view(state: str) -> None:
    """Render the full game state in compact format for debugging."""
    compact = xml_to_compact(state)
    panel = Panel(
        compact,
        title="[bold]Game State (Debug)[/bold]",
        title_align="left",
        box=box.ROUNDED,
        padding=(0, 1),
    )
    console.clear()
    console.print(panel)
    console.print("     Press any key to return...", style="dim")


def build_action_menu_renderables(
    node: ActionNode,
    cursor: int,
    path: list[str],
    character_name: str,
    entity_lookup: dict[str, tuple[etree._Element, str]],
    stat_hints: list[StatHint],
    expand_selected: bool = False,
) -> list:
    """Build renderables for the action selection menu."""
    breadcrumb = character_name
    if path:
        breadcrumb += " › " + " › ".join(path)

    renderables: list = []
    renderables.append(Text(""))
    renderables.append(Text(f"▶ {breadcrumb}", style="bold yellow"))

    if not node.children:
        return renderables

    max_name = max(len(child.name) for child in node.children)
    max_name = min(max_name, max(10, console.width // 3))

    for i, child in enumerate(node.children):
        is_selected = i == cursor
        prefix = "  › " if is_selected else "    "
        if is_selected and expand_selected:
            name = child.name
        else:
            name = ellipsize(child.name, max_name)
        annotation = f"[{child.annotation}]" if child.annotation else ""
        desc = child.description or ""
        stats = ""
        entity_entry = entity_lookup.get(child.name)
        if entity_entry:
            entity, row_id = entity_entry
            stats = _format_entity_stats(entity, stat_hints, row_id)

        line = Text(prefix)
        line.append(name.ljust(max_name), style="bold" if is_selected else "")
        if annotation:
            line.append(f"  {annotation}", style="dim")
        if stats:
            line.append(f"  {stats}", style="dim")
        if desc:
            line.append(f"  {desc}")
        renderables.append(line)

    renderables.append(Text("  ↑↓ move   z select   x back   tab expand   d debug", style="dim"))
    return renderables


def _render_facet_header(
    name: str,
    facet: Facet,
    selection: set[str],
    active: bool,
) -> Text:
    label = _facet_label(name)
    pick_desc = _facet_pick_desc(facet)
    count = len(selection)
    valid = _facet_valid(facet, selection)
    status = "✓" if valid else "…"
    if facet.min == facet.max_effective == 1:
        desc = f"{pick_desc}: {status}"
    else:
        desc = f"{pick_desc}: {count} selected {status}"
    prefix = "▶ " if active else "  "
    style = "bold yellow" if active else "bold"
    return Text(f"{prefix}{label} ({desc})", style=style)


def _render_slider_line(
    options: tuple[str, ...],
    cursor: int,
) -> Text:
    segments = []
    for i, opt in enumerate(options):
        label = f"[{opt}]"
        if i == cursor:
            segments.append(f"●{label}")
        else:
            segments.append(f" {label}")
    return Text("  " + "──".join(segments))


def _render_option_line(
    option: str,
    is_cursor: bool,
    is_selected: bool,
    is_multi: bool,
    stats: str = "",
) -> Text:
    cursor_mark = "› " if is_cursor else "  "
    if is_multi:
        marker = "[×]" if is_selected else "[ ]"
    else:
        marker = "(•)" if is_selected else "( )"
    prefix = f"  {cursor_mark}{marker} "
    line = Text(prefix)
    style = "bold" if is_cursor else ""
    if is_selected:
        style = f"{style} green".strip()
    line.append(option, style=style or None)
    if stats:
        line.append(f"  {stats}", style="dim")
    return line


def build_facet_menu_renderables(
    fs: FacetSelectionState,
    character_name: str,
    action_path: list[str],
    entity_lookup: dict[str, tuple[etree._Element, str]],
    stat_hints: list[StatHint],
) -> list:
    breadcrumb = character_name
    if action_path:
        breadcrumb += " › " + " › ".join(action_path)

    renderables: list = []
    renderables.append(Text(""))
    renderables.append(Text(f"▶ {breadcrumb}", style="bold yellow"))

    if not fs.interactive:
        return renderables

    for idx, name in enumerate(fs.interactive):
        facet = fs.schema.facets[name]
        state = fs.widget_states[name]
        selection = fs.selections.get(name, set())
        widget = derive_widget(facet)
        active = idx == fs.active_index

        renderables.append(_render_facet_header(name, facet, selection, active))

        if widget == "SLIDER":
            renderables.append(_render_slider_line(facet.options, state.cursor))
            continue

        for i, option in enumerate(facet.options):
            is_cursor = active and i == state.cursor
            is_selected = option in selection
            stats = ""
            if name == "target":
                entity_entry = entity_lookup.get(option)
                if entity_entry:
                    entity, row_id = entity_entry
                    stats = _format_entity_stats(entity, stat_hints, row_id)
            line = _render_option_line(
                option=option,
                is_cursor=is_cursor,
                is_selected=is_selected,
                is_multi=facet.max_effective != 1 or facet.min != 1,
                stats=stats,
            )
            renderables.append(line)

    hint = "  ↑↓ move   ←→ facet   z select   c confirm   x back"
    renderables.append(Text(hint, style="dim"))
    return renderables


def render_action_menu(
    node: ActionNode,
    cursor: int,
    path: list[str],
    character_name: str,
    entity_lookup: dict[str, tuple[etree._Element, str]],
    stat_hints: list[StatHint],
    expand_selected: bool = False,
) -> None:
    """Render the action selection menu."""
    for renderable in build_action_menu_renderables(
        node,
        cursor,
        path,
        character_name,
        entity_lookup,
        stat_hints,
        expand_selected=expand_selected,
    ):
        console.print(renderable)


def select_action_keyboard(
    tree: ActionTree,
    character_name: str,
    state: str,
    log: BattleLog,
    current_actor: str,
    selected_actions: dict[str, list[str]],
) -> Selection | None:
    """Navigate action tree with keyboard, return a Selection."""

    # Create a virtual root that contains tree.roots as children
    virtual_root = ActionNode(name="root", children=tree.roots)
    root = etree.fromstring(state.encode())
    hints = parse_ui_hints(root)
    entity_lookup = _build_entity_lookup(root, hints)

    # State
    node = virtual_root
    path: list[str] = []
    cursor = 0
    expand_selected = False
    stack: list[tuple[ActionNode, int, list[str]]] = []

    facet_selection: FacetSelectionState | None = None
    facet_path: list[str] = []

    def _build_renderables() -> list:
        renderables = build_battle_hud_renderables(
            state,
            log,
            current_actor=current_actor,
            selected_actions=selected_actions,
            phase="select",
        )

        if facet_selection is not None:
            renderables += build_facet_menu_renderables(
                facet_selection,
                character_name,
                facet_path,
                entity_lookup,
                hints.stats,
            )
        else:
            renderables += build_action_menu_renderables(
                node,
                cursor,
                path,
                character_name,
                entity_lookup,
                hints.stats,
                expand_selected=expand_selected,
            )
        return renderables

    with Live(
        Group(*_build_renderables()),
        console=console,
        refresh_per_second=30,
        screen=True,
    ) as live:
        while True:
            live.update(Group(*_build_renderables()))
            key = readchar.readkey()

            # === FACET SELECTION MODE ===
            if facet_selection is not None:
                if not facet_selection.interactive:
                    return Selection(path=facet_path, facets=facet_selection.selections)

                current_name = facet_selection.interactive[facet_selection.active_index]
                facet = facet_selection.schema.facets[current_name]
                state_obj = facet_selection.widget_states[current_name]
                widget = derive_widget(facet)
                options = facet.options

                def _set_single(index: int) -> None:
                    state_obj.selected = {index}
                    facet_selection.selections[current_name] = {options[index]}

                if key == readchar.key.UP:
                    if options:
                        state_obj.cursor = (state_obj.cursor - 1) % len(options)
                        if widget == "SLIDER":
                            _set_single(state_obj.cursor)

                elif key == readchar.key.DOWN:
                    if options:
                        state_obj.cursor = (state_obj.cursor + 1) % len(options)
                        if widget == "SLIDER":
                            _set_single(state_obj.cursor)

                elif key in (readchar.key.LEFT, readchar.key.RIGHT):
                    if len(facet_selection.interactive) > 1:
                        delta = -1 if key == readchar.key.LEFT else 1
                        facet_selection.active_index = (
                            facet_selection.active_index + delta
                        ) % len(facet_selection.interactive)
                    elif widget == "SLIDER" and options:
                        delta = -1 if key == readchar.key.LEFT else 1
                        state_obj.cursor = (state_obj.cursor + delta) % len(options)
                        _set_single(state_obj.cursor)

                elif key in ("+", "="):
                    if widget == "SLIDER" and options:
                        state_obj.cursor = (state_obj.cursor + 1) % len(options)
                        _set_single(state_obj.cursor)

                elif key in ("-", "_"):
                    if widget == "SLIDER" and options:
                        state_obj.cursor = (state_obj.cursor - 1) % len(options)
                        _set_single(state_obj.cursor)

                elif key in ("z", "Z", " ", readchar.key.ENTER, "\r", "\n"):
                    if not options:
                        continue
                    if _facet_is_single_select(facet):
                        _set_single(state_obj.cursor)
                        if (
                            len(facet_selection.interactive) == 1
                            and _facet_valid(facet, facet_selection.selections.get(current_name, set()))
                        ):
                            if _all_facets_valid(facet_selection.schema, facet_selection.selections):
                                return Selection(
                                    path=facet_path,
                                    facets=facet_selection.selections,
                                )
                    else:
                        selected = set(facet_selection.selections.get(current_name, set()))
                        option = options[state_obj.cursor]
                        if option in selected:
                            selected.remove(option)
                        else:
                            if facet.max is not None and len(selected) >= facet.max:
                                selected = selected
                            else:
                                selected.add(option)
                        facet_selection.selections[current_name] = selected

                elif key in ("c", "C"):
                    if _all_facets_valid(facet_selection.schema, facet_selection.selections):
                        return Selection(path=facet_path, facets=facet_selection.selections)

                elif key in ("x", "X", readchar.key.LEFT, "\x1b"):
                    facet_selection = None
                    facet_path = []

                elif key in ("d", "D"):
                    live.stop()
                    render_debug_view(state)
                    readchar.readkey()
                    live.start()

                elif key in ("q", "\x03"):
                    raise KeyboardInterrupt

                continue

            # === NORMAL NAVIGATION MODE ===
            if key == readchar.key.UP:
                if node.children:
                    cursor = (cursor - 1) % len(node.children)
                    expand_selected = False
            elif key == readchar.key.DOWN:
                if node.children:
                    cursor = (cursor + 1) % len(node.children)
                    expand_selected = False
            elif key in (readchar.key.RIGHT, readchar.key.ENTER, "\r", "\n", "z", "Z"):
                if not node.children:
                    continue
                selected = node.children[cursor]
                new_path = path + [selected.name]

                if is_action_node(selected):
                    schema = build_action_schema(selected, new_path, tree.refs)
                    facet_selection = _init_facet_selection_state(schema)
                    facet_path = new_path
                    if not facet_selection.interactive:
                        return Selection(path=facet_path, facets=facet_selection.selections)
                    continue

                if selected.is_leaf():
                    return Selection(path=new_path, facets={})

                stack.append((node, cursor, path))
                node = selected
                path = new_path
                cursor = 0
                expand_selected = False
            elif key in (readchar.key.LEFT, readchar.key.BACKSPACE, "\x7f", "x", "X", "\x1b"):
                if not stack:
                    return None
                node, cursor, path = stack.pop()
                expand_selected = False
            elif key in ("d", "D"):
                live.stop()
                render_debug_view(state)
                readchar.readkey()
                live.start()
            elif key == "\t":
                expand_selected = not expand_selected
            elif key in ("q", "\x03"):
                raise KeyboardInterrupt


def abbreviate_action(path: list[str], max_len: int = 20) -> str:
    """Abbreviate an action path for display."""
    if not path:
        return ""
    if len(path) <= 2:
        return "›".join(path)
    return "›".join(path[-2:])


def get_path_description(tree: ActionTree, path: list[str]) -> str:
    """Extract descriptions from nodes along the action path.

    Returns the most relevant description (first non-empty one found
    while traversing the path, prioritizing skill/action nodes over targets).
    """
    if not path:
        return ""

    def _strip_annotation(step: str) -> str:
        return re.sub(r"\s*\[[^\]]+\]\s*$", "", step).strip()

    descriptions = []
    nodes = tree.roots

    for step in path:
        step_name = _strip_annotation(step)
        found = None
        for node in nodes:
            if node.name == step_name:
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

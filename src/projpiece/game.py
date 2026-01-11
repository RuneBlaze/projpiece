"""JRPG Game Loop with LLM-driven combat via Google GenAI function calling."""

import os
import re
from dataclasses import dataclass
from typing import Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types
from rich import print as rprint
from rich.panel import Panel
from rich.prompt import Prompt
from rich.syntax import Syntax
from rich.tree import Tree

from .action_tree import (
    ActionNode,
    ActionTree,
    get_paths,
    parse_multi_action_trees,
)
from .sigil import gather_hints, process_sigils
from .xml_patch import PatchChange, PatchResult, apply_patch
from .formula import build_context_from_xml, eval_formula
from .hud import (
    BattleLog,
    render_battle_hud,
    select_action_keyboard,
    abbreviate_action,
    get_path_description,
    console,
)

load_dotenv()

# === Data Classes ===


@dataclass
class PlannedAction:
    actor_id: str
    action_path: list[str] | None = None  # For party members (chosen by human)
    action_tree: ActionTree | None = None  # For party members
    enemy_action: str | None = None  # For enemies (pre-generated description)


# === Tool Declarations ===

generate_actions_declaration = {
    "name": "generate_actions",
    "description": "Generate action trees for all party members in a single DSL block.",
    "parameters": {
        "type": "object",
        "properties": {
            "action_trees_dsl": {
                "type": "string",
                "description": """All action trees in DSL format. Shared $refs and @subtrees are defined once at the top.
Use --- to separate each character's tree.

Syntax:
- $ref = val1, val2           # leaf reference (expands to leaves)
- @subtree:                   # subtree definition (reusable branch)
    node:
      children...
- @subtree                    # use subtree (expands as branch)

Example:

$enemies = goblin1, slime1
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
    crescent-arc [8 MP]:
      ? Sweeping slash
      all-enemies
  @items
  defend

---
mira:
  ? Mira, the White Mage
  attack:
    $enemies
  skills:
    cure [12 MP]:
      $allies
  @items
  defend
""",
            },
        },
        "required": ["action_trees_dsl"],
    },
}

generate_enemy_actions_declaration = {
    "name": "generate_enemy_actions",
    "description": "Pre-determine what actions each enemy will take this round.",
    "parameters": {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "description": "Array of enemy actions",
                "items": {
                    "type": "object",
                    "properties": {
                        "enemy_id": {
                            "type": "string",
                            "description": "The enemy's id",
                        },
                        "action": {
                            "type": "string",
                            "description": "The action path (e.g., 'slash > hero')",
                        },
                    },
                    "required": ["enemy_id", "action"],
                },
            },
        },
        "required": ["actions"],
    },
}

apply_patch_declaration = {
    "name": "apply_patch",
    "description": "Apply XML patch operations to modify the game state.",
    "parameters": {
        "type": "object",
        "properties": {
            "narration": {
                "type": "string",
                "description": "Flavor text describing what happens (be creative!)",
            },
            "ops": {
                "type": "array",
                "description": "List of patch operations",
                "items": {
                    "type": "object",
                    "properties": {
                        "op": {
                            "type": "string",
                            "enum": [
                                "set_attr",
                                "set_text",
                                "insert",
                                "remove",
                                "move",
                            ],
                        },
                        "path": {"type": "string"},
                        "attr": {"type": "string"},
                        "value": {"type": "string"},
                        "xml": {"type": "string"},
                        "position": {
                            "type": "string",
                            "enum": ["append", "prepend", "before", "after"],
                        },
                        "to": {"type": "string"},
                    },
                    "required": ["op", "path"],
                },
            },
            "done": {
                "type": "boolean",
                "description": "Set true to stop further tool calls for this phase.",
            },
        },
        "required": ["narration", "ops"],
    },
}

eval_formula_declaration = {
    "name": "eval_formula",
    "description": "Evaluate a Lua snippet with dice/chance helpers and return result/stdout. Globals: self, target, state; ids like hero/mira are globals. Non-identifier ids get an alias by replacing non-alnum with '_' and prefixing '_' if needed (goblin1 -> goblin_1). Use direct fields like self.atk/target.def (not self.stats.atk).",
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "self_id": {"type": "string"},
            "target_id": {"type": "string"},
            "seed": {"type": "integer"},
        },
        "required": ["code"],
    },
}

# === Prompts ===

PLANNING_PROMPT = """You are a JRPG battle system. Generate action trees for all party members for this round.

Action tree DSL format:
- $ref = val1, val2     # define reusable leaf references
- @subtree:             # define reusable subtree (shared across characters)
    node:
      children...
- @subtree              # use subtree (expands inline)
- node:                 # branch with children
  ? description         # help text
  $ref                  # expands to leaves
  leaf [annotation]     # terminal with cost info

Rules:
- Include ALL valid actions from each character's skills
- Only include skills they can afford (check MP)
- Define @items: subtree once with all usable items (qty > 0)
- Use @items in each character's tree to share inventory
- Add descriptions (?) from the skill's <description>
- Use $enemies and $allies refs

Call generate_actions with a map of character_id -> action_tree_dsl."""

ENEMY_PLANNING_PROMPT = """You are a JRPG battle AI. Decide what action each enemy will take this round.

Consider:
- Enemy skills and their effects
- Current HP of enemies and party members
- Tactical decisions (focus fire, use special abilities when appropriate)
- Be challenging but fair

Call generate_enemy_actions with a map of enemy_id -> action_path (e.g., "slash > hero")."""

RESOLVE_ACTION_PROMPT = """You are a JRPG battle engine. Execute this action by calling apply_patch.

You may call eval_formula to compute dice/chance results. It runs Lua 5.4 and returns:
{{"result": any, "stdout": "...", "error": "..."}}. Available in Lua: dice(), chance(), clamp(),
self, target, state, and entity id globals (hero, mira, goblin1, slime1, etc).
Use direct fields like hero.atk, mira.def, slime1.hp.

Actor: {actor}
Action: {action_path}
Description: {action_description}
Actor type: {actor_type}

Follow the action's description when resolving effects (damage formula, healing amount, status effects, etc.).

CRITICAL - Expression syntax uses DOUBLE BRACES:
- "{{{{ @hp - 25 | min: 0 }}}}" - subtract 25 from hp, floor at 0
- "{{{{ @mp - 8 }}}}" - subtract 8 from mp
- "{{{{ @hp + 50 | max: @max-hp }}}}" - add 50, cap at max-hp
- "{{{{ @qty - 1 }}}}" - decrement quantity

You MUST use {{{{ }}}} (double braces), not single braces!

Rules:
- Calculate damage: attacker's atk - defender's def (minimum 1)
- Deduct MP/item qty as needed
- Apply status effects
- DON'T modify turn order (handled separately)
- Remove enemies at 0 HP
- Log action in <action-log>
- Set done=true in apply_patch when the action is fully resolved
- If all targets are invalid/missing, do not apply ops; just narrate failure
- NEVER duplicate ops - each target should only be affected once per action
{active_effects}
Example ops for "hero attacks goblin1 for 20 damage":
[
  {{"op": "set_attr", "path": "//enemy[@id='goblin1']", "attr": "hp", "value": "{{{{ @hp - 20 | min: 0 }}}}"}},
  {{"op": "insert", "path": "//action-log", "position": "append", "xml": "<event>Aether strikes Goblin Scout for 20 damage!</event>"}}
]

Example ops for "slime attacks mira for 8 damage":
[
  {{"op": "set_attr", "path": "//character[@id='mira']", "attr": "hp", "value": "{{{{ @hp - 8 | min: 0 }}}}"}},
  {{"op": "insert", "path": "//action-log", "position": "append", "xml": "<event>Slime hits Mira for 8 damage!</event>"}}
]

Current game state:
{state}"""

ROUND_BOUNDARY_PROMPT = """You are a JRPG battle engine. Process round boundary effects by calling apply_patch.

You may call eval_formula to compute dice/chance results. It runs Lua 5.4 and returns:
{{"result": any, "stdout": "...", "error": "..."}}. Available in Lua: dice(), chance(), clamp(),
self, target, state, and entity id globals (hero, mira, goblin1, slime1, etc).
Use direct fields like hero.atk, mira.def, slime1.hp.

Round {round_num} is {phase}.

Tasks to process:
{tasks}

CRITICAL - Expression syntax uses DOUBLE BRACES:
- "{{{{ @hp - 25 | min: 0 }}}}" - subtract 25 from hp, floor at 0

Rules:
- Process each task with appropriate narration
- Log events in <action-log>
- Remove dead enemies (HP <= 0)
- Set done=true in apply_patch when all tasks are handled
- If all targets are invalid/missing, do not apply ops; just narrate failure

Current game state:
{state}"""

INITIAL_STATE = """<game-state turn="1">
  <ui-hints>
    <row id="enemies" xpath="//enemy" label="front"/>
    <row id="party" xpath="//character" label="back"/>
    <stat id="hp" attr="hp" max="max-hp" symbol="♥" color="red"/>
    <stat id="mp" attr="mp" max="max-mp" symbol="◆" color="blue" for="party"/>
  </ui-hints>
  <party>
    <character id="hero" name="Aether" class="Blade Dancer" hp="120" max-hp="150" mp="45" max-mp="60" atk="28" def="18" spd="24">
      <skills>
        <skill id="attack" name="Attack" mp="0">
          <description>A swift strike with your blade. Damage: 1d8 + atk - def/2</description>
        </skill>
        <skill id="crescent-arc" name="Crescent Arc" mp="8" target="all-enemies">
          <description>A sweeping slash that cuts through all foes in a wide arc. Damage: 2d6 + atk - def/2</description>
        </skill>
        <skill id="blade-storm" name="Blade Storm" mp="20" target="single">
          <description>Unleash a devastating flurry of strikes on one enemy. Damage: 3d6 + atk - def/2</description>
        </skill>
        <skill id="shadow-step" name="Shadow Step" mp="12" target="self">
          <description>Vanish into shadow, greatly increasing evasion for 2 turns.</description>
        </skill>
        <skill id="defend" name="Defend" mp="0" target="self">
          <description>Brace for impact, halving incoming damage until next turn.</description>
        </skill>
      </skills>
      <status />
    </character>
    <character id="mira" name="Mira" class="White Mage" hp="80" max-hp="80" mp="100" max-mp="100" atk="12" def="14" spd="18">
      <skills>
        <skill id="attack" name="Attack" mp="0">
          <description>A reluctant swing of your staff. Damage: 1d6 + atk - def/2</description>
        </skill>
        <skill id="cure" name="Cure" mp="12" target="single-ally">
          <description>Restore moderate HP to one ally with healing light. Heal: 2d6 + 6</description>
        </skill>
        <skill id="cura" name="Cura" mp="28" target="all-allies">
          <description>Bathe the entire party in restorative radiance. Heal: 2d6 + 4</description>
        </skill>
        <skill id="protect" name="Protect" mp="10" target="single-ally">
          <description>Raise an ally's defense for 3 turns.</description>
        </skill>
        <skill id="holy" name="Holy" mp="35" target="single">
          <description>Call down sacred light to smite a foe. Damage: 3d8 + mag - res/2</description>
        </skill>
        <skill id="defend" name="Defend" mp="0" target="self">
          <description>Brace for impact, halving incoming damage until next turn.</description>
        </skill>
      </skills>
      <status />
    </character>
    <inventory>
      <item id="potion" name="Potion" qty="3">
        <description>Restores 50 HP to one ally.</description>
      </item>
      <item id="ether" name="Ether" qty="2">
        <description>Restores 30 MP to one ally.</description>
      </item>
      <item id="phoenixdown" name="Phoenix Down" qty="1">
        <description>Revives a fallen ally with minimal HP.</description>
      </item>
      <item id="antidote" name="Antidote" qty="2">
        <description>Cures poison.</description>
      </item>
    </inventory>
  </party>
  <battlefield>
    <enemies>
      <enemy id="goblin1" name="Goblin Scout" hp="35" max-hp="35" atk="14" def="8" spd="20">
        <skills>
          <skill id="slash" name="Slash">
            <description>A crude but effective knife attack. Damage: 1d6 + atk - def/2</description>
          </skill>
          <skill id="throw-rock" name="Throw Rock">
            <description>Hurl a rock from a distance. Damage: 1d4 + atk - def/2</description>
          </skill>
        </skills>
        <status>
          <status id="poison" stacks="2" on="goblin1">
            <sigil when="round-start" auto="damage:goblin1:{{ @stacks * 5 }}"/>
            <sigil when="round-start" task="Narrate: goblin1 takes {{ @stacks * 5 }} poison damage"/>
            <sigil when="round-end" auto="@stacks -= 1; remove-self if @stacks = 0"/>
          </status>
        </status>
        <sigil when="enemy-ai" hint="Goblin Scout is cunning - prefers to throw rocks at mages"/>
      </enemy>
      <enemy id="slime1" name="Blue Slime" hp="50" max-hp="50" atk="10" def="6" spd="12">
        <skills>
          <skill id="tackle" name="Tackle">
            <description>Throw its gelatinous body at a target. Damage: 1d6 + atk - def/2</description>
          </skill>
          <skill id="dissolve" name="Dissolve" target="single">
            <description>Secrete acid that damages. Damage (100%): 2d4 + atk - def/2</description>
          </skill>
          <skill id="split" name="Split" condition="hp-below-50">
            <description>Divide into two smaller slimes when wounded.</description>
          </skill>
        </skills>
        <status />
        <sigil when="resolution" hint="slime1: weak to fire (2x damage), resistant to physical (half damage)"/>
        <sigil when="round-start" if="@hp &lt; 25" task="Blue Slime attempts to Split! Spawn slime-2 with half HP."/>
      </enemy>
    </enemies>
    <turn-order>
      <next actor="hero" />
      <queued actor="goblin1" />
      <queued actor="mira" />
      <queued actor="slime1" />
    </turn-order>
  </battlefield>
  <action-log />
</game-state>"""


# === Helper Functions ===


def get_turn_order(state: str) -> list[str]:
    """Extract the full turn order from state."""
    actors = []
    # Get next
    next_match = re.search(r'<next actor="([^"]+)"', state)
    if next_match:
        actors.append(next_match.group(1))
    # Get queued
    for match in re.finditer(r'<queued actor="([^"]+)"', state):
        actors.append(match.group(1))
    return actors


def get_party_ids(state: str) -> list[str]:
    """Get all party member IDs."""
    return re.findall(r'<character id="([^"]+)"', state)


def get_enemy_ids(state: str) -> list[str]:
    """Get all enemy IDs."""
    return re.findall(r'<enemy id="([^"]+)"', state)


def is_enemy(actor_id: str, state: str) -> bool:
    """Check if an actor is an enemy."""
    return f'enemy id="{actor_id}"' in state


def display_tree_rich(tree: ActionTree, title: str) -> None:
    """Display the action tree using rich Tree widget."""

    def add_nodes(rich_node, action_node: ActionNode):
        label = action_node.name
        if action_node.annotation:
            label += f" [dim]\\[{action_node.annotation}][/dim]"
        if action_node.description:
            label += f" [italic dim]- {action_node.description}[/italic dim]"
        child_rich = rich_node.add(label)
        for child in action_node.children:
            add_nodes(child_rich, child)

    rich_tree = Tree(f"[bold]{title}[/bold]")
    for root in tree.roots:
        root_label = root.name
        if root.annotation:
            root_label += f" [dim]\\[{root.annotation}][/dim]"
        if root.description:
            root_label += f" [italic dim]- {root.description}[/italic dim]"
        root_node = rich_tree.add(root_label)
        for child in root.children:
            add_nodes(root_node, child)
    rprint(rich_tree)


def _format_eval_log(code: str, result: object, stdout: str, error: str | None) -> str:
    snippet = " ".join(code.strip().split())
    if len(snippet) > 64:
        snippet = f"{snippet[:61]}..."
    parts = [f"lua: {snippet}"]
    if error:
        parts.append(f"error: {error}")
    else:
        if stdout.strip():
            out = " ".join(stdout.strip().split())
            if len(out) > 48:
                out = f"{out[:45]}..."
            parts.append(f"out: {out}")
        if result is not None:
            res = repr(result)
            if len(res) > 48:
                res = f"{res[:45]}..."
            parts.append(f"= {res}")
    return " | ".join(parts)


def _format_model_summary(text: str, *, is_thought: bool = False) -> str:
    label = "thought" if is_thought else "answer"
    stripped = text.strip()
    if stripped:
        return f"model {label}:\n{stripped}"
    return f"model {label}:"


def _format_patch_change(change: PatchChange) -> str:
    """Format a PatchChange for logging (verbose, no truncation)."""
    if change.op == "set_attr":
        return f"{change.path}.{change.attr}: {change.old_value} → {change.new_value}"
    elif change.op == "insert":
        return f"+{change.path}: {change.xml_snippet}"
    elif change.op == "remove":
        return f"-{change.path}"
    elif change.op == "move":
        return f"move: {change.path}"
    else:
        return f"{change.op}: {change.path}"


def choose_action_for_character(char_id: str, tree: ActionTree) -> list[str]:
    """Let player choose an action for a specific character."""
    paths = get_paths(tree)

    rprint(f"\n[bold cyan]{char_id}[/bold cyan] - Choose action:")
    for i, path in enumerate(paths, 1):
        rprint(f"  [cyan]{i:2}[/cyan]. {' > '.join(path)}")

    choice = Prompt.ask("Choice", default="1")

    try:
        idx = int(choice) - 1
        if 0 <= idx < len(paths):
            return paths[idx]
    except ValueError:
        pass

    return paths[0] if paths else ["defend"]


# === LLM Functions ===


def plan_round(
    client: genai.Client, state: str, model: str
) -> tuple[dict[str, ActionTree], dict[str, str]]:
    """Generate action trees for party and planned actions for enemies."""

    party_ids = get_party_ids(state)
    enemy_ids = get_enemy_ids(state)

    party_trees: dict[str, ActionTree] = {}
    enemy_actions: dict[str, str] = {}

    # Generate party action trees
    if party_ids:
        tools = types.Tool(function_declarations=[generate_actions_declaration])
        config = types.GenerateContentConfig(
            tools=[tools],
            system_instruction=PLANNING_PROMPT,
            temperature=0.7,
            thinking_config=types.ThinkingConfig(include_thoughts=True),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
        )

        response = client.models.generate_content(
            model=model,
            contents=[
                f"Generate action trees for party members: {party_ids}\n\nGame state:\n{state}"
            ],
            config=config,
        )

        for part in response.candidates[0].content.parts:
            if part.function_call and part.function_call.name == "generate_actions":
                dsl = part.function_call.args.get("action_trees_dsl", "")
                if dsl:
                    rprint("\n[dim]Action trees DSL:[/dim]")
                    rprint(Syntax(dsl, "yaml", theme="monokai", line_numbers=False))
                    party_trees = parse_multi_action_trees(dsl)

    # Generate enemy actions
    if enemy_ids:
        tools = types.Tool(function_declarations=[generate_enemy_actions_declaration])
        config = types.GenerateContentConfig(
            tools=[tools],
            system_instruction=ENEMY_PLANNING_PROMPT,
            temperature=0.7,
            thinking_config=types.ThinkingConfig(include_thoughts=True),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
        )

        response = client.models.generate_content(
            model=model,
            contents=[f"Plan actions for enemies: {enemy_ids}\n\nGame state:\n{state}"],
            config=config,
        )

        for part in response.candidates[0].content.parts:
            if (
                part.function_call
                and part.function_call.name == "generate_enemy_actions"
            ):
                actions_list = part.function_call.args.get("actions", [])
                rprint("\n[dim]Enemy planned actions:[/dim]")
                for item in actions_list:
                    eid = item.get("enemy_id", "")
                    action = item.get("action", "")
                    if eid and action:
                        enemy_actions[eid] = action
                        rprint(f"  [red]{eid}[/red]: {action}")

    return party_trees, enemy_actions


def resolve_action(
    client: genai.Client,
    state: str,
    actor: str,
    action_path: str,
    actor_type: str,
    model: str,
    log: BattleLog | None = None,
    refresh: Callable[[], None] | None = None,
    action_description: str = "",
) -> tuple[str, str, PatchResult | None]:
    """Resolve a single action."""

    # Gather resolution hints (damage modifiers, reactions, etc.)
    resolution_hints = gather_hints(state, "resolution")
    active_effects = ""
    if resolution_hints:
        effects_list = "\n".join(f"- {h}" for h in resolution_hints)
        active_effects = f"\nActive effects to consider:\n{effects_list}\n\n"

    tools = types.Tool(
        function_declarations=[apply_patch_declaration, eval_formula_declaration]
    )
    config = types.GenerateContentConfig(
        tools=[tools],
        temperature=0.7,
        thinking_config=types.ThinkingConfig(thinking_level="low", include_thoughts=True),
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode="ANY")
        ),
    )

    prompt = RESOLVE_ACTION_PROMPT.format(
        actor=actor,
        action_path=action_path,
        action_description=action_description or "(no description)",
        actor_type=actor_type,
        active_effects=active_effects,
        state=state,
    )

    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

    last_narration = ""
    last_result: PatchResult | None = None

    for _ in range(6):
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        if log is not None:
            for part in response.candidates[0].content.parts:
                if part.function_call:
                    continue
                text = getattr(part, "text", None)
                if text and text.strip():
                    is_thought = bool(getattr(part, "thought", False))
                    marker = "…" if is_thought else ">"
                    log.add(
                        _format_model_summary(text, is_thought=is_thought),
                        marker=marker,
                        is_markdown=True,
                    )
                    if refresh is not None:
                        refresh()

        handled_call = False
        for part in response.candidates[0].content.parts:
            if not part.function_call:
                continue

            if part.function_call.name == "eval_formula":
                args = part.function_call.args
                code = args.get("code", "")
                self_id = args.get("self_id") or actor
                target_id = args.get("target_id")
                seed = args.get("seed")
                try:
                    context = build_context_from_xml(
                        state, self_id=self_id, target_id=target_id, seed=seed
                    )
                    eval_result = eval_formula(code, context=context)
                    response_payload = {
                        "result": eval_result.result,
                        "stdout": eval_result.stdout,
                        "error": eval_result.error,
                    }
                    if log is not None:
                        log.add(
                            _format_eval_log(
                                code,
                                eval_result.result,
                                eval_result.stdout,
                                eval_result.error,
                            ),
                            marker="!" if eval_result.error else ">",
                        )
                        if refresh is not None:
                            refresh()
                except Exception as exc:
                    response_payload = {
                        "result": None,
                        "stdout": "",
                        "error": str(exc),
                    }
                    if log is not None:
                        log.add(_format_eval_log(code, None, "", str(exc)), marker="!")
                        if refresh is not None:
                            refresh()

                contents.append(
                    types.Content(
                        role="tool",
                        parts=[
                            types.Part.from_function_response(
                                name="eval_formula", response=response_payload
                            )
                        ],
                    )
                )
                handled_call = True
                continue

            if part.function_call.name == "apply_patch":
                narration = part.function_call.args.get("narration", "")
                ops = part.function_call.args.get("ops", [])
                done = bool(part.function_call.args.get("done", False))

                if not ops:
                    return state, f"{narration} (no ops)", None

                result = apply_patch(state, ops)
                last_narration = narration
                last_result = result

                # Log warnings (e.g., duplicate ops)
                if log is not None and result.warnings:
                    for warning in result.warnings:
                        log.add(warning, marker="⚠")
                    if refresh is not None:
                        refresh()

                # Log the actual changes made
                if log is not None and result.changes:
                    for change in result.changes:
                        log.add(_format_patch_change(change), marker="δ")
                    if refresh is not None:
                        refresh()

                response_payload = {
                    "success": result.success,
                    "xml": result.xml,
                    "error": result.error,
                }
                contents.append(
                    types.Content(
                        role="tool",
                        parts=[
                            types.Part.from_function_response(
                                name="apply_patch", response=response_payload
                            )
                        ],
                    )
                )
                handled_call = True
                if result.success and result.xml:
                    state = result.xml
                if done:
                    return state, narration, result

        if not handled_call:
            break

    if last_result:
        return state, last_narration, last_result
    return state, "Nothing happened.", None


def process_round_boundary(
    client: genai.Client,
    state: str,
    round_num: int,
    phase: str,  # "starting" or "ending"
    model: str,
    log: BattleLog | None = None,
    refresh: Callable[[], None] | None = None,
) -> str:
    """Process round boundary effects (sigils with tasks)."""

    phase_name = "round-start" if phase == "starting" else "round-end"

    # First, run auto-sigils
    result = process_sigils(state, phase_name)
    state = result.state or state

    # Show auto-processed hints
    if result.hints:
        rprint(f"[dim]Round {phase} effects:[/dim]")
        for hint in result.hints:
            rprint(f"  [dim]- {hint}[/dim]")

    # If there are tasks, call LLM to process them
    if result.tasks:
        rprint(f"[yellow]Processing {phase_name} tasks...[/yellow]")
        for task in result.tasks:
            rprint(f"  [yellow]- {task}[/yellow]")

        tools = types.Tool(
            function_declarations=[apply_patch_declaration, eval_formula_declaration]
        )
        config = types.GenerateContentConfig(
            tools=[tools],
            temperature=0.7,
            thinking_config=types.ThinkingConfig(thinking_level="low", include_thoughts=True),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
        )

        tasks_str = "\n".join(f"- {t}" for t in result.tasks)
        prompt = ROUND_BOUNDARY_PROMPT.format(
            round_num=round_num,
            phase=phase,
            tasks=tasks_str,
            state=state,
        )

        contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

        for _ in range(6):
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            if log is not None:
                for part in response.candidates[0].content.parts:
                    if part.function_call:
                        continue
                    text = getattr(part, "text", None)
                    if text and text.strip():
                        is_thought = bool(getattr(part, "thought", False))
                        marker = "…" if is_thought else ">"
                        log.add(
                            _format_model_summary(text, is_thought=is_thought),
                            marker=marker,
                            is_markdown=True,
                        )
                        if refresh is not None:
                            refresh()

            handled_call = False
            for part in response.candidates[0].content.parts:
                if not part.function_call:
                    continue

                if part.function_call.name == "eval_formula":
                    args = part.function_call.args
                    code = args.get("code", "")
                    self_id = args.get("self_id")
                    target_id = args.get("target_id")
                    seed = args.get("seed")
                    try:
                        context = build_context_from_xml(
                            state, self_id=self_id, target_id=target_id, seed=seed
                        )
                        eval_result = eval_formula(code, context=context)
                        response_payload = {
                            "result": eval_result.result,
                            "stdout": eval_result.stdout,
                            "error": eval_result.error,
                        }
                        if log is not None:
                            log.add(
                                _format_eval_log(
                                    code,
                                    eval_result.result,
                                    eval_result.stdout,
                                    eval_result.error,
                                ),
                                marker="!" if eval_result.error else ">",
                            )
                            if refresh is not None:
                                refresh()
                    except Exception as exc:
                        response_payload = {
                            "result": None,
                            "stdout": "",
                            "error": str(exc),
                        }
                        if log is not None:
                            log.add(_format_eval_log(code, None, "", str(exc)), marker="!")
                            if refresh is not None:
                                refresh()

                    contents.append(
                        types.Content(
                            role="tool",
                            parts=[
                                types.Part.from_function_response(
                                    name="eval_formula", response=response_payload
                                )
                            ],
                        )
                    )
                    handled_call = True
                    continue

                if part.function_call.name == "apply_patch":
                    narration = part.function_call.args.get("narration", "")
                    ops = part.function_call.args.get("ops", [])
                    done = bool(part.function_call.args.get("done", False))

                    if ops:
                        patch_result = apply_patch(state, ops)

                        # Log warnings (e.g., duplicate ops)
                        if log is not None and patch_result.warnings:
                            for warning in patch_result.warnings:
                                log.add(warning, marker="⚠")
                            if refresh is not None:
                                refresh()

                        # Log the actual changes made
                        if log is not None and patch_result.changes:
                            for change in patch_result.changes:
                                log.add(_format_patch_change(change), marker="δ")
                            if refresh is not None:
                                refresh()

                        if patch_result.success:
                            state = patch_result.xml
                            rprint(f"[cyan]> {narration}[/cyan]")
                        else:
                            rprint(f"[red]Patch error: {patch_result.error}[/red]")
                        response_payload = {
                            "success": patch_result.success,
                            "xml": patch_result.xml,
                            "error": patch_result.error,
                        }
                        contents.append(
                            types.Content(
                                role="tool",
                                parts=[
                                    types.Part.from_function_response(
                                        name="apply_patch", response=response_payload
                                    )
                                ],
                            )
                        )
                    elif narration:
                        rprint(f"[cyan]> {narration}[/cyan]")
                    handled_call = True
                    if done:
                        return state

            if not handled_call:
                break

    return state


def advance_turn_order(state: str) -> str:
    """Advance to next actor in turn order (no LLM needed)."""
    from lxml import etree

    root = etree.fromstring(state.encode())
    turn_order = root.find(".//turn-order")

    if turn_order is None:
        return state

    # Remove <next>
    next_elem = turn_order.find("next")
    if next_elem is not None:
        turn_order.remove(next_elem)

    # Promote first <queued> to <next>
    first_queued = turn_order.find("queued")
    if first_queued is not None:
        first_queued.tag = "next"

    return etree.tostring(root, pretty_print=True, encoding="unicode")


def reset_turn_order(state: str) -> str:
    """Reset turn order for a new round based on speed."""
    from lxml import etree

    root = etree.fromstring(state.encode())
    turn_order = root.find(".//turn-order")

    if turn_order is None:
        return state

    # Clear existing turn order
    for child in list(turn_order):
        turn_order.remove(child)

    # Gather all actors with their speed
    actors = []

    # Party members (stats directly on element or nested for backwards compat)
    for char in root.xpath("//character"):
        char_id = char.get("id")
        spd_val = char.get("spd")
        if spd_val is None:
            stats = char.find("stats")
            spd_val = stats.get("spd", "10") if stats is not None else "10"
        spd = int(spd_val)
        actors.append((char_id, spd))

    # Enemies
    for enemy in root.xpath("//enemy"):
        enemy_id = enemy.get("id")
        spd = int(enemy.get("spd", "10"))
        actors.append((enemy_id, spd))

    # Sort by speed (descending)
    actors.sort(key=lambda x: x[1], reverse=True)

    # Rebuild turn order
    if actors:
        first = etree.SubElement(turn_order, "next")
        first.set("actor", actors[0][0])

        for actor_id, _ in actors[1:]:
            queued = etree.SubElement(turn_order, "queued")
            queued.set("actor", actor_id)

    return etree.tostring(root, pretty_print=True, encoding="unicode")


# === Main Game Loop ===


def main():
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable")
        return

    client = genai.Client(api_key=api_key)
    model_planning = "gemini-2.5-flash"
    model_resolve = "gemini-3-flash-preview"
    state = INITIAL_STATE
    log = BattleLog()

    log.add("Battle begins!", marker="★")

    round_num = 0
    while round_num < 10:  # safety limit
        round_num += 1

        # === ROUND START (sigils) ===
        result = process_sigils(state, "round-start")
        state = result.state or state

        # Add round-start hints to log
        for hint in result.hints:
            log.add(hint)

        # Process round-start tasks with LLM
        if result.tasks:
            for task in result.tasks:
                log.add(task, marker="▶")

            state = process_round_boundary(
                client,
                state,
                round_num,
                "starting",
                model_resolve,
                log=log,
                refresh=lambda: render_battle_hud(state, log, phase="resolve"),
            )

        # === PLANNING PHASE ===
        render_battle_hud(state, log, phase="resolve")
        console.print("\n[bold]Planning actions...[/bold]", style="yellow")

        party_trees, enemy_actions = plan_round(client, state, model_planning)

        # === SELECTION PHASE (keyboard navigation) ===
        party_choices: dict[str, list[str]] = {}
        party_descriptions: dict[str, str] = {}
        selected_display: dict[str, str] = {}

        # Get character names for display
        from lxml import etree
        root = etree.fromstring(state.encode())
        char_names = {c.get("id"): c.get("name") for c in root.xpath("//character")}

        for char_id, tree in party_trees.items():
            char_name = char_names.get(char_id, char_id)

            chosen = select_action_keyboard(
                tree=tree,
                character_name=char_name,
                state=state,
                log=log,
                current_actor=char_id,
                selected_actions=selected_display,
            )

            if chosen:
                party_choices[char_id] = chosen
                party_descriptions[char_id] = get_path_description(tree, chosen)
                selected_display[char_id] = abbreviate_action(chosen)

        # === RESOLUTION PHASE ===
        turn_order = get_turn_order(state)

        for actor in turn_order:
            # Check if actor still exists
            if is_enemy(actor, state):
                if f'enemy id="{actor}"' not in state:
                    continue
                action_path = enemy_actions.get(actor, "attack > hero")
                actor_type = "enemy"
                # Look up skill description from XML for enemies
                action_description = ""
                skill_id = action_path.split(" > ")[0].split(">")[0].strip()
                root = etree.fromstring(state.encode())
                skill_elem = root.xpath(f"//enemy[@id='{actor}']//skill[@id='{skill_id}']/description")
                if skill_elem:
                    action_description = skill_elem[0].text or ""
            else:
                if f'character id="{actor}"' not in state:
                    continue
                action_path = " > ".join(party_choices.get(actor, ["defend"]))
                actor_type = "party member"
                action_description = party_descriptions.get(actor, "")

            # Show HUD with current actor
            render_battle_hud(state, log, current_actor=actor, selected_actions=selected_display, phase="resolve")
            console.print(f"\n[bold yellow]{actor}[/bold yellow]: {action_path}", style="dim")

            try:
                state, narration, patch_result = resolve_action(
                    client,
                    state,
                    actor,
                    action_path,
                    actor_type,
                    model_resolve,
                    log=log,
                    refresh=lambda: render_battle_hud(
                        state,
                        log,
                        current_actor=actor,
                        selected_actions=selected_display,
                        phase="resolve",
                    ),
                    action_description=action_description,
                )

                if patch_result and not patch_result.success:
                    log.add(f"Error: {patch_result.error}", marker="!")
                else:
                    log.add(narration, marker="★")

                # Advance turn order
                state = advance_turn_order(state)

                # Brief display
                render_battle_hud(state, log, phase="resolve")
                import time
                time.sleep(0.5)

            except Exception as e:
                log.add(f"Error: {e}", marker="!")
                import traceback
                traceback.print_exc()

        # === ROUND END (sigils) ===
        result = process_sigils(state, "round-end")
        state = result.state or state

        for hint in result.hints:
            log.add(hint)

        if result.tasks:
            for task in result.tasks:
                log.add(task, marker="▶")
            state = process_round_boundary(
                client,
                state,
                round_num,
                "ending",
                model_resolve,
                log=log,
                refresh=lambda: render_battle_hud(state, log, phase="resolve"),
            )

        # Show final state
        render_battle_hud(state, log, phase="resolve")

        # Check win/lose
        if "<enemy" not in state:
            console.print("\n[bold green]★ Victory! All enemies defeated! ★[/bold green]")
            break

        if "<character" not in state:
            console.print("\n[bold red]✗ Game Over... The party was defeated. ✗[/bold red]")
            break

        # Reset turn order for next round
        state = reset_turn_order(state)

        # Wait for input before next round
        console.print("\n[dim]Press any key for next round...[/dim]")
        import readchar
        readchar.readkey()


if __name__ == "__main__":
    main()

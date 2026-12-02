"""Agent prompt, turn format and action parsing for ALFWorld.

The SAME functions are used at inference time (harness) and to build training data
(train), so a fine-tuned model is trained on exactly the text it later sees.

Conversation layout produced by ``build_messages``::

    system     SYSTEM_PROMPT (fixed)
    user       initial ALFWorld observation, welcome banner removed
               (room description + "Your task is to: ...")
    assistant  "Thought: ...\\nAction: ..."
    user       observation after that action
    assistant  ...
    ...

Command names follow the grammar shipped with alfworld 0.4.2 (alfworld/data/alfred.twl2),
checked against a live game: placing an object is ``move X to Y``; ``put X in/on Y``
(used by older ReAct prompts) returns "Nothing happens.". Commands are case-sensitive.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

PROMPT_VERSION = "v1"

# (command, description) from ALFWorld's own `help` text. "slice" is left out: the
# env skips Sliced tasks, so no game needs it.
COMMANDS = (
    ("look", "look around your current location"),
    ("inventory", "check what you are carrying"),
    ("go to (receptacle)", "move to a receptacle"),
    ("open (receptacle)", "open a receptacle"),
    ("close (receptacle)", "close a receptacle"),
    ("take (object) from (receptacle)", "take an object from a receptacle"),
    ("move (object) to (receptacle)", "place an object in or on a receptacle"),
    ("examine (something)", "examine a receptacle or an object"),
    ("use (object)", "use an object"),
    ("heat (object) with (receptacle)", "heat an object using a receptacle"),
    ("clean (object) with (receptacle)", "clean an object using a receptacle"),
    ("cool (object) with (receptacle)", "cool an object using a receptacle"),
)

_width = max(len(c) for c, _ in COMMANDS) + 2
_COMMAND_BLOCK = "\n".join(f"  {(c + ':').ljust(_width)}{d}" for c, d in COMMANDS)

SYSTEM_PROMPT = f"""You are an agent in a text-based household environment. At the start you get a description of the room and a task. You act one command at a time, and after each command you receive an observation describing the result.

Available commands (replace the parts in parentheses with names exactly as they appear in the observations, e.g. "desk 1", "mug 2"):
{_COMMAND_BLOCK}

Reply to every observation with exactly two lines and nothing else:
Thought: <one short sentence>
Action: <one command>"""

# Shown as the observation when the model's output had no parseable action.
# Nothing is sent to ALFWorld on such a step.
FORMAT_ERROR_OBSERVATION = (
    'Invalid format. Reply with exactly two lines: "Thought: <one short sentence>" '
    'and "Action: <one command>".'
)


# --------------------------------------------------------------------------- history


@dataclass(frozen=True)
class Turn:
    """One agent step as shown in the prompt.

    action      command sent to the env (the injected one on a forced-error step);
                None on a format error.
    observation what came back; None only for the last turn of a training example
                (the target turn has no observation yet).
    raw_output  model output; only used for rendering when action is None.
    """

    thought: Optional[str]
    action: Optional[str]
    observation: Optional[str]
    raw_output: Optional[str] = None


@dataclass
class History:
    initial_observation: str
    turns: List[Turn] = field(default_factory=list)


def format_turn(thought: Optional[str], action: str) -> str:
    """Canonical assistant text for a parsed turn."""
    if thought:
        return f"Thought: {thought}\nAction: {action}"
    return f"Action: {action}"


def render_turn(turn: Turn) -> str:
    """Assistant message content for a turn in the history.

    Parsed turns are re-rendered canonically (extra text the model produced is
    dropped). A format-error turn keeps what the model actually wrote, minus any
    thinking block, so the model can see why it was rejected.
    """
    if turn.action is not None:
        return format_turn(turn.thought, turn.action)
    return strip_thinking(turn.raw_output or "")


_BANNER = re.compile(r"^\s*-= Welcome to TextWorld, ALFRED! =-\s*")


def clean_initial_observation(obs: str) -> str:
    """Drops the "-= Welcome to TextWorld, ALFRED! =-" banner that starts every game.

    Idempotent. Applied inside ``build_messages``, so callers may pass the raw
    observation from ``env.reset()``.
    """
    return _BANNER.sub("", obs).strip()


def build_messages(history: History, max_turns: Optional[int] = None) -> List[Dict[str, str]]:
    """Chat messages for ``history``.

    With ``max_turns`` set, only the last ``max_turns`` turns are kept (the system
    prompt and the initial observation, which holds the task, are always kept) and a
    note saying how many steps were omitted is appended to the initial observation.

    Ends with a user message when the last turn has an observation (inference), or
    with an assistant message when it does not (training target).
    """
    if max_turns is not None and max_turns < 1:
        raise ValueError("max_turns must be >= 1 or None")
    turns = history.turns
    first_user = clean_initial_observation(history.initial_observation)
    if max_turns is not None and len(turns) > max_turns:
        omitted = len(turns) - max_turns
        turns = turns[-max_turns:]
        first_user = f"{first_user}\n\n[{omitted} earlier steps omitted]"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": first_user},
    ]
    for i, t in enumerate(turns):
        messages.append({"role": "assistant", "content": render_turn(t)})
        if t.observation is not None:
            messages.append({"role": "user", "content": t.observation})
        elif i != len(turns) - 1:
            raise ValueError("only the last turn may have observation=None")
    return messages


# --------------------------------------------------------------------------- parsing


@dataclass(frozen=True)
class ParsedTurn:
    thought: Optional[str]
    action: Optional[str]


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
# A "Thought:" / "Action:" label at the start of a line, tolerating markdown such as
# "**Action:** x", "**Action**: x", "> Action: x", "- Action: x", "### Action: x".
_LABEL_LINE = re.compile(
    r"^[\s>*#\-]*(thought|action)\s*\**\s*[:：]\s*\**\s*(.*?)\s*$", re.I
)
# Inline fallback is case-sensitive so "...take action: x" inside a thought is not
# mistaken for a label.
_INLINE_ACTION = re.compile(r"\b(?:Action|ACTION)\s*\**\s*[:：]\s*\**\s*(.*)$")
_EDGE_JUNK = " \t`'\"*.。!"


def strip_thinking(text: str) -> str:
    """Removes <think>...</think> blocks.

    Also handles a completion that starts mid-thinking ("...</think> answer", when the
    chat template already opened the block) and an unclosed block (thinking ran out
    of tokens: everything after <think> is dropped).
    """
    text = _THINK_BLOCK.sub("", text)
    low = text.lower()
    if "</think>" in low:
        text = text[low.rfind("</think>") + len("</think>"):]
    elif "<think>" in low:
        text = text[: low.find("<think>")]
    return text.strip()


def _clean_action(s: str) -> Optional[str]:
    s = s.strip().strip(_EDGE_JUNK).strip()
    s = re.sub(r"\s+", " ", s).lower()
    return s or None


def _clean_thought(s: str) -> Optional[str]:
    s = s.strip().strip("*").strip()
    return s or None


def parse_turn(text: Optional[str]) -> ParsedTurn:
    """Extracts thought and action from a model completion.

    Rules: thinking blocks are removed; lines are scanned top to bottom and the FIRST
    action wins, whether it is a line starting with "Action:" or an inline
    "... Action: x" (inline matching is case-sensitive). Later actions, e.g.
    hallucinated future steps, are ignored. The action is the rest of that line, or the
    next non-empty line if the label line is empty and that line has no ':'. It is
    lowercased (ALFWorld commands are case-sensitive and all lowercase),
    whitespace-collapsed and stripped of quotes, backticks and trailing '.'/'!'. The
    thought is the first "Thought:" before the action. No action -> None.
    """
    if not text:
        return ParsedTurn(None, None)
    lines = strip_thinking(text).splitlines()

    thought: Optional[str] = None
    for i, line in enumerate(lines):
        m = _LABEL_LINE.match(line)
        if m and m.group(1).lower() == "action":
            action = _clean_action(m.group(2))
            if action is None:
                # "Action:" alone on its line: accept the next non-empty line only if it
                # looks like a bare command (commands never contain ':'; this rejects a
                # hallucinated "Observation: ..." or another label).
                nxt = next((l for l in lines[i + 1:] if l.strip()), None)
                if nxt is not None and ":" not in nxt and "：" not in nxt:
                    action = _clean_action(nxt)
            return ParsedTurn(thought, action)

        content = m.group(2) if m else line
        inline = _INLINE_ACTION.search(content)
        if inline:  # "Thought: x. Action: y" or "I will go. Action: y" on one line
            if m and thought is None:
                thought = _clean_thought(content[: inline.start()])
            return ParsedTurn(thought, _clean_action(inline.group(1)))
        if m and thought is None:
            thought = _clean_thought(content)
    return ParsedTurn(thought, None)


def parse_action(text: Optional[str]) -> Optional[str]:
    """The command in a model completion, or None (-> counted as a format error)."""
    return parse_turn(text).action

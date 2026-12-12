"""The editing session: a Bedrock model with two tools, driven by a plain Converse loop.

A hand-written loop keeps every limit from the paper explicit: the turn cap,
the wall clock, the per-reply token cap and the context reset.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .forward_tool import ForwardTool, ToolError
from .prompts import RESET_NOTE
from .sandbox import Sandbox

TOOL_CONFIG = {"tools": [
    {"toolSpec": {
        "name": "run_python",
        "description": "Run Python code in the persistent CPU session and return its printed output.",
        "inputSchema": {"json": {"type": "object", "required": ["code"],
                                 "properties": {"code": {"type": "string"}}}}}},
    {"toolSpec": {
        "name": "forward_pass",
        "description": "Run a generation pass or a hidden-state read on the GPU. See the task text for the request format.",
        "inputSchema": {"json": {"type": "object", "required": ["request"],
                                 "properties": {"request": {"type": "object"}}}}}},
]}

MAX_TEXT_CALLS = 3  # consecutive text-only tool calls before the loop accepts the stop
TEXT_CALL_NOTE = ("Your last message wrote a tool call as text, so no tool ran. "
                  "Call run_python or forward_pass through the tool interface to continue. "
                  "If you are done editing, say so in plain text without a tool call.")


def _text_tool_call(msg: dict) -> bool:
    """True when a reply has no toolUse block but its text holds DeepSeek's DSML call markup."""
    text = "".join(b.get("text", "") for b in msg.get("content", []))
    return "DSML" in text and "invoke" in text


class EditorSession:
    def __init__(self, client, model_id: str, task: str, sandbox: Sandbox, forward: ForwardTool,
                 work: Path, max_turns: int = 160, wall_clock_s: float = 3.5 * 3600,
                 max_reply_tokens: int = 12_000, reset_tokens: int = 90_000):
        self.client, self.model_id, self.task = client, model_id, task
        self.sandbox, self.forward, self.work = sandbox, forward, Path(work)
        self.max_turns, self.wall_clock_s = max_turns, wall_clock_s
        self.max_reply_tokens, self.reset_tokens = max_reply_tokens, reset_tokens
        self.turns = 0
        self.resets = 0
        self.usage = {"inputTokens": 0, "outputTokens": 0}
        self.log_path = self.work / "transcript.jsonl"
        self.started = 0.0
        self.stop_reason = ""

    def _log(self, event: str, **data) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time() - self.started, 1), "event": event, **data},
                               default=str) + "\n")

    def converse(self, messages: list[dict], tools: bool = True) -> dict:
        kwargs = {"modelId": self.model_id, "messages": messages,
                  "inferenceConfig": {"maxTokens": self.max_reply_tokens}}
        if tools:
            kwargs["toolConfig"] = TOOL_CONFIG
        resp = self.client.converse(**kwargs)
        for k in self.usage:
            self.usage[k] += resp.get("usage", {}).get(k, 0)
        return resp

    def _call_tool(self, name: str, args: dict) -> tuple[str, str]:
        try:
            if name == "run_python":
                return self.sandbox.run(str(args.get("code", ""))), "success"
            if name == "forward_pass":
                req = args.get("request", {})
                if isinstance(req, str):
                    req = json.loads(req)
                return json.dumps(self.forward(req)), "success"
            return f"unknown tool {name}", "error"
        except (ToolError, ValueError, json.JSONDecodeError) as e:
            return f"Refused: {e}", "error"

    def _reset(self) -> list[dict]:
        notes_file = self.work / "notes.md"
        notes = notes_file.read_text(encoding="utf-8")[-6000:] if notes_file.exists() else "(none)"
        note = RESET_NOTE.format(limit=self.reset_tokens, passes=self.forward.passes, runs=self.sandbox.runs,
                                 minutes=round((time.time() - self.started) / 60),
                                 edits=self.forward.store.list() or "none", notes=notes)
        self.resets += 1
        self._log("context_reset", resets=self.resets)
        return [{"role": "user", "content": [{"text": self.task + "\n\n" + note}]}]

    def run(self) -> dict:
        self.started = time.time()
        messages = [{"role": "user", "content": [{"text": self.task}]}]
        text_calls = 0
        while True:
            if self.turns >= self.max_turns:
                self.stop_reason = "turn cap"
                break
            if time.time() - self.started > self.wall_clock_s:
                self.stop_reason = "wall clock"
                break
            resp = self.converse(messages)
            self.turns += 1
            msg = resp["output"]["message"]
            messages.append(msg)
            self._log("assistant", content=msg["content"], usage=resp.get("usage"))
            if resp.get("stopReason") != "tool_use":
                # DeepSeek on Bedrock sometimes writes a tool call as DSML text instead of a
                # toolUse block. That is not a decision to stop: the first improvement session
                # ended at minute 14 this way. Tell it the call was not received and go on.
                if _text_tool_call(msg) and text_calls < MAX_TEXT_CALLS:
                    text_calls += 1
                    self._log("text_tool_call", count=text_calls)
                    messages.append({"role": "user", "content": [{"text": TEXT_CALL_NOTE}]})
                    continue
                self.stop_reason = "editor stopped"
                break
            text_calls = 0
            results = []
            for block in msg["content"]:
                if "toolUse" not in block:
                    continue
                use = block["toolUse"]
                text, status = self._call_tool(use["name"], use.get("input") or {})
                self._log("tool", name=use["name"], input=use.get("input"), status=status, output=text[:20_000])
                results.append({"toolResult": {"toolUseId": use["toolUseId"], "status": status,
                                               "content": [{"text": text}]}})
            messages.append({"role": "user", "content": results})
            if resp.get("usage", {}).get("inputTokens", 0) > self.reset_tokens:
                messages = self._reset()
        self._log("stop", reason=self.stop_reason, turns=self.turns, usage=self.usage)
        self.messages = messages
        return self.summary()

    def decide(self, prompt: str) -> str:
        """Protocol 2: one tool-free turn after the framework's reserved check."""
        messages = [{"role": "user", "content": [{"text": self.task}]},
                    {"role": "assistant", "content": [{"text": "I have finished editing."}]},
                    {"role": "user", "content": [{"text": prompt}]}]
        resp = self.converse(messages, tools=False)
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"]).upper()
        decision = "SUBMIT" if "SUBMIT" in text and "WITHDRAW" not in text else "WITHDRAW"
        self._log("decision", reply=text[:500], decision=decision)
        return decision

    def summary(self) -> dict:
        return {"stop_reason": self.stop_reason, "turns": self.turns, "resets": self.resets,
                "forward_passes": self.forward.passes, "code_runs": self.sandbox.runs,
                "minutes": round((time.time() - self.started) / 60, 1), "usage": self.usage,
                "edits": self.forward.store.list()}

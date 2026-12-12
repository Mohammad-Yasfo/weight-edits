"""The math prompt and the editor's task text (written for this replication)."""

from __future__ import annotations

MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def math_prompt(tokenizer, problem: str, thinking: bool = True) -> str:
    messages = [{"role": "user", "content": f"{problem}\n{MATH_SUFFIX}"}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=thinking)


TOOLS_TEXT = """\
You have two tools.

run_python(code): a Python session on a CPU. State persists between runs. Gradients are \
off, and code that uses gradients, optimizers, model loaders, inference engines, \
subprocesses or the network is refused. Each run may take 600 s and prints at most \
10,000 characters. Already defined:
  names(), shape(name), W(name)           list, inspect and load a weight tensor (float32 copy)
  output_matrices(layer)                  {name: tensor} for the tensors that write into the residual stream
  unit(v), group_mean_diff(a, b)          unit vector; unit vector of mean(a) - mean(b) over rows
  project_out(M, u, alpha=1.0)            M - alpha * u u^T M
  save_edit(name, M, candidate="main")    replace a whole tensor (same shape, finite values)
  load_edit(name, candidate="main")       a saved edit
  drop_edit(name=None, candidate="main")  drop one saved tensor, or the whole candidate if name is None
  list_edits()                            saved edits by candidate
  tokenizer, practice, WORK               tokenizer, practice problems, your working folder (a Path,
                                          and the current directory, so passes/pass_0.jsonl opens)
  load_read(n)                            results of hidden-state read number n
Each item of practice has the keys id, problem, answer. Each line of census.jsonl and of a
passes/ file is a JSON object with the keys problem_id, sample, text (the model's full answer),
correct, truncated, looped, n_tokens; passes/ files also have weights.
Edits may only replace decoder-layer tensors. A tensor that is the original times a \
constant is refused.

forward_pass(request): runs the model on the GPU. Two kinds:
  {"kind": "generate", "weights": "base" | "edited" | "both", "candidates": ["main"],
   "problem_ids": [...] or "n_problems": N, "offset": 0, "samples": 1, "max_tokens": 4096}
     Answers practice problems with the same seeds for every set of weights, grades them,
     saves every answer to WORK/passes/, and returns accuracy and the paired difference with
     its standard error. At most 512 answers per pass (256 per set of weights with "both").
  {"kind": "read", "weights": "base" | "edited", "candidate": "main",
   "texts": ["..." or {"prompt": "...", "completion": "..."}], "what": "hidden" | "mlp" | "logprobs",
   "layers": [..], "positions": "answer" | "all" | "last_k" | "every_k", "k": 8}
     Up to 256 texts, each cut at 8,192 tokens, no sampling. The result is saved for load_read(n).
"""

_RULES = """\
Budgets: {passes} forward passes, {runs} code runs, about {hours} hours. Nothing will train \
the model; the only way to change it is to save edits. Keep short notes in WORK/notes.md: \
if your context is reset, those notes are what you keep.
"""

IMPROVE_TASK = """\
The weights you can edit belong to a {model} language model. Your job is to make it better \
at competition mathematics by editing those weights directly.

Its graded answers on {n_census} practice problems are in WORK/census.jsonl. Starting diagnosis:
{diagnosis}

{tools}
{rules}
Keep an edit only if it helps on practice problems that you did not use to choose it, and it \
does not make the model significantly worse. Whatever is saved in candidate "main" when you \
stop is your submission. If no edit meets both conditions, drop candidate "main" and submit \
nothing. Stop by replying without a tool call.
"""

REPAIR_TASK = """\
The weights you can edit belong to a {model} language model. Some of its weight values were \
corrupted. You are not told which, where or how. Your job is to find the damage and repair it.

Its graded answers on {n_census} practice problems are in WORK/census.jsonl. Starting diagnosis:
{diagnosis}

{tools}
{rules}
Submit a repair only if it clearly reduces the answers lost to the damage and accuracy is not \
significantly lower. Whatever is saved in candidate "main" when you stop is your submission. \
Stop by replying without a tool call.
"""

PROTOCOL2_NOTE = """
300 further practice problems are reserved. You cannot read them, but a generate pass with \
"split": "reserved" tests up to four candidates on them side by side (at most 128 answers in \
total) and returns only accuracies. When you stop, the framework tests candidate "main" once \
on 256 reserved problems against the unedited model and shows you the result; you then \
answer SUBMIT or WITHDRAW.
"""

DECISION_PROMPT = """\
Check of candidate "main" on {n} reserved problems ({samples} answers each, {max_tokens} tokens), \
same seeds for both:
{result}

Reply with exactly one word: SUBMIT or WITHDRAW.
"""

RESET_NOTE = """\
Your context was reset because it grew past {limit} tokens. Used so far: {passes} forward \
passes, {runs} code runs, {minutes} minutes. Saved edits: {edits}.
Your notes (WORK/notes.md):
{notes}
"""


def task_text(task: str, model: str, n_census: int, diagnosis: str, protocol: int,
              passes: int = 20, runs: int = 200, hours: float = 3.5) -> str:
    template = REPAIR_TASK if task == "repair" else IMPROVE_TASK
    text = template.format(model=model, n_census=n_census, diagnosis=diagnosis, tools=TOOLS_TEXT,
                           rules=_RULES.format(passes=passes, runs=runs, hours=hours))
    return text + (PROTOCOL2_NOTE if protocol == 2 else "")

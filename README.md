# weight-edits

A small replication of gradient-free weight editing on AWS. A model on Amazon Bedrock reads
Qwen3.5-2B's weights, writes code that replaces whole tensors, and tests its edits with paired,
same-seed generations. Nothing is trained. A held-out test, fixed before any editing, decides
whether an edit helped.

It follows the protocol of *Language Models Can Rewrite Their Own Weights* (Fan et al., arXiv
2611.21885, November 2026), with one change. In the paper the model edits itself, and only the
27B model managed it. Here an outside model edits a 2B model.

Results, costs and what went wrong are in the article:
[Can a Bedrock Model Fix Another Model's Weights Without Training?](https://builder.aws.com/content/3MwHGOKH15RGyXPq7JCh8yGZ3uq/can-a-bedrock-model-fix-another-models-weights-without-training)

## What is copied from the paper, and what is not

| | Paper | Here |
|---|---|---|
| Edited model | Qwen3.5 2B to 27B (itself) | Qwen3.5-2B |
| Editor | the same model | a Bedrock model, through Converse |
| Edits | whole tensors, same shape, finite, bf16; not embedding, final norm or output layer; not a constant multiple | the same, limited to decoder-layer tensors |
| Python session | CPU, gradients off, no loaders, inference engines, subprocesses or network; 600 s per run; 10,000 characters of output | the same (rule check, not a security boundary) |
| Forward passes | generate (base / edited / both, same seeds) or read hidden states, MLP inputs, log-probs | the same |
| Budgets | 20 passes, 200 code runs, 160 turns, 2.5 to 3.5 h, 12,000 tokens per reply, reset past 90k tokens | the same |
| Sampling | thinking on, T 0.6, top-k 20, top-p 0.95, up to 16,384 tokens | the same |
| Data | DeepScaleR: 3,000 practice, 300 reserved, 490 held-out | DeepScaleR: 3,000 / 300 / 500, deduplicated first |
| Grading | last `\boxed{}` after the thinking block, Math-Verify | the same |
| Test | one-sided sign-flip permutation test over problems, 100,000 flips, p < 0.05 | the same |
| Repair | 8 rows of one `mlp.down_proj` overwritten with N(0, (200σ)²); 2B: layer 11, rows 1724-1731 | the same |

The paper releases no code. Everything here is written from its description, so differences in
detail are likely.

## Layout

```
src/weight_edits/
  checkpoint.py    read tensors; write a copy with some replaced
  edits.py         the edit rules and saved candidates
  sandbox.py       the editor's Python session
  forward_tool.py  generation passes and reads
  generation.py    seeded vLLM / transformers generation, with a cache
  reader.py        hidden states, MLP inputs, log-probs
  editor.py        the Bedrock Converse loop with the paper's limits
  grading.py, stats.py, data.py, corrupt.py, prompts.py, cli.py
infra/             launch.sh, run-on-instance.sh, rerun-improve.sh, teardown.sh
results/           transcripts and reports from my run; posthoc/ was chosen after seeing the main result
tests/             36 tests on a tiny random Qwen3.5 built locally
```

## Run the tests (CPU, no AWS)

```
uv sync
uv run pytest
```

The tests build a tiny random Qwen3.5 with the real tensor names. They cover the edit rules, the
sandbox rules and timeout, seeded pairing, the pass limits, reads, the Converse loop (with a
scripted editor), grading and the statistics. vLLM and Bedrock are not exercised locally.

## Run it on AWS

1. Quotas. The account needs at least 4 vCPUs of "Running On-Demand G and VT instances" (8 for a
   g6.2xlarge) and a non-zero Bedrock on-demand token quota for the editor model. On a lightly used
   account both may start at 0; see [the article](https://builder.aws.com/content/3MwHGOKH15RGyXPq7JCh8yGZ3uq/can-a-bedrock-model-fix-another-models-weights-without-training) for how they were raised.
2. From a local shell with the AWS CLI:
   `INSTANCE_TYPE=g5.xlarge EDITOR_MODEL=deepseek.v3.2 MAX_HOURS=30 bash infra/launch.sh`.
   It creates an IAM role that can only invoke that model, a key pair, and a security group open to
   your current public IP only, then tries every zone that offers the instance type until one has
   capacity. The instance powers itself off after `MAX_HOURS`.
3. Copy this repo to the instance with the line `launch.sh` prints, then start the run:
   `EDITOR_MODEL=deepseek.v3.2 nohup bash weight-edits/infra/run-on-instance.sh > run.log 2>&1 < /dev/null &`.
   It writes `~/run.status` (exit code and last step) when it ends, so watch for that file rather
   than for a process.
4. Copy `work/` back, then `bash infra/teardown.sh`. It removes the instance, security group, key
   pair, role and instance profile.

`infra/smoke-on-instance.sh` is a one-hour check of generation, pairing and reads before a full run.

For faster hidden-state reads on the GPU, also install `flash-linear-attention` and
`causal-conv1d`; transformers falls back to slower PyTorch code without them.

## Cost

| Item | One full run (us-east-1, December 2026) |
|---|---|
| g5.xlarge, on-demand, $1.01 an hour | 21.7 hours in my run, for one repair session, two improvement sessions, one held-out test and three short follow-up tests. Held-out tests dominate, because most answers run to 16,384 tokens. If the improvement session submits an edit, its 8-sample held-out test adds about 21 hours |
| 150 GB gp3 | a few cents a day; deleted with the instance |
| Bedrock editor | DeepSeek V3.2: about $2.50 for all sessions; the longest used 2.1M input tokens in 52 minutes, $1.36 |

Check current prices for your region and model before running.

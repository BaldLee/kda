"""Execute the Kernel Design Agents flow for FlashInfer GEMM on A100."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT.parent.parent))

from harness.provider import ModelError
from harness.run import CONTRACT, PROBE, init_workspace, main, proposal, workspace_commit


def probe(model):
    return model([{"role": "user", "content": PROBE}])


def ask(run, prompt):
    return run.model([{"role": "system", "content": CONTRACT}, {"role": "user", "content": prompt}])


def tune(run):
    workspace = run.directory / "workspace"
    init_workspace(workspace)
    docs = workspace / "docs"
    docs.mkdir()
    flow = (ROOT / "docs" / "agent-flow.md").read_text()
    task = (ROOT / "a100-flashinfer-task.md").read_text()
    source = workspace / "candidate.cu"
    baseline = "\n".join(f"M={row['M']}: {row['latency_us']:.3f} us"
                         for row in run.baseline["rows"])
    draft = ask(run, f"{flow}\n{task}\nResearch the source and A100 constraints and write the "
                f"draft in Markdown. Include distinct candidate hypotheses.\n{baseline}\n"
                f"```cpp\n{source.read_text()}```")
    (docs / "draft.md").write_text(draft)
    plan = ask(run, f"{flow}\n{task}\nProduce the executable plan in Markdown from this draft. "
               f"Prioritize achievable, varied SM80 improvements.\n\n{draft}")
    (docs / "plan.md").write_text(plan)
    while run.remaining:
        parent = subprocess.check_output(["git", "-C", str(workspace), "rev-parse", "HEAD"],
                                         text=True).strip()
        try:
            notes, candidate = proposal(ask(
                run, f"{task}\nImplementation plan:\n{plan}\n"
                f"Starter timings:\n{baseline}\nCandidate evidence:\n{run.history()}\n"
                f"Current promoted implementation:\n```cpp\n{source.read_text()}```\n"
                "Choose a fresh experiment or repair a failed design using the evidence. "
                "Return the rationale and the entire file in one cpp fence.",
            ))
        except ModelError as exc:
            run.failure(exc)
            continue
        source.write_text(candidate)
        commit = workspace_commit(workspace, "candidate.cu", f"Candidate {len(run.records) + 1}")
        _, result = run.submit(candidate, notes, commit, parent, threshold=1.0)
        if result["decision"] == "revert":
            subprocess.run(["git", "-C", str(workspace), "reset", "--keep", parent], check=True)


if __name__ == "__main__":
    sys.exit(main(only_agent="kda"))

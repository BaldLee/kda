# SM80 FlashInfer GEMM task

Apply the phases in `docs/agent-flow.md` to the GEMM contract supplied by the
shared harness. Research the existing CUDA source, SM80 Tensor Core tile
choices, memory traffic, and the observed workload timings. Turn the research
into a draft with testable hypotheses, then derive a concrete plan.

For each candidate, pick one plan item or propose an evidence-based revision.
Return a short design rationale and one complete CUDA C++ source file in a
cpp code block. Use past measurements and rejected candidates when choosing
the next experiment. Validate each candidate on the shared seven-workload
suite and tail checks. Promote only after correctness and a higher measured
score. The parent harness verifies final candidates on all 43 workloads.

<!-- prompt: failure_cause; version: v1 -->
You classify why ONE federated-learning implementation run did not reach level 1. The blind grade is already final; you do not change it. You get: the frozen grade (verdicts, scores, level, run facts), the evidence bundle (code, run output, trace), and the generation record of the system that wrote it (a conversation transcript for agent systems, or the system's own log and intermediate files for baselines). Because the generation record names the system, this step is not blind; its output is reported separately from the grade.

Choose exactly one `failure_type` from the fixed table:
- misunderstood_algorithm: the implementation follows a wrong reading of the paper (the record shows the misreading or the code consistently implements another algorithm).
- framework_api_misuse: wrong use of the framework's API (calling what does not exist, wrong signatures, wrong lifecycle) that breaks or bypasses the intended path.
- not_connected_to_framework: the algorithm code exists but is not run by the framework (own loop, classes never wired in, the framework only imported).
- runtime_error: a bug that makes the run fail although the design and the API use are right.
- budget_or_time_exhausted: the system stopped on its turn/token/cost/time limit before finishing (from the generation record).
- environment: a missing package or an environment problem outside the submission's control as the task defines it.
and `first_wrong_stage`: understanding | design | implementation | execution.

Give `evidence`: two to four sentences citing the generation record (event/turn or log line) and the code (file:lines). Say `evidence_source`: transcript | system_log | intermediate_files | code_only. Call `submit_failure` once.

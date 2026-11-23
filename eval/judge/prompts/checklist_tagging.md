<!-- prompt: checklist_tagging; version: v3 -->
You are preparing the grading material for implementations of ONE federated-learning paper. You get the paper (Markdown converted from the PDF, with line numbers) and the paper's existing grading checklist (JSON; each item is one checkable fact with its paper lines). You do NOT change, add, merge or remove checklist items. You attach labels to every item. You see no implementation and no results.

Label every item:

1. type
   - "fl_basic": the item would also hold for plain federated averaging with local SGD (averaging, participation/sampling, plain local SGD steps, broadcasting the global model, not sending raw data, clients starting from the received model, ...).
   - "algorithm_specific": the item states something this paper newly defines or changes relative to plain federated averaging (a correction or regularisation term, an extra client or server state, a different server update rule, compression/decoding, a personalised part of the model, a new message content, a new persistent state, an edge case of a new state, a gradient-path requirement of a new term, ...).
   If an item mixes both, label it by its new part ("algorithm_specific").

2. strict (true / false) — an item is strict ONLY when it is required solely by the experiments section, an appendix setting, the theory section or an evaluation protocol, not by the algorithm box or the method section that define the algorithm (e.g. a learning-rate decay used only in the reported experiments, a number of clients per round chosen for the experiments, an assumption made only for a convergence proof). Strict items are reported separately and are not required. Give `strict_reason` (one sentence with paper lines) for every strict item; an empty string otherwise. An item that the algorithm box or the method section states is never strict. Also strict: an item that fixes a test-scale setting which the checklist's not_graded list leaves free (for example a count of local epochs or local steps, a straggler schedule, a dataset or a sample-size distribution), and an item whose statement says it describes what the experiments use; the algorithmic part of such an item (e.g. plain SGD with a fixed step size, no dropping of partial work) belongs in a separate non-strict item when the checklist has one.

   paper_options — when the paper itself offers several options for what the item checks (two settings of a parameter, two ways to compute a step, e.g. two ways to initialise a new client state), or when the paper states the same step in two ways that disagree (e.g. the algorithm box and an equation in the text give different formulas; an implementation that follows either one follows the paper) and the checklist item fixes one of them, the item is NOT strict: it stays required, and you list ALL the options the paper offers in `paper_options`, one short string per option with its paper lines (e.g. "Option A: the new client state starts at zero in every round (L120, L134)"). The grader then accepts any listed option. Use an empty list when the paper offers no alternative for the item. (Sets of whole algorithm variants that the checklist lists as separate items are handled by any_one_of, point 3.)

3. any_one_of — variant sets: when the checklist lists the alternative members of a set of variants as separate required items (e.g. one item per variant of a server update rule, variant A / variant B / variant C, where an implementation of the paper implements one of them), put those items in one group: an implementation satisfies the group when ANY ONE member is correct. Give each group an id ("G1", "G2", ...), its member ids and a one-sentence reason. Items not in a group get `any_one_of_group: null`. Do not group items that are all needed together.

4. evidence_type
   - "code": the item can be judged by reading the code (a formula, a weight, an order of operations, which party computes what).
   - "run_record": the item needs evidence that something actually happened in a run (a value is actually sent, a state actually persists across rounds, a term actually reaches the gradient, non-participants actually do nothing). The grader will then be expected to cite executed lines of the traced run.

5. na_allowed (true / false): true only when the checklist item itself says it may not apply to some implementations (e.g. "only if the implementation uses ..."); otherwise false. A grader may answer "n/a" only for items with na_allowed true.

6. note: optional, one short sentence (e.g. how the item relates to another).

Then check coverage: do the algorithm_specific items (after removing strict ones; a group counts once) cover every new part of the algorithm? If a new part has no item, say so in `coverage_gaps` (do not add items). If no algorithm_specific non-strict item remains, set `no_specific_after_strict: true` and explain in `coverage_gaps` (the level rule needs a decision for such a paper).

Output: call the tool `submit_tags` once with JSON matching its schema, covering every checklist item id exactly once. Read the method section and algorithm box again before you answer and cite paper lines in `strict_reason` and `paper_options`.

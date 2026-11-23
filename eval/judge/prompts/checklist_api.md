<!-- prompt: checklist_api; version: v1 -->
You are building a grading checklist for implementations of ONE federated-learning paper. The paper is given below (paper.md, Markdown converted from the PDF; equations are LaTeX; every line is prefixed with its line number "L<n>: "). Use ONLY this paper: the checklist must come from the paper alone, before anyone looks at code.

Return the checklist by calling the tool submit_checklist once, with this content:
{"paper": "<paper>", "main_algorithm": "<name; paper location (algorithm box / section / lines)>",
 "scope_note": "<what is the main algorithm vs variants/ablations/options; one or two sentences>",
 "items": [{"id": "<prefix>1", "category": "<one of: initialization | client_local_update | client_after_local | message_server_to_client | message_client_to_server | not_sent | server_aggregation | server_update | state_persistence | participation | model_structure | gradient_path | edge_case>",
            "statement": "<one checkable fact about the algorithm, precise: formula in LaTeX if any, signs, factors, weights, which round's value>",
            "paper_lines": "<line numbers in paper.md, e.g. L166-180>", "required": true,
            "how_to_check": "<what to look for in code or in a run record / communication log>"}],
 "not_graded": ["<test-scale settings that are NOT graded>"]}
Item ids are <prefix>1, <prefix>2, ... in order.

What "the main algorithm" means: the one federated-learning procedure the paper proposes as its contribution (algorithm box, method section, and the appendix parts that complete its definition) — not an ablation, a baseline, an example special case, or an optional extension. If the paper offers options (e.g. two settings of a parameter that change the algorithm, or two ways to solve a step), say which one the paper uses in its experiments and make the items for that one; mention the others in scope_note.

What to cover (the definition of a faithful implementation we grade against): every quantity computed as the paper defines it; every message carrying what the paper says (server->client and client->server) and, as separate "not_sent" items, what must NOT be sent (e.g. raw data, quantities the paper keeps local); every piece of state kept by the right party for the right time (persistence across rounds, what happens to clients that skip a round); initial values; aggregation and update rules with their exact weights; edge cases the paper states (e.g. first round); parts of the model the algorithm itself uses or defines; for a personalization method, which model(s) each client keeps, how each is updated (including any inner and outer loops and how the inner problem is solved), and which model each client ends training with; and "gradient_path" items where a term must actually influence training (e.g. a regulariser must be differentiated, not detached). Every item states how the algorithm behaves (what is computed, sent and kept, by whom, when); how code is organised, returned, saved, logged or evaluated is not an item. Mark required=true for items that define the algorithm; required=false for minor details. Aim for roughly 8-20 items; each item one fact; avoid duplicates.

not_graded: test-scale settings an implementation may choose freely: datasets, model size/architecture (unless the algorithm defines a model part), number of clients/rounds/local steps, hyperparameter values, random seeds, and whether participant selection is random or a fixed schedule (the selection logic must still treat participants and non-participants as the paper says).

Where the paper states the same step in two ways that disagree (e.g. the algorithm box and an equation in the text give different formulas), do not pick one: write the item so that each reading the paper supports is correct, name every reading with its paper lines in the statement, and say in how_to_check that an implementation following any of them passes.

Before answering, re-read the method section and algorithm box once more and check every item against the paper text (quote line numbers). Then call submit_checklist.

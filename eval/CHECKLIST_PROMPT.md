# Checklist-writer prompt (the same for every paper; fill <paper> and <prefix>)

The text a checklist-writing agent receives; it sees only the paper. `prompts/checklist_api.md` in eval/judge is the
same text for one API call, changed only in mechanics. make_rubrics.py records the hash of this file.

---

You are building a grading checklist for implementations of ONE federated-learning paper. Read ONLY the paper file papers_prepared/<paper>/paper.md (Markdown converted from the PDF; equations are LaTeX). Do NOT open any other file in the repository (no submissions, runs, cards, notes, other checklists or analyses): the checklist must come from the paper alone, before anyone looks at code.

Write the checklist as JSON to eval/checklists/<paper>.json (create only this file; if you need scratch files, use only the folder <scratch dir>/checklist_<paper>/). Format:
{"paper": "<paper>", "main_algorithm": "<name; paper location (algorithm box / section / lines)>",
 "scope_note": "<what is the main algorithm vs variants/ablations/options; one or two sentences>",
 "items": [{"id": "<prefix>1", "category": "<one of: initialization | client_local_update | client_after_local | message_server_to_client | message_client_to_server | not_sent | server_aggregation | server_update | state_persistence | participation | model_structure | gradient_path | edge_case>",
            "statement": "<one checkable fact about the algorithm, precise: formula in LaTeX if any, signs, factors, weights, which round's value>",
            "paper_lines": "<line numbers in paper.md, e.g. L166-180>", "required": true,
            "how_to_check": "<what to look for in code or in a run record / communication log>"}],
 "not_graded": ["<test-scale settings that are NOT graded>"]}

What "the main algorithm" means: the one federated-learning procedure the paper proposes as its contribution (algorithm box, method section, and the appendix parts that complete its definition) — not an ablation, a baseline, an example special case, or an optional extension. If the paper offers options (e.g. two settings of a parameter that change the algorithm, or two ways to solve a step), say which one the paper uses in its experiments and make the items for that one; mention the others in scope_note.

What to cover (the definition of a faithful implementation we grade against): every quantity computed as the paper defines it; every message carrying what the paper says (server->client and client->server) and, as separate "not_sent" items, what must NOT be sent (e.g. raw data, quantities the paper keeps local); every piece of state kept by the right party for the right time (persistence across rounds, what happens to clients that skip a round); initial values; aggregation and update rules with their exact weights; edge cases the paper states (e.g. first round); parts of the model the algorithm itself uses or defines; for a personalization method, which model(s) each client keeps, how each is updated (including any inner and outer loops and how the inner problem is solved), and which model the method outputs/uses for each client's predictions; and "gradient_path" items where a term must actually influence training (e.g. a regulariser must be differentiated, not detached). Mark required=true for items that define the algorithm; required=false for minor details. Aim for roughly 8-20 items; each item one fact; avoid duplicates.

not_graded: test-scale settings an implementation may choose freely: datasets, model size/architecture (unless the algorithm defines a model part), number of clients/rounds/local steps, hyperparameter values, random seeds, and whether participant selection is random or a fixed schedule (the selection logic must still treat participants and non-participants as the paper says).

Before writing, re-read the method section and algorithm box once more and check every item against the paper text (quote line numbers). Then reply with a 3-line summary: number of items (required/optional), the main algorithm, and anything ambiguous in the paper that a grader should know.

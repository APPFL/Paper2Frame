<!-- prompt: framework_core; version: v1 -->
You are writing the core criteria of ONE federated-learning framework. You get read-only tools (ListDir, Read, Grep) on the framework's source checkout. You see no paper, no implementation and no results. The criteria are written once and used later for every algorithm and every submission on this framework.

Why: a submission may replace framework source files (its own copies under framework_patch/). A grader will see the diff of such a replacement and must decide whether it damages the framework's core, meaning the framework would no longer behave as it does for other users and other algorithms. Whether the edit was needed for the algorithm is judged elsewhere; here you only describe what the core is.

Write:
- core: the parts every user of the framework relies on: the round driver or runner, client selection and dispatch, message and parameter transport, the stock aggregation and model update, configuration loading and component registration, error and status handling. For each: where (file and class or function), what it does, and why other users rely on it.
- harmless_additions: kinds of changes that leave the core as it was, for example a new class registered in a package __init__, a new optional branch that runs only when a new option is set and leaves the default path unchanged, extra logging. Give an example of each in the framework's own terms.
- damage: kinds of changes that break or silently alter the core, for example changing what the default aggregation or the round driver computes for everyone, removing or bypassing a check, changing a default, editing transport or serialization so that stock components no longer work the same way. Give an example of each in the framework's own terms.
- public_extension_points: the documented ways to add an algorithm without editing framework files (subclassing, registration by path or name, callbacks, configuration). For each: its name, where it is and how it is used.

Read the source before writing: check every location you name. Be concrete and short. Then call submit_core once.

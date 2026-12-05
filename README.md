# Paper2Frame

[![arXiv](https://img.shields.io/badge/arXiv-2612.04688-b31b1b.svg)](https://arxiv.org/abs/2612.04688)

Official implementation of **Paper2Frame: Framework-Conditioned Paper-to-Code Generation with Coding Agents**
([arXiv:2612.04688](https://arxiv.org/abs/2612.04688)), accepted at the AAAI 2027 Workshop on Agentic Software
Engineering.

Paper2Frame takes a research paper and the source checkout of an existing framework, and implements the main algorithm
of the paper on that framework, through the framework's own extension points and runner. The repository also contains
**FrameJudge**, which grades the generated code for run success, algorithm accuracy, and framework faithfulness.
The experiments cover federated learning papers on APPFL, Flower, and NVIDIA FLARE.

![Paper2Frame and the two baselines](figures/routes.png)

## How it works

**Paper2Frame** runs in two stages.

- **Framework mapping, once per framework.** A map agent reads the framework source and writes a *framework map*
  (extension points, runner, data paths) and a *walking skeleton*, a small program that runs end to end on the
  framework. The map is accepted only after the skeleton runs.
- **Paper implementation, once per paper.** A coding agent writes an algorithm description from the paper, plans
  where each operation and state variable goes in the framework, receives a review of the plan from an independent
  reviewer agent that also reads the paper, and then implements the code with runs in a sandbox.

<p align="center"><img src="figures/dag.png" width="480" alt="Information flow of the three systems"></p>

**FrameJudge** builds a *judge map* of grading criteria (an algorithm checklist from the paper, framework-integrity
criteria from the framework source, and an algorithm-framework rubric), runs the generated code once with a tracer,
and has a grading model return verdicts. The three scores are computed from the verdicts by code.

<p align="center"><img src="figures/judge.png" width="520" alt="FrameJudge"></p>

## Repository layout

| Path | Contents |
|---|---|
| `core/` | agent loop (OpenAI-compatible endpoints and the Claude API), sandboxed tools, PDF to Markdown conversion |
| `paper2frame/` | the generation pipeline (`pipeline.py`), its prompts, framework registry (`frameworks.json`), static check |
| `eval/` | sandboxed evaluation run (`eval_run.py`), anonymised staging of generated code (`prepare.py`, `check_anonymity.py`) |
| `eval/judge/` | FrameJudge: judge map construction, tracer, grading agent, scoring, judge validation with seeded defects |
| `experiments/` | `prepare_frameworks.py` (clean framework copies) and `api_maps.py` (builds framework maps) |
| `baselines/` | harness for the paper-to-code baselines (Paper2Code, DeepCode, AutoReproduce) and the porting agent |
| `requirements/` | pinned environments of the harness and of each framework |

## Setup

The harness and the frameworks use separate Python environments.

```bash
# harness (agent loop, judge)
python -m venv envs/harness && envs/harness/bin/pip install -r requirements/harness.txt
# one environment per framework (Python 3.14), found by the pipeline at envs/<framework>/bin/python
for fw in appfl flower nvflare; do
  python3.14 -m venv envs/$fw && envs/$fw/bin/pip install -r requirements/$fw.txt
done
```

`PAPER2FRAME_PY_<FRAMEWORK>` overrides the interpreter of a framework. Sandboxed runs use `unshare` (Linux user
namespaces) and, where available, a systemd user scope for memory limits.

**Frameworks.** Build the clean framework copies (library code only, with the implementations of the evaluated
algorithms moved out) from upstream checkouts of APPFL v1.11.0, NVIDIA FLARE 2.9.0, and Flower 1.39.0:

```bash
python experiments/prepare_frameworks.py --appfl /path/to/APPFL --nvflare /path/to/NVFlare \
    --flower /path/to/flower --out frameworks --answer-keys answer_keys
```

**Papers.** Convert each paper PDF to Markdown with MinerU (`MINERU_BIN` points to the `mineru` executable):

```bash
python core/paper_prep.py paper.pdf papers_prepared/<paper>
```

## Usage

**Models.** Each role reads its endpoint from the environment: `PAPER2FRAME_GEN_PROVIDER` (`openai` for any
OpenAI-compatible server such as vLLM, or `anthropic`), `PAPER2FRAME_GEN_BASE_URL`, `PAPER2FRAME_GEN_MODEL`,
`PAPER2FRAME_GEN_API_KEY`, and `PAPER2FRAME_GEN_REASONING`.

**1. Build the framework maps** (once per framework, with the model set in `PAPER2FRAME_GEN_*`). A generation run uses
only a map built by its own model, unless `PAPER2FRAME_MAP_MODEL` names the model whose maps every generation model
shares, as in the paper:

```bash
PAPER2FRAME_MAPS_DIR=framework_maps python experiments/api_maps.py appfl nvflare flower
```

**2. Generate an implementation:**

```bash
python paper2frame/pipeline.py --arm paper2frame --paper fedprox --framework flower --out runs/fedprox_flower
```

`--arm direct` runs the direct-generation baseline and `--arm port --reference <dir>` the porting agent. The
paper-to-code baselines run through `baselines/run_baseline.py` after `baselines/setup_baselines.sh`.

**3. Grade with FrameJudge.** See [`eval/judge/README.md`](eval/judge/README.md). In short, `eval/judge/make_rubrics.py`
builds the judge map and `eval/judge/drive.py` runs, stages, and grades the generated code.

## Citation

```bibtex
@misc{kang2026paper2frameframeworkconditionedpapertocodegeneration,
      title={Paper2Frame: Framework-Conditioned Paper-to-Code Generation with Coding Agents}, 
      author={Sungmin Kang and Seok-Ju Hahn and Zhengzhong Tu and Kibaek Kim},
      year={2026},
      eprint={2612.04688},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.04688}, 
}
```

## License

MIT License. See [LICENSE](LICENSE).

"""TaskBench metrics, ported from ``taskbench/evaluate.py`` (microsoft/JARVIS, MIT).

Shen et al., "TaskBench: Benchmarking Large Language Models for Task
Automation", NeurIPS 2024 Datasets and Benchmarks, arXiv:2311.18760.
Section 4 (TaskEval) defines three stages, each with its own metrics:

- 4.1 Task decomposition: ROUGE-1, ROUGE-2 and ROUGE-L F (R1, R2, RL;
  Table 12) and BERTScore F1 (BsF) of the predicted task steps against the
  gold steps. ``evaluate.py`` keys ``step_rouge1``, ``step_rouge2``,
  ``step_rougeL``, ``step_bertscore_f1``.
- 4.2 Tool invocation: node F1 (n-F1), edge F1 (e-F1) and normalized edit
  distance (NED; Table 3). Keys ``node_micro_f1_no_matching``,
  ``link_binary_f1``, ``edit_distance``.
- 4.3 Parameter prediction: parameter-name F1 (t-F1) and name-and-value F1
  (v-F1; Table 4). Keys ``argument_task_argname_binary_f1_no_matching`` and
  ``argument_task_argname_value_binary_f1_no_matching``.

All of them are corpus-level: ``flatten`` pools every sample's items, then
scikit-learn's ``precision_recall_fscore_support`` scores the pool once.
``process_sample`` is the body of the per-sample loop in ``evaluate``,
including its quirks (the argument rewriting of resource graphs, the
fallbacks that join task steps, and the samples it logs as "Parsing Error"
and drops). ``corpus_metrics`` is the part after that loop.

Differences from ``evaluate.py`` (all documented in PORTING.md):

- ``datasets.load_metric("rouge")`` is gone from ``datasets``. Its scorer is
  ``rouge_score`` with ``BootstrapAggregator`` (1000 resamples, ``mid`` =
  median of the bootstrap means). That draw is unseeded upstream. Here it
  uses ``numpy.random.default_rng(ROUGE_BOOTSTRAP_SEED)``.
- ``Levenshtein.ratio`` (``Levenshtein==0.21.1`` in requirements.txt) is the
  normalized Indel similarity. ``levenshtein_ratio`` computes the same value
  without the dependency.
- When an argument fails to parse, ``evaluate.py`` appends the last
  ``new_argument`` it built. If the sample has built none yet, that is the
  previous sample's, in the iteration order of a Python ``set`` of ids,
  which changes with the hash seed: upstream's t-F1 and v-F1 move by a few
  hundredths of a point between runs. 33 Multimedia and 19 HuggingFace gold
  graphs hit this (an out-of-range or malformed ``<node-j>`` as their first
  argument). Here ``process_sample`` leaves a marker and
  ``resolve_carried_arguments`` fills it from the previous sample in id
  order, within each group, as upstream does within each ``evaluate`` call.
  The first sample of a group with a marker is dropped, as upstream's
  ``NameError`` drops it.
- ``evaluate.py`` aborts the whole run on a malformed temporal link. Here
  that sample is dropped like any other parsing error.
"""

from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

# rouge_score's BootstrapAggregator defaults.
ROUGE_BOOTSTRAP_SAMPLES = 1000
ROUGE_BOOTSTRAP_SEED = 0
ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")
# evaluate.py passes model_type="roberta-large" to datasets' bertscore, which
# calls bert_score with batch_size 64 and no baseline rescaling.
BERTSCORE_MODEL = "roberta-large"
BERTSCORE_BATCH_SIZE = 64

_UNSET = object()
# Stands in for the previous sample's last new_argument (see the module docstring).
CARRIED_NAME = "\x00carried-name\x00"
CARRIED_VALUE = "\x00carried-value\x00"
CARRIED_ARGUMENT = {"name": CARRIED_NAME, "value": CARRIED_VALUE}


def get_content_type(content):
    """``evaluate.get_content_type``, verbatim."""
    content = content.strip("'")
    assert isinstance(content, str), content
    # image
    for ext in ["jpg", "png", "jpeg", "gif", "bmp", "tiff", "svg", "ico"]:
        if "." + ext in content:
            return "image"
    # audio
    for ext in ["mp3", "wav", "wma", "ogg", "aac", "flac", "aiff", "au"]:
        if "." + ext in content:
            return "audio"
    # video
    for ext in ["mp4", "avi", "mov", "flv", "wmv", "mkv", "webm", "m4v", "mpg", "mpeg"]:
        if "." + ext in content:
            return "video"
    return "text"


def flatten(gt, pred, types=None):
    """``evaluate.flatten``, verbatim.

    For each sample, every item in the union of gold and predicted items adds
    one position. With ``types`` an item outside ``types`` is 0 on both sides,
    so a hallucinated tool name counts for nothing in node F1.
    """
    assert len(gt) == len(pred)

    gt_flat = []
    pred_flat = []

    for sample_gt, sample_pred in zip(gt, pred):
        union = set()

        union.update(sample_gt)
        union.update(sample_pred)

        for s in union:
            if types:
                if s in types:
                    if s in sample_gt:
                        gt_flat.append(types.index(s) + 1)
                    else:
                        gt_flat.append(0)

                    if s in sample_pred:
                        pred_flat.append(types.index(s) + 1)
                    else:
                        pred_flat.append(0)
                else:
                    gt_flat.append(0)
                    pred_flat.append(0)
            else:
                if s in sample_gt:
                    gt_flat.append(1)
                else:
                    gt_flat.append(0)

                if s in sample_pred:
                    pred_flat.append(1)
                else:
                    pred_flat.append(0)
    return gt_flat, pred_flat


def levenshtein_ratio(a: Sequence, b: Sequence) -> float:
    """``Levenshtein.ratio(a, b)`` for two sequences of hashables.

    Levenshtein 0.21 computes ``1 - indel_distance / (len(a) + len(b))``,
    with the Indel distance ``len(a) + len(b) - 2 * LCS``. Two empty
    sequences give 1.0.
    """
    total = len(a) + len(b)
    if total == 0:
        return 1.0
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b):
            current.append(previous[j] + 1 if x == y else max(previous[j + 1], current[j]))
        previous = current
    distance = total - 2 * previous[-1]
    return 1 - distance / total


def ratio_levenshtein(x, y):
    """``evaluate.ratio_levenshtein``: mean ratio over aligned pairs."""
    assert len(x) == len(y)
    n = len(x)
    total = 0
    for i in range(n):
        total += levenshtein_ratio(x[i], y[i])
    return total / n


def _join_steps(predcition_task_step) -> str:
    """The step-joining fallbacks of ``evaluate``."""
    try:
        if isinstance(predcition_task_step[0], str):
            return "\n".join(predcition_task_step)
        if "task" in predcition_task_step[0]:
            return "\n".join([step["task"] for step in predcition_task_step])
        if "step" in predcition_task_step[0]:
            return "\n".join([step["step"] for step in predcition_task_step])
        if "id" in predcition_task_step[0]:
            return "\n".join([step["id"] for step in predcition_task_step])
        if "step_name" in predcition_task_step[0]:
            return "\n".join([step["step_name"] for step in predcition_task_step])
        return "\n".join([step["description"] for step in predcition_task_step])
    except Exception:  # noqa: BLE001 - upstream falls back to str() on any error
        return str(predcition_task_step)


def _rewrite_arguments(nodes, node_names, tool_output_type_map, links, state, *, prediction: bool) -> None:
    """Rewrite resource-graph arguments in place, as ``evaluate`` does.

    ``<node-j>`` becomes ``{"name": output type of node j, "value": node j's
    tool}`` and adds the link ``node j -> this node``. Anything else becomes
    ``{"name": content type, "value": argument}``. ``state`` holds the last
    ``new_argument``, which upstream reuses when an argument fails.
    """
    for inx, node in enumerate(nodes):
        new_arguments = []
        arguments = node.get("arguments", []) if prediction else node["arguments"]
        for argument in arguments:
            try:
                if isinstance(argument, dict):
                    argument = list(argument.values())[0]
                if isinstance(argument, list):
                    argument = " ".join(argument)
                tagged = isinstance(argument, str) and "<node-" in argument if prediction else "<node-" in argument
                if tagged:
                    index_start = argument.index("<node-") + 6
                    index_end = argument.index(">")
                    if int(argument[index_start:index_end]) == inx:
                        continue
                    tool_name = node_names[int(argument[index_start:index_end])]
                    links.append({"source": tool_name, "target": node["task"]})
                    state["new_argument"] = {"name": tool_output_type_map.get(tool_name, "other"), "value": tool_name}
                else:
                    state["new_argument"] = {"name": get_content_type(argument), "value": argument}
            except Exception:  # noqa: BLE001, S110 - upstream: `except Exception: pass`
                pass
            if state["new_argument"] is _UNSET:
                # Upstream reuses the previous sample's argument here.
                new_arguments.append(CARRIED_ARGUMENT)
                continue
            new_arguments.append(state["new_argument"])
        node["arguments"] = new_arguments


def process_sample(
    label: dict,
    result: Any,
    dependency_type: str,
    tool_output_type_map: dict[str, str] | None,
) -> dict[str, Any]:
    """One iteration of the per-sample loop in ``evaluate``.

    ``label`` is the data.json row (``task_steps``, ``task_nodes``,
    ``task_links``). ``result`` is what inference wrote under ``"result"``.

    Returns ``steps`` (``[prediction text, gold text]``) and ``graph`` (the
    node, link and argument lists), each ``None`` when upstream would not
    have appended it, plus ``error`` when upstream logged "Parsing Error",
    and ``last_argument``, the ``new_argument`` this sample leaves for the
    next one (``None`` when it built none).
    The steps are taken before the graph, so a sample whose graph fails still
    counts toward ROUGE and BERTScore, as upstream.

    In ``graph``, ``label_arg_names`` and ``label_arg_values`` are built from
    the prediction and ``pred_*`` from the label, as in ``evaluate``. F1 is
    symmetric, so the swap does not change a score.
    """
    label = copy.deepcopy(label)
    predcition = {"result": copy.deepcopy(result)}
    out: dict[str, Any] = {"steps": None, "graph": None, "error": None, "last_argument": None}
    state: dict[str, Any] = {"new_argument": _UNSET}
    try:
        predcition_task_step = predcition["result"]["task_steps"]
        label_task_step = label["task_steps"]
        out["steps"] = [_join_steps(predcition_task_step), "\n".join(label_task_step)]

        label_nodes = label["task_nodes"]
        predcition_nodes = predcition["result"]["task_nodes"]

        label_node_name = [node["task"] for node in label_nodes]
        predcition_node_name = [node["task"] for node in predcition_nodes]

        if dependency_type == "resource":
            predcition_node_name = [name.replace("_", " ") for name in predcition_node_name]
            label_node_name = [name.replace("_", " ") for name in label_node_name]
            label_link: list = []
            predcition_link: list = []
            _rewrite_arguments(label_nodes, label_node_name, tool_output_type_map or {}, label_link, state, prediction=False)
            _rewrite_arguments(predcition_nodes, predcition_node_name, tool_output_type_map or {}, predcition_link, state, prediction=True)
        else:
            predcition_link = predcition["result"]["task_links"]
            label_link = label["task_links"]

        predcition_node_argument = [node.get("arguments", []) for node in predcition_nodes]
        label_node_argument = [node["arguments"] for node in label_nodes]

        label_task_arg_name = []
        predcition_task_arg_name = []
        label_task_arg_name_value = []
        predcition_task_arg_name_value = []
        for task, arguments in zip(predcition_node_name, predcition_node_argument):
            for argument in arguments:
                label_task_arg_name.append(f"{task}-{argument['name']}")
                label_task_arg_name_value.append(f"{task}-{argument['name']}-{argument['value']}")
        for task, arguments in zip(label_node_name, label_node_argument):
            for argument in arguments:
                predcition_task_arg_name.append(f"{task}-{argument['name']}")
                predcition_task_arg_name_value.append(f"{task}-{argument['name']}-{argument['value']}")

        for node_name in predcition_node_name:
            assert isinstance(node_name, str), node_name

        # evaluate.py turns links into tuples only when scoring; a malformed
        # temporal link aborts it there. Here it drops this sample.
        label_pairs = [_link_pair(link) for link in label_link]
        predcition_pairs = [_link_pair(link) for link in predcition_link]

        out["graph"] = {
            "label_names": label_node_name,
            "pred_names": predcition_node_name,
            "label_links": label_pairs,
            "pred_links": predcition_pairs,
            "label_arg_names": label_task_arg_name,
            "pred_arg_names": predcition_task_arg_name,
            "label_arg_values": label_task_arg_name_value,
            "pred_arg_values": predcition_task_arg_name_value,
        }
    except Exception as exc:  # noqa: BLE001 - upstream: "Parsing Error: {e}, Ignore #id"
        out["error"] = f"{type(exc).__name__}: {exc}"
    if state["new_argument"] is not _UNSET:
        out["last_argument"] = {
            "name": str(state["new_argument"]["name"]),
            "value": str(state["new_argument"]["value"]),
        }
    return out


def _has_carried(graph: dict) -> bool:
    return any(CARRIED_NAME in item for key in ("label_arg_names", "pred_arg_names") for item in graph[key])


def _fill_carried(graph: dict, carried: dict[str, str]) -> dict:
    filled = dict(graph)
    for key in ("label_arg_names", "pred_arg_names", "label_arg_values", "pred_arg_values"):
        filled[key] = [
            item.replace(CARRIED_NAME, carried["name"]).replace(CARRIED_VALUE, carried["value"]) for item in graph[key]
        ]
    return filled


def resolve_carried_arguments(processed: Sequence[dict]) -> list[dict | None]:
    """Each row's graph with carried arguments filled in, aligned with ``processed``.

    Walks the rows in ``id`` order and fills a marker with the previous row's
    ``last_argument``. A row with a marker and nothing before it gets
    ``None`` (upstream raises ``NameError`` and drops it).
    """
    graphs: list[dict | None] = [row.get("graph") for row in processed]
    previous: dict[str, str] | None = None
    for i in sorted(range(len(processed)), key=lambda index: str(processed[index].get("id", index))):
        graph = graphs[i]
        if graph is not None and _has_carried(graph):
            graphs[i] = None if previous is None else _fill_carried(graph, previous)
        if processed[i].get("last_argument") is not None:
            previous = processed[i]["last_argument"]
    return graphs


def _link_pair(link) -> list:
    pair = (link["source"], link["target"])
    hash(pair)
    return list(pair)


def _prfs(gt_flat, pred_flat, **kwargs):
    from sklearn.metrics import precision_recall_fscore_support as prfs

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return prfs(gt_flat, pred_flat, **kwargs)


def _binary_f1(gt: list[list], pred: list[list]) -> float:
    gt_flat, pred_flat = flatten(gt, pred)
    if not gt_flat:
        return math.nan
    return float(_prfs(gt_flat, pred_flat, average="binary")[2])


def graph_metrics(graphs: Sequence[dict], tool_ids: Sequence[str]) -> dict[str, float]:
    """n-F1, e-F1, t-F1, v-F1 and NED over the samples whose graph parsed.

    ``tool_ids`` is ``tool_desc.json["nodes"][*]["id"]`` in file order. Node
    F1 is the micro F1 over those tools (label 0, a tool outside the list,
    is excluded). NED is ``1 - mean(Levenshtein.ratio)`` of the tool-index
    sequences, with an unknown tool mapped to 0.
    """
    nan = {"n_f1": math.nan, "e_f1": math.nan, "t_f1": math.nan, "v_f1": math.nan, "ned": math.nan}
    if not graphs:
        return nan
    label_names = [g["label_names"] for g in graphs]
    pred_names = [g["pred_names"] for g in graphs]

    types = list(range(1, len(tool_ids) + 1))
    types_name = list(tool_ids)
    gt_flat, pred_flat = flatten(label_names, pred_names, types=types_name)
    n_f1 = float(_prfs(gt_flat, pred_flat, labels=types, average="micro")[2]) if gt_flat else math.nan

    t_f1 = _binary_f1([g["label_arg_names"] for g in graphs], [g["pred_arg_names"] for g in graphs])
    v_f1 = _binary_f1([g["label_arg_values"] for g in graphs], [g["pred_arg_values"] for g in graphs])

    tool_map = {tool: i + 1 for i, tool in enumerate(tool_ids)}
    tool_map["<PAD>"] = -1
    labels = [[tool_map.get(name, 0) for name in names] for names in label_names]
    predictions = [[tool_map.get(name, 0) for name in names] for names in pred_names]
    ned = 1 - ratio_levenshtein(predictions, labels)

    e_f1 = _binary_f1(
        [[tuple(link) for link in g["label_links"]] for g in graphs],
        [[tuple(link) for link in g["pred_links"]] for g in graphs],
    )
    return {"n_f1": n_f1, "e_f1": e_f1, "t_f1": t_f1, "v_f1": v_f1, "ned": float(ned)}


def rouge_per_sample(pairs: Iterable[Sequence[str]]) -> list[dict[str, float]]:
    """ROUGE F per sample, as datasets' ``rouge`` metric scores them.

    ``RougeScorer(use_stemmer=False)`` with the default tokenizer,
    ``scorer.score(reference, prediction)``. Needs ``rouge-score``.
    """
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(list(ROUGE_TYPES), use_stemmer=False)
    rows = []
    for prediction, reference in pairs:
        score = scorer.score(reference, prediction)
        rows.append({key: float(score[key].fmeasure) for key in ROUGE_TYPES})
    return rows


def bootstrap_mid(values: Sequence[float], *, n_samples: int = ROUGE_BOOTSTRAP_SAMPLES, seed: int = ROUGE_BOOTSTRAP_SEED) -> float:
    """``BootstrapAggregator(...).aggregate()[key].mid`` for one column.

    Resample the rows with replacement ``n_samples`` times, take each mean,
    and return the 50th percentile of those means.
    """
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        return math.nan
    rng = np.random.default_rng(seed)
    means = np.empty(n_samples)
    for i in range(n_samples):
        means[i] = data[rng.integers(0, data.size, size=data.size)].mean()
    return float(np.percentile(means, 50))


def bertscore_f1_per_sample(pairs: Sequence[Sequence[str]], *, model_type: str = BERTSCORE_MODEL, batch_size: int = BERTSCORE_BATCH_SIZE) -> list[float]:
    """BERTScore F1 per sample (``bert_score.score``, roberta-large, layer 17).

    Needs ``bert-score`` and ``torch``. Upstream reports the mean.
    """
    if not pairs:
        return []
    from bert_score import score

    candidates = [prediction for prediction, _ in pairs]
    references = [reference for _, reference in pairs]
    _, _, f1 = score(candidates, references, model_type=model_type, batch_size=batch_size, verbose=False)
    return [float(value) for value in f1.tolist()]


def corpus_metrics(
    processed: Sequence[dict],
    tool_ids: Sequence[str],
    *,
    rouge_rows: Sequence[dict[str, float] | None] | None = None,
    bertscore_rows: Sequence[float | None] | None = None,
) -> dict[str, float]:
    """``evaluate`` for one (split, n_tool) group.

    ``processed`` are ``process_sample`` results. ``rouge_rows`` and
    ``bertscore_rows`` are aligned with it (``None`` where the sample has no
    steps). Leave them out to skip the step metrics. Returns the paper's
    metrics plus upstream's support counts: ``samples`` (``all_samples``),
    ``node_supports`` and ``step_supports``. With no graph support every
    metric is NaN, as upstream skips the group.
    """
    graphs = [graph for graph in resolve_carried_arguments(processed) if graph is not None]
    with_steps = [i for i, row in enumerate(processed) if row.get("steps") is not None]
    out: dict[str, float] = {
        "samples": float(len(processed)),
        "node_supports": float(len(graphs)),
        "step_supports": float(len(with_steps)),
    }
    out.update(graph_metrics(graphs, tool_ids))
    if rouge_rows is not None:
        for key in ROUGE_TYPES:
            column = [rouge_rows[i][key] for i in with_steps if rouge_rows[i] is not None]
            out[key] = bootstrap_mid(column) if graphs else math.nan
    if bertscore_rows is not None:
        column = [bertscore_rows[i] for i in with_steps if bertscore_rows[i] is not None]
        out["bertscore_f1"] = float(np.mean(column)) if graphs and column else math.nan
    return out

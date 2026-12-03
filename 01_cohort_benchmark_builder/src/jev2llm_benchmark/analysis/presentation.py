"""仅消费聚合结果的中文呈现；不读取预测、gold、病例或其他实验文件。

render_report 返回 Markdown，由主 driver 决定报告落盘位置。唯一的文件副作用
是可选的 run/figures/*.svg 和 *.png；不评分、不 bootstrap、不构造新 contrast。
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

__all__ = ["render_report"]

_MODEL_ORDER = ("JEV", "GPT", "Gemini", "DeepSeek", "GLM", "Qwen", "Claude")
_MAIN_MODELS = frozenset(("GPT", "Gemini", "DeepSeek", "GLM"))
_PRIMARY_BINARY_TASKS = ("ed_critical", "ed_return_72h", "inp_death", "inp_icu_after_24h")
_PUBLIC_CONFIGURATIONS = ("medqa_4opt", "medqa_5opt", "medxpertqa_text", "diagnosisarena", "pubmedqa",
                          "metamedqa", "mmlu_medical6", "mmlu_pro_health", "medmcqa_single_validation")
_INK = "#0b0b0b"
_SURFACE = "#fcfcfb"
_BLUE = "#2a78d6"
_GRID = "#e1e0d9"


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except (OverflowError, ValueError):
        return None


def _text(value: Any) -> str:
    if value is None:
        return "—"
    return (str(value).replace("\\", "\\\\").replace("|", "\\|")
            .replace("\n", " ").replace("\r", " ").replace("<", "&lt;")
            .replace(">", "&gt;").replace("`", "&#96;"))


def _number(value: Any, digits: int = 4, signed: bool = False) -> str:
    number = _finite(value)
    if number is None:
        return "—"
    if digits == 0:
        return f"{number:,.0f}"
    return format(number, f"{'+' if signed else ''}.{digits}f")


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return "未提供此部分的聚合结果。\n"
    lines = ["| " + " | ".join(_text(h) for h in headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(_text(v) for v in row) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def _rows(result: Mapping[str, Any], name: str) -> list[Mapping[str, Any]]:
    value = result.get(name, [])
    if not isinstance(value, list) or any(not isinstance(row, Mapping) for row in value):
        raise ValueError(f"{name}_requires_aggregate_mapping_rows")
    return value


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    model = str(row.get("model", ""))
    rank = _MODEL_ORDER.index(model) if model in _MODEL_ORDER else len(_MODEL_ORDER)
    return (str(row.get("scope", "")), str(row.get("dataset", "")),
            str(row.get("task", "")), rank, model, str(row.get("condition", "")),
            str(row.get("parse_policy", "")), str(row.get("arm_id", "")))


def _point(row: Mapping[str, Any], metric: str) -> float | None:
    if row.get("metric_available") is False:
        return None
    return _finite(_mapping(row.get("point")).get(metric))


def _metric(row: Mapping[str, Any], name: str) -> str:
    estimate = _point(row, name)
    if estimate is None:
        return "—（不可用）"
    out = _number(estimate, 0 if name == "correct" else 4)
    ci = _mapping(_mapping(row.get("ci")).get(name))
    if not ci:
        return out if name in ("correct", "accuracy_selected_lower", "accuracy_selected_upper") else out + "（CI未提供）"
    lower, upper = _finite(ci.get("lower")), _finite(ci.get("upper"))
    valid = _finite(ci.get("valid_replicates"))
    if lower is not None and upper is not None and lower <= upper and valid != 0:
        out += f" [{_number(lower)}, {_number(upper)}]"
    else:
        out += "（CI不可用）"
    return out + f"; B={_number(ci.get('valid_replicates'), 0)}/{_number(ci.get('replicates'), 0)}"


def _rate(numerator: Any, denominator: Any) -> str:
    top, bottom = _finite(numerator), _finite(denominator)
    return _number(top / bottom) if top is not None and bottom is not None and bottom > 0 else "—"


def _flags(row: Mapping[str, Any]) -> str:
    group = "partial" if row.get("partial") else "主分析集（非partial）" if _is_core(row) else "supplemental/非主解析（非partial）"
    return str(row.get("parse_policy", "未提供")) + " / " + group


def _identity(row: Mapping[str, Any]) -> list[Any]:
    return [row.get("dataset"), row.get("task"), row.get("model"),
            row.get("condition"), row.get("reader"), row.get("arm_id"), _flags(row)]


def _is_core(row: Mapping[str, Any]) -> bool:
    # 不从完整覆盖倒推 partial，也不把 rounding 补充结果提升为 strict 主分析。
    expected_policy = "native" if row.get("scope") == "mm" else "strict"
    return (row.get("scope") in ("mm", "public") and not row.get("partial", False) and
            ((row.get("model") in _MAIN_MODELS and row.get("parse_policy") == expected_policy) or
             (row.get("model") == "JEV" and row.get("parse_policy") == "native")))


def _source_paths(value: Any, root: Path) -> str:
    """只格式化主driver提供的路径；绝不打开这些文件。"""
    values = value if isinstance(value, (list, tuple)) else [value]
    rendered = []
    for entry in values:
        if not isinstance(entry, (str, Path)) or not str(entry):
            continue
        path = Path(entry)
        if not path.is_absolute():
            path = root / path
        # 外部 URL/路径不是本项目链接；不扫描或解析其内容。
        if ".." in path.parts or not path.is_relative_to(root):
            rendered.append("（项目外来源路径省略）")
        else:
            rendered.append(str(path))
    return "; ".join(rendered) or "—"


def _coverage_table(rows: Sequence[Mapping[str, Any]], root: Path) -> str:
    return _table(
        ["范围", "模型", "条件", "reader", "数据集", "臂", "解析/完整性", "目标selected", "冻结selected",
         "attempted unique", "valid", "missing", "valid/全目标", "valid/原冻结", "概率可用", "概率可用/全目标", "来源（仅路径）"],
        [[r.get("scope"), r.get("model"), r.get("condition"), r.get("reader"), r.get("dataset"), r.get("arm_id"),
          _flags(r), _number(r.get("target_selected"), 0), _number(r.get("frozen_selected"), 0),
          _number(r.get("attempted_unique"), 0), _number(r.get("valid"), 0),
          _number(r.get("missing"), 0), _rate(r.get("valid"), r.get("target_selected")),
          _rate(r.get("valid"), r.get("frozen_selected")), _number(r.get("probability_available"), 0),
          _rate(r.get("probability_available"), r.get("target_selected")), _source_paths(r.get("source_predictions"), root)]
         for r in rows])


def _metric_table(rows: Sequence[Mapping[str, Any]], metrics: Sequence[tuple[str, str]]) -> str:
    headers = ["数据集", "任务", "模型", "条件", "reader", "臂", "解析/完整性", "selected", "valid", "missing", "概率/指标可用", "valid/selected", "clusters"]
    headers += [label for _, label in metrics]

    def values(subset: Sequence[Mapping[str, Any]]) -> list[list[Any]]:
        return [_identity(r) + [_number(r.get(k), 0) for k in
                               ("selected_count", "valid_count", "missing_count", "metric_available")]
                + [_rate(r.get("valid_count"), r.get("selected_count")), _number(r.get("cluster_count"), 0)]
                + [_metric(r, key) for key, _ in metrics] for r in subset]

    complete = [r for r in rows if not r.get("partial")]
    partial = [r for r in rows if r.get("partial")]
    out = _table(headers, values(complete)) if complete or not partial else ""
    if partial:
        out += "\n#### Partial附表（不进入主比较）\n\n" + _table(headers, values(partial))
    return out


def _paired_table(rows: Sequence[Mapping[str, Any]]) -> str:
    return _table(
        ["contrast", "范围", "数据集", "任务", "metric", "left arm", "right arm", "共同selected",
         "共同输出valid", "metric共同valid（实际指标分母）", "clusters", "Δ=left−right", "95% pointwise CI", "有效B/总B", "方法"],
        [[r.get("contrast_id"), r.get("scope"), r.get("dataset"), r.get("task"), r.get("metric"),
          r.get("left_arm"), r.get("right_arm"), _number(r.get("common_selected"), 0),
          _number(r.get("common_valid"), 0), _number(r.get("metric_common_valid"), 0), _number(r.get("cluster_count"), 0),
          _number(r.get("estimate"), signed=True),
          (f"[{_number(r.get('lower'))}, {_number(r.get('upper'))}]"
           if _finite(r.get("lower")) is not None and _finite(r.get("upper")) is not None
           and r["lower"] <= r["upper"] and _finite(r.get("valid_replicates")) != 0
           else "不可用"),
          f"{_number(r.get('valid_replicates'), 0)}/{_number(r.get('replicates'), 0)}", r.get("method")]
         for r in rows])


def _chart_text(value: Any) -> str:
    # 轴标签只用技术英文；中文说明放在Markdown。无需下载或安装字体。
    return str(value).encode("ascii", "replace").decode("ascii").replace("\n", " ")


def _label(row: Mapping[str, Any]) -> str:
    fields = [str(row.get(k, "")) for k in ("task", "model", "condition")]
    if row.get("reader"):
        fields.append(str(row["reader"]))
    if row.get("partial"):
        fields.append("partial")
    return _chart_text(" / ".join(fields))


def _interval(ax: Any, y: int, estimate: float, lower: Any, upper: Any,
              valid_replicates: Any = None) -> None:
    lo, hi = _finite(lower), _finite(upper)
    if lo is not None and hi is not None and lo <= hi and _finite(valid_replicates) != 0:
        ax.hlines(y, lo, hi, color=_BLUE, linewidth=2)
    ax.plot(estimate, y, "o", color=_BLUE, markersize=8,
            markeredgecolor=_SURFACE, markeredgewidth=2)


def _style_axis(ax: Any) -> None:
    ax.set_facecolor(_SURFACE)
    ax.tick_params(colors=_INK, labelsize=9, length=0)
    ax.grid(axis="x", color=_GRID, linewidth=.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _figures(run: Path, public: Sequence[Mapping[str, Any]], binary: Sequence[Mapping[str, Any]],
             score: Sequence[Mapping[str, Any]], reader_pairs: Sequence[Mapping[str, Any]],
             readers: Sequence[Mapping[str, Any]], primary_tasks: Sequence[str]) -> list[tuple[str, Path]]:
    """小量静态图；所有数值都已是输入点估计/区间/覆盖计数。"""
    public = [r for r in public if _point(r, "accuracy") is not None]
    binary = [r for r in binary if r.get("condition") == "text" and r.get("task") in primary_tasks
              and (_point(r, "auroc") is not None or _point(r, "binary_brier") is not None)]
    score = [r for r in score if _point(r, "mae") is not None]
    reader_pairs = [r for r in reader_pairs if _finite(r.get("estimate")) is not None]
    readers = [r for r in readers if _finite(r.get("selected_cases")) is not None
               and r["selected_cases"] > 0]
    if not any((public, binary, score, reader_pairs, readers)):
        return []
    # 不导入项目评分模块；使用Figure/Agg而不修改全局交互backend。
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    directory = run / "figures"
    if directory.is_symlink():
        raise ValueError("figures_directory_must_not_be_symlink")
    directory.mkdir(parents=True, exist_ok=True)
    images: list[tuple[str, Path]] = []

    def new_figure(width: float, height: float) -> Any:
        fig = Figure(figsize=(width, height), facecolor=_SURFACE, layout="constrained")
        FigureCanvasAgg(fig)
        return fig

    def save(fig: Any, stem: str, caption: str) -> None:
        for extension in ("svg", "png"):
            path = directory / f"{stem}.{extension}"
            if path.is_symlink():
                raise ValueError("figure_output_must_not_be_symlink")
            metadata = {"Date": None, "Creator": "jev2llm aggregate presentation"} if extension == "svg" else {
                "Software": "jev2llm aggregate presentation"}
            with path.open("xb") as stream:
                fig.savefig(stream, format=extension, dpi=150, metadata=metadata, facecolor=_SURFACE)
        images.append((caption, directory / f"{stem}.svg"))
        fig.clear()

    # 一种强调色；模型身份由完整行标签编码，不用七种近似颜色/名次着色。
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.color": _INK,
                         "axes.labelcolor": _INK, "svg.hashsalt": "jev2llm-aggregate",
                         "svg.fonttype": "none", "text.usetex": False}):
        if public:
            configs = sorted({(str(r.get("model", "")), str(r.get("condition", "")),
                               str(r.get("parse_policy", ""))) for r in public},
                             key=lambda c: (_MODEL_ORDER.index(c[0]) if c[0] in _MODEL_ORDER else 99, c))
            tasks = sorted({(str(r.get("dataset", "")), str(r.get("task", ""))) for r in public})
            index = {(c, t): [] for c in configs for t in tasks}
            for r in public:
                c = tuple(str(r.get(k, "")) for k in ("model", "condition", "parse_policy"))
                t = tuple(str(r.get(k, "")) for k in ("dataset", "task"))
                index[c, t].append(_point(r, "accuracy"))
            # 重复配置×任务不取最大、不静默平均：冲突cell留空，逐行表保留数据。
            values = [[index[c, t][0] if len(index[c, t]) == 1 else float("nan") for t in tasks]
                      for c in configs]
            fig = new_figure(max(7., 1.0 * len(tasks) + 4.), max(3., .38 * len(configs) + 2.))
            ax = fig.subplots()
            cmap = LinearSegmentedColormap.from_list("aggregate_blue", ["#cde2fb", "#0d366b"])
            cmap.set_bad(_GRID)
            image = ax.imshow(values, vmin=0, vmax=1, cmap=cmap, aspect="auto")
            ax.set_xticks(range(len(tasks)), [_chart_text(t[0] if t[0] == t[1] else " / ".join(t))
                                                   for t in tasks], rotation=35, ha="right")
            ax.set_yticks(range(len(configs)), [_chart_text(" / ".join(c)) for c in configs])
            ax.set_xticks([i - .5 for i in range(len(tasks) + 1)], minor=True)
            ax.set_yticks([i - .5 for i in range(len(configs) + 1)], minor=True)
            ax.grid(which="minor", color=_SURFACE, linewidth=1)
            ax.set_title("Public accuracy | primary native JEV / strict arms")
            ax.tick_params(which="both", length=0, labelsize=9)
            for spine in ax.spines.values():
                spine.set_visible(False)
            fig.colorbar(image, ax=ax, label="Accuracy (valid subset)", shrink=.8)
            save(fig, "public_accuracy", "公开主分析accuracy热图：仅非partial的native JEV/strict臂，不宣称覆盖完整；灰格表示无唯一可用聚合值。分母与CI见公开表。")
        if binary:
            binary = sorted(binary, key=_sort_key)
            fig = new_figure(13., max(3., .33 * len(binary) + 2.))
            axes = fig.subplots(1, 2, sharey=True)
            for ax, metric, title in zip(axes, ("auroc", "binary_brier"), ("AUROC (higher)", "Binary Brier (lower)")):
                _style_axis(ax)
                for y, r in enumerate(binary):
                    value = _point(r, metric)
                    if value is not None:
                        ci = _mapping(_mapping(r.get("ci")).get(metric))
                        _interval(ax, y, value, ci.get("lower"), ci.get("upper"), ci.get("valid_replicates"))
                ax.set_xlabel(title)
                ax.set_xlim(0, 1)
                ax.set_title("MM text | " + title)
            axes[0].set_yticks(range(len(binary)), [_label(r) for r in binary])
            axes[0].invert_yaxis()
            save(fig, "mm_text_binary", "MM主4项binary任务text条件：AUROC与binary Brier分轴呈现，不能合成rank total。点及区间见构念表。")
        if score:
            score = sorted(score, key=lambda r: (str(r.get("condition", "")), _sort_key(r)))
            fig = new_figure(10., max(3., .36 * len(score) + 2.))
            ax = fig.subplots()
            _style_axis(ax)
            for y, r in enumerate(score):
                ci = _mapping(_mapping(r.get("ci")).get("mae"))
                _interval(ax, y, _point(r, "mae"), ci.get("lower"), ci.get("upper"), ci.get("valid_replicates"))
            ax.set_yticks(range(len(score)), [_label(r) for r in score])
            ax.set_ylim(len(score) - .5, -.5)
            limits = [_point(r, "mae") for r in score]
            limits += [value for r in score for value in
                       [_finite(_mapping(_mapping(r.get("ci")).get("mae")).get("upper"))]
                       if value is not None]
            ax.set_xlim(0, max(max(limits) * 1.08, .1))
            ax.set_xlabel("Expected-distribution MAE (lower)")
            ax.set_title("ESI | expected-distribution MAE by condition")
            save(fig, "esi_expected_mae", "ESI分布期望MAE按condition呈现；不是raw scalar MAE，也不是众数accuracy。表中分别列出三者。")
        if reader_pairs:
            metrics = sorted({str(r.get("metric", "")) for r in reader_pairs})
            fig = new_figure(11., max(3., .4 * len(reader_pairs) + 1.4 * len(metrics)))
            heights = [max(2, sum(str(r.get("metric", "")) == metric for r in reader_pairs)) for metric in metrics]
            axes = fig.subplots(len(metrics), 1, squeeze=False, gridspec_kw={"height_ratios": heights})
            for ax, metric in zip(axes[:, 0], metrics):
                subset = [r for r in reader_pairs if str(r.get("metric", "")) == metric]
                _style_axis(ax)
                ax.axvline(0, color="#c3c2b7", linewidth=1)
                for y, r in enumerate(subset):
                    _interval(ax, y, r["estimate"], r.get("lower"), r.get("upper"), r.get("valid_replicates"))
                ax.set_yticks(range(len(subset)), [_chart_text(" / ".join(str(r.get(k, "")) for k in
                                                                        ("task", "left_arm", "right_arm"))) for r in subset])
                ax.invert_yaxis()
                ax.set_xlabel("Delta left - right | " + _chart_text(metric))
                ax.set_title("JEV reader / report | " + _chart_text(metric))
            save(fig, "jev_reader_report_delta", "JEV reader/report配对Δ固定展示主4binary的AUROC、ESI期望MAE及disposition accuracy；其他指标见完整配对表。每metric单轴，left−right，不命名显著胜负。")
        elif readers:
            fig = new_figure(11., max(3., .4 * len(readers) + 2.))
            axes = fig.subplots(1, 2, sharey=True)
            for ax, key, title in zip(axes, ("valid_cases", "judgment_reachable"),
                                      ("Valid / selected cases", "Judgment reachable (items)")):
                _style_axis(ax)
                for y, r in enumerate(readers):
                    value = _finite(r.get(key))
                    if value is not None:
                        displayed = value / r["selected_cases"] if key == "valid_cases" else value
                        _interval(ax, y, displayed, None, None)
                ax.set_xlim(0, 1) if key == "valid_cases" else ax.set_xlim(left=0)
                ax.set_xlabel(title)
                ax.set_title("Reader coverage | " + title)
            axes[0].set_yticks(range(len(readers)), [_chart_text(f"{r.get('model')} / {r.get('version')}") for r in readers])
            axes[0].invert_yaxis()
            save(fig, "reader_coverage", "Reader原始/对齐覆盖：左侧valid/selected病例比例，右侧可达judgment题数；不同单位不相除，不推导JEV能力差。")
    return images


def _binary_tradeoffs(rows: Sequence[Mapping[str, Any]]) -> str:
    compared = []
    keys = ("dataset", "task", "condition")
    for jev in rows:
        if jev.get("model") != "JEV":
            continue
        # 同一个模型/条件若有多个臂，不替调用者挑选某个更有利的版本。
        group = [r for r in rows if all(r.get(k) == jev.get(k) for k in keys)]
        if sum(r.get("model") == "JEV" for r in group) != 1:
            continue
        for other in group:
            if other.get("model") == "JEV" or sum(r.get("model") == other.get("model") for r in group) != 1:
                continue
            ja, jb = _point(jev, "auroc"), _point(jev, "binary_brier")
            oa, ob = _point(other, "auroc"), _point(other, "binary_brier")
            if any(v is None for v in (ja, jb, oa, ob)):
                continue
            da, db = ja - oa, jb - ob
            if da > 0 and db > 0:
                description = "AUROC较高，同时Brier较高（排序/概率误差权衡）"
            elif da < 0 and db < 0:
                description = "AUROC较低，同时Brier较低（排序/概率误差权衡）"
            else:
                description = "两指标方向见数值；不合并为总体名次或显著胜负"
            compared.append([jev.get("dataset"), jev.get("task"), jev.get("condition"),
                             jev.get("arm_id"), other.get("arm_id"), _number(da, signed=True),
                             _number(db, signed=True), _number(jev.get("valid_count"), 0),
                             _number(other.get("valid_count"), 0), description])
    return _table(["数据集", "任务", "条件", "JEV臂", "比较臂", "ΔAUROC", "Δbinary Brier", "JEV valid",
                   "比较valid", "仅描述性解读"], compared)


def _compact_findings(public: Sequence[Mapping[str, Any]], mm: Sequence[Mapping[str, Any]]) -> str:
    """预定配置/任务的并列表；无总分、获胜筛选或新增推断。"""
    models = _MODEL_ORDER[:5]

    def unique(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
        return rows[0] if len(rows) == 1 else None

    def value(row: Mapping[str, Any] | None, metric: str, probability: bool = False) -> str:
        if row is None:
            return "—（缺少或非唯一）"
        denominator = row.get("metric_available") if probability else row.get("valid_count")
        return _number(_point(row, metric)) + "; n=" + _number(denominator, 0) + "/" + _number(row.get("selected_count"), 0)

    public_matrix = []
    for dataset in _PUBLIC_CONFIGURATIONS:
        public_matrix.append([dataset] + [value(unique([r for r in public if r.get("dataset") == dataset and
                                                       r.get("model") == model]), "accuracy") for model in models])
    binary_matrix = []
    for task in _PRIMARY_BINARY_TASKS:
        cells = []
        for model in models:
            row = unique([r for r in mm if _is_core(r) and r.get("task") == task and
                          r.get("condition") == "text" and r.get("model") == model])
            cells.append(value(row, "auroc", True) + " / Brier=" + value(row, "binary_brier", True))
        binary_matrix.append([task] + cells)
    esi_matrix = []
    for condition in ("text", "text_report"):
        esi_matrix.append([condition] + [value(unique([r for r in mm if _is_core(r) and r.get("task") == "ed_acuity"
                                                      and r.get("condition") == condition and r.get("model") == model]),
                                              "mae", True) for model in models])
    return ("## 主要结果速览（固定配置/任务，不合总分）\n\n"
            "每格n是该指标有效分母/该任务selected：公开accuracy使用valid，binary/ESI概率指标使用metric_available。"
            "不同模型n不同，数值不可冒充共同有效集的配对结果；CI及完整覆盖另见后文。\n\n"
            "### 公开9配置 accuracy（JEV native vs 4 strict）\n\n"
            + _table(["数据配置"] + list(models), public_matrix)
            + "\n### MM text主4binary AUROC / binary Brier\n\n"
            + _table(["固定任务"] + list(models), binary_matrix)
            + "\n### ESI分布期望MAE：text / text_report\n\n"
            + _table(["condition"] + list(models), esi_matrix)
            + "\nAUROC较高与binary Brier较低分别描述排序和概率误差，不合成为rank total；"
            "相对JEV的数值驱动权衡见构念部分，不据CI跨零命名显著胜负。\n")


def render_report(root: Path, run: Path, result: dict) -> str:
    """返回自包含中文Markdown；仅允许写run/figures的聚合SVG/PNG。

    路径使用绝对项目/图路径，因此主driver把同一文本放在run或root/reports均可。
    不自动写报告、不读取来源路径、不计算真实评分、CI或配对集合。
    """
    if not isinstance(result, dict):
        raise TypeError("result_requires_aggregate_dict")
    root, run = Path(root).absolute(), Path(run).absolute()
    config = _mapping(result.get("config"))
    summary = _mapping(result.get("dataset_summary"))
    coverage = sorted(_rows(result, "coverage_rows"), key=_sort_key)
    metrics = sorted(_rows(result, "metric_rows"), key=_sort_key)
    pairs = sorted(_rows(result, "paired_rows"), key=lambda r: tuple(str(r.get(k, "")) for k in
                                                                  ("scope", "contrast_id", "dataset", "task", "metric")))
    readers = sorted(_rows(result, "reader_coverage_rows"), key=lambda r: (str(r.get("model", "")), str(r.get("version", ""))))
    unavailable = _rows(result, "unavailable_arms")
    public = [r for r in metrics if r.get("scope") == "public"]
    core = [r for r in public if _is_core(r)]
    supplemental = [r for r in public if not _is_core(r)]
    mm = [r for r in metrics if r.get("scope") == "mm"]
    binary = [r for r in mm if r.get("primitive") == "noul"]
    choice = [r for r in mm if r.get("primitive") == "choice"]
    score = [r for r in mm if r.get("primitive") == "score"]
    arms = {str(r.get("arm_id", "")): r for r in metrics}

    def pair_conditions(row: Mapping[str, Any]) -> set[str]:
        return {str(arms.get(str(row.get(side, "")), {}).get("condition", ""))
                for side in ("left_arm", "right_arm")}

    jev_pairs = [r for r in pairs if r.get("scope") == "mm"
                 and all(arms.get(str(r.get(side, "")), {}).get("model") == "JEV"
                         for side in ("left_arm", "right_arm"))]
    vlm_pairs = [r for r in pairs if r.get("scope") == "mm" and
                 pair_conditions(r) & {"text_image", "text_report"} and r not in jev_pairs and
                 all(arms.get(str(r.get(side, "")), {}).get("model") != "JEV"
                     for side in ("left_arm", "right_arm"))]
    other_pairs = [r for r in pairs if r not in jev_pairs and r not in vlm_pairs]
    reader_pairs = [r for r in jev_pairs if len(pair_conditions(r)) == 2 and
                    any("reader" in c.lower() or "reading" in c.lower() for c in pair_conditions(r)) and
                    any("report" in c.lower() for c in pair_conditions(r))]
    primary_tasks = _PRIMARY_BINARY_TASKS
    # 图的子集按批准任务/指标预先固定；其余配对完整保留在Markdown表，不按表现筛选。
    reader_plot_pairs = [r for r in reader_pairs if
                         (r.get("task") in _PRIMARY_BINARY_TASKS and r.get("metric") == "auroc") or
                         (r.get("task") == "ed_acuity" and r.get("metric") == "mae") or
                         (r.get("task") == "ed_disposition" and r.get("metric") == "accuracy")]
    images = _figures(run, core, [r for r in binary if not r.get("partial")],
                      [r for r in score if r.get("task") == "ed_acuity" and not r.get("partial")],
                      reader_plot_pairs, readers, primary_tasks)
    parts = ["# 医学分析聚合汇总报告\n",
             "本报告仅呈现主driver提供的冻结聚合结果，不读取预测/gold/病例/图像/凭据/权重，不运行评分或重采样。"
             "未提供的指标显示不可用，不补造概率、配对或获胜模型。所有accuracy均是对应任务/解析规则下的表现，"
             "不是generic top-1总体临床能力。\n",
             _compact_findings(core, mm),
             "## 1. 数据与分析口径\n",
             _table(["MM selected题数", "MM cases", "MM patient clusters（实际聚合）", "bootstrap replicates", "seed"],
                    [[_number(summary.get("selected"), 0), _number(summary.get("cases"), 0),
                      _number(summary.get("patient_clusters"), 0), _number(config.get("replicates"), 0),
                      _number(config.get("seed"), 0)]]),
             _table(["公开数据配置数（若提供）", "公开配置记录总数（不声称跨套件去重）"],
                    [[_number(summary.get("public_configurations"), 0), _number(summary.get("public_configuration_records"), 0)]]),
             _table(["任务", "冻结selected"], [[task, _number(count, 0)]
                    for task, count in sorted(_mapping(summary.get("tasks")).items(), key=lambda item: str(item[0]))]),
             "区间按批准主方法为患者/source cluster bootstrap的95% pointwise percentile CI。"
             "总replicates与seed按上表输入显示（批准计划为2000次；此呈现模块不会强制改写输入）。"
             "每个指标另列有效replicates B；单类样本可能令AUROC区间不可用。"
             "这些是逐点区间，不是多重比较校正、同时区间或显著胜负判定；不按多重比较筛榜。\n",
             "覆盖计数严格区分目标selected、冻结selected、尝试过的唯一题、有效输出、缺失及概率可用。"
             "任务表的selected/valid/missing是该臂该任务分母，不能把病例数或总selected当作每项指标分母。"
             "valid与概率可用子集可能不同，missing不能当作已正确/错误预测；selected上下界只展示输入值。"
             "reading臂的原冻结队列可能小于正式全目标；valid/原冻结不能代替valid/全目标，二者必须并列。\n",
             "## 2. 公开基准：核心9配置 JEV vs 4 strict准确率与覆盖\n",
             f"批准的公开数据配置目标为9；本次输入主表含{len({str(r.get('dataset')) for r in core})}个数据配置、"
             f"{len({str(r.get('arm_id')) for r in core})}个臂，"
             f"非JEV strict模型数为{len({str(r.get('model')) for r in core if r.get('model') != 'JEV'})}。"
             "仅非partial的JEV native或GPT/Gemini/DeepSeek/GLM strict解析臂进入下表；缺少的配置不作填补，也不宣称已完成计划。"
             "四模型身份以输入为准，模型alias未认证，不能由名称推定供应商checkpoint。\n",
             "批准的九配置为：" + ", ".join(_PUBLIC_CONFIGURATIONS) + "。不存在跨公开套件去重/合并评分的主张。\n",
             _metric_table(core, [("accuracy", "accepted accuracy"), ("primary_accuracy", "primary accuracy（若提供）"),
                                  ("correct", "observed correct"),
                                  ("accuracy_selected_lower", "selected accuracy下界"),
                                  ("accuracy_selected_upper", "selected accuracy上界")]),
             "### 公开主臂覆盖（与有效子集准确率分开）\n",
             _coverage_table([r for r in coverage if r.get("scope") == "public" and _is_core(r)], root),
             "### Supplemental / partial / 非主解析附表\n",
             "rounding_supplemental只作为舍入容差补充；partial不是完整9配置证据。"
             "较高valid accuracy不能抵消覆盖不足；缺失/解析失败可能引入coverage bias。\n",
             _metric_table(supplemental, [("accuracy", "accepted accuracy"),
                                          ("accuracy_selected_lower", "selected accuracy下界"),
                                          ("accuracy_selected_upper", "selected accuracy上界")]),
             _coverage_table([r for r in coverage if r.get("scope") == "public" and not _is_core(r)], root),
             "### 仅PubMedQA的语义F1（若提供）\n",
             _metric_table([r for r in public if r.get("dataset") == "pubmedqa" and
                            _point(r, "semantic_macro_f1") is not None], [("semantic_macro_f1", "semantic macro F1")]),
             "此F1只针对PubMedQA语义类别，不称为其他公开选择题或总体临床能力的F1。\n",
             "## 3. MM：14 task按构念呈现，不混成rank total\n",
             f"本次输入含{len({str(r.get('task')) for r in mm})}个MM任务。任务/condition/解析策略分别展示；"
             "不跨任务或构念合成总体临床能力排序。\n",
             "固定构念：ed_critical为ED/关联住院死亡或首次ICU不晚于ED离开后12h（未要求必须在ED离开后）；"
             "ed_return_72h为已回家离院者72h返本院ED；inp_death为入院24h后仍住院且存活人群的后续院内死亡；"
             "inp_icu_after_24h为前24h未进ICU者后续ICU转入。ed_acuity恢复护士记录ESI，胸片通常晚于分诊；"
             "ed_disposition恢复本次实际最终去向，不是最优处置推荐。\n",
             "### Noul / binary：排序、阈值accuracy与概率误差分别解释\n",
             _metric_table(binary, [("auroc", "AUROC ↑"), ("auprc", "AUPRC ↑"), ("accuracy", "accuracy ↑")]),
             _metric_table(binary, [("binary_brier", "binary Brier ↓"), ("logloss", "logloss ↓"),
                                    ("event_ece_10bins", "event ECE (10 bins) ↓"),
                                    ("top_label_ece_10bins", "top-label ECE (10 bins) ↓"),
                                    ("mean_probability", "mean probability"), ("prevalence", "prevalence")]),
             "AUROC衡量排序，不等同校准；binary Brier=mean((p−y)^2)，是总体概率误差，"
             "并非纯校准指标。event ECE、top-label ECE口径不同，均使用10个等宽箱。"
             "mean probability与prevalence用于查看平均预测概率与事件比例，不据单一Brier或ECE推定总体临床能力。"
             "以下同task/condition的JEV相对模型点估计差只在两指标均可用且每模型仅有一个臂时计算；"
             "它们可能来自不同有效子集，不是配对Δ或因果效应。\n",
             _binary_tradeoffs([r for r in binary if not r.get("partial")]),
             "### ESI / score：分布期望、众数及raw scalar分开\n",
             _metric_table(score, [("mae", "分布期望MAE ↓"), ("rmse", "分布期望RMSE ↓"),
                                   ("modal_accuracy", "众数accuracy ↑"), ("raw_scalar_mae", "raw scalar MAE ↓"),
                                   ("scalar_mean_disagreement_gt005_rate", "scalar/期望差>0.05比例")]),
             "ESI主数值是概率分布期望（不是把众数当连续值）；众数accuracy与raw scalar MAE另列，"
             "不得相互替代。ESI是回顾性标签，不能据此推断前瞻分诊/治疗效益。\n",
             "### ed_disposition / Choice\n",
             _metric_table(choice, [("accuracy", "accepted accuracy ↑"), ("primary_accuracy", "primary accuracy ↑"),
                                    ("multiclass_brier", "multiclass Brier ↓"), ("logloss", "logloss ↓"),
                                    ("selected_label_ece_10bins", "selected-label ECE ↓"),
                                    ("decision_argmax_consistency", "decision/argmax一致率")]),
             "Choice的accepted与primary accuracy按输入分别保留；输出decision与概率argmax的一致性另列。"
             "缺概率不伪造one-hot；多类Brier与binary Brier定义/尺度不同，不作混合排名。\n",
             "### MM臂覆盖\n", _coverage_table([r for r in coverage if r.get("scope") == "mm"], root),
             "### 未具可评分保存投影的臂（若提供）\n",
             _table(["范围", "模型", "条件", "target selected", "保存预测可用", "attempted unique", "valid", "原因"],
                    [[r.get("scope"), r.get("model"), r.get("condition"), _number(r.get("target_selected"), 0),
                      r.get("saved_predictions_available"), _number(r.get("attempted_unique"), 0),
                      _number(r.get("valid"), 0), r.get("reason")] for r in unavailable]),
             "无保存prediction投影仅表示不可评分；attempted/valid未知不写0，也不据此推断模型从未被调用。"
             "Qwen/Claude的已提供partial text、text_report、text_image结果仍分别在附表展示；缺少reading投影不表示其其他条件无结果。\n",
             "## 4. JEV 4 reader与text/report条件\n",
             "### Reader原始/对齐覆盖\n",
             "judgment reachable是下游可达题数，不是病例数；不以selected cases作其比例分母。\n",
             _table(["reader model", "版本", "selected cases", "valid cases", "judgment reachable（题数）", "valid/selected病例", "来源（仅路径）"],
                    [[r.get("model"), r.get("version"), _number(r.get("selected_cases"), 0),
                      _number(r.get("valid_cases"), 0), _number(r.get("judgment_reachable"), 0),
                      _rate(r.get("valid_cases"), r.get("selected_cases")), _source_paths(r.get("source"), root)] for r in readers]),
             "### JEV条件表\n",
             _metric_table([r for r in mm if r.get("model") == "JEV"],
                           [("auroc", "AUROC"), ("binary_brier", "binary Brier"), ("accuracy", "accepted accuracy"),
                            ("mae", "分布期望MAE"), ("modal_accuracy", "众数accuracy"), ("raw_scalar_mae", "raw scalar MAE")]),
             "不同readers改变上游提取、覆盖与输入内容，不能把差异因果归因于JEV自身能力。"
             "本模块不产生same-reader模型contrast；无输入等同性证据的same-reader contrast应由主driver不生成。"
             "已提供的配对行也不构成输入等同性的证明。\n",
             "### JEV条件配对（只展示主driver已生成的contrast）\n", _paired_table(jev_pairs),
             "## 5. VLM text_image / text_report配对差异\n", _paired_table(vlm_pairs),
             "Δ方向严格为left−right：AUROC/accuracy增大与MAE/Brier减小含义不同。"
             "配对只适用于共同有效且指标所需概率可用的样本；共同selected、共同输出valid、metric共同valid及clusters分别见表。"
             "metric共同valid才是该指标配对的实际分母，缺失时不从共同输出valid推定。"
             "不将非配对点估计相减后冠以配对CI，不依据区间跨零判定显著胜负。\n",
             "CXR report派生标签与text_report输入可能共享报告信息，text_report是报告信息条件下的上限/信息充分性参照；"
             "不是前瞻图像诊断获益，也不是独立临床效用证据。\n",
             "### 其他批准的输入contrast\n", _paired_table(other_pairs),
             "## 6. 聚合图\n",
             "图仅使用上述聚合点/CI/覆盖计数；技术英文轴标签避免依赖本地中文字体。"
             "每幅图的无障碍/数值表视图在对应报告表中；SVG/PNG为固定浅色静态导出，无时间或patient ID元数据。\n"]
    if images:
        for caption, path in images:
            url = quote(str(path), safe="/")
            png_url = quote(str(path.with_suffix(".png")), safe="/")
            parts.append(f"![{caption}]({url})\n\n{caption} [PNG]({png_url})\n")
    else:
        parts.append("没有满足聚合图要求的数据，未生成图文件。\n")
    parts.append("主4项binary任务固定为" + ", ".join(primary_tasks)
                 + "；不从14个任务中按表现筛选四项。\n")
    verification = _mapping(result.get("verification"))
    # verification由主driver约定为安全方法/hash/strict checks；不展开diagnostics或任何原始输入。
    parts += ["## 7. 方法/输入hash与验证记录\n",
              "以下verification是主driver提供的安全聚合记录，不是此呈现模块重新核验文件的结果。\n",
              "主driver冻结方法/全部输入hash见 [analysis_config.json]("
              + quote(str(run / "analysis_config.json"), safe="/") + ")；输出hash见 [analysis_manifest.json]("
              + quote(str(run / "analysis_manifest.json"), safe="/") + ")。manifest由driver在报告生成后创建；"
              "此处只提供绝对路径链接，不杜撰文件hash或核验文件存在性。\n",
              "其他聚合产物：" + " · ".join("[" + name + "](" + quote(str(run / name), safe="/") + ")"
                                                for name in ("results.json", "coverage.csv", "metrics.csv", "paired_deltas.csv", "reader_coverage.csv")) + "。\n",
              "```json\n" + json.dumps(dict(verification), ensure_ascii=False, sort_keys=True, indent=2, default=str)
              .replace("`", "\\u0060") + "\n```\n",
              "contrast_templates（输入配置，不代表每项已得到有效配对）：\n",
              "```json\n" + json.dumps(config.get("contrast_templates", []), ensure_ascii=False, sort_keys=True,
                                       indent=2, default=str).replace("`", "\\u0060") + "\n```\n",
              "## 8. 边界、偏倚与未分析项\n",
              "- 均衡/富集抽样改变prevalence和病例难度；AUPRC、Brier、ECE及准确率不可直接外推自然就诊分布。\n"
              "- 公开训练/评测数据可能重叠；未认证模型alias不能证明确切模型版本，公开成绩不是无污染证据。\n"
              "- coverage bias与概率可用性必须同时报告；partial/rounding supplemental不等同完整strict主结果。\n"
              "- ESI回顾性、不同readers输入差异与CXR report派生标签限制因果/前瞻解释。\n"
              "- 本次范围未合入retry91；本模块不启动retry或补齐数据。KEV0状态仅依据主driver聚合验证/未分析项；"
              "未提供时不能推定已完成或存在可分析结果。\n"]
    excluded = result.get("not_analyzed", [])
    if isinstance(excluded, list) and excluded:
        parts.append("主driver未分析边界：\n")
        for item in excluded:
            if isinstance(item, str):
                parts.append("- " + _text(item) + "\n")
            elif isinstance(item, Mapping):
                # 仅展示边界描述，不展开任意包含病例信息的附属字段。
                parts.append("- " + _text(item.get("name", item.get("item", "未分析项")))
                             + "：" + _text(item.get("reason", item.get("status"))) + "\n")
    else:
        parts.append("主driver未提供额外not_analyzed记录；这不表示所有边界均已分析。\n")
    parts.append("\n项目路径：" + _text(root) + "；运行输出路径：" + _text(run)
                 + "。报告文本由主driver落盘，本模块未自动写报告文件。\n")
    return "\n".join(parts)

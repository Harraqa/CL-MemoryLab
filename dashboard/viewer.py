import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.classify import classify
from dashboard.monitor import monitor
from src.evaluation.catalog import LABELS, aggregate, eligible, frame, read_runs

COLORS = {
    "finetuning": "#8f9bae",
    "ewc": "#886abd",
    "replay": "#267c86",
    "der": "#bf764c",
    "proposed": "#244bb5",
    "joint": "#435564",
    "input_replay": "#65773a",
    "replay16": "#7682bb",
    "balanced_replay": "#20735b",
    "dino_centroid": "#256d74",
    "dino_lda": "#234cb5",
    "dino_lda8": "#a0347b",
    "dino_ridge": "#995315",
}


def overview(df, budget):
    transfer = df.model.iloc[0] == "dinov2_s14"
    data = aggregate(eligible(df, budget))
    data["Method"] = data.method.map(LABELS)
    data = data.sort_values("average_accuracy_mean")
    fig = go.Figure(
        go.Bar(
            x=100 * data.average_accuracy_mean,
            y=data.Method,
            orientation="h",
            marker_color=data.method.map(COLORS),
            error_x={
                "type": "data",
                "array": 100 * data.average_accuracy_std,
                "thickness": 1.5,
            },
            hovertemplate="%{y}<br>Final mean accuracy %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis_title="Final average accuracy (%)",
        yaxis_title=None,
        height=250 if transfer else 350,
        margin={"l": 0, "r": 32, "b": 35, "t": 12},
        bargap=0.36,
    )
    if transfer:
        fig.update_xaxes(range=[0, 100])
        st.caption(
            "Each classifier learns from the same images for a given seed. DINOv2 stays frozen. "
            "Final accuracy uses all 10,000 test images with every class available for prediction."
        )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Bars show seed means. Whiskers show one sample standard deviation."
        + (
            " Joint training has access to the full history."
            if "joint" in set(data.method)
            else ""
        )
    )
    cols = {"Method": data.Method, "Seeds": data.seeds}
    for key, name in [
        ("average_accuracy", "Accuracy (%)"),
        ("forgetting", "Forgetting (pp)"),
        ("backward_transfer", "BWT (pp)"),
        ("stability", "Stability (%)"),
        ("plasticity", "Plasticity (%)"),
    ]:
        cols[name] = (100 * data[key + "_mean"]).round(2)
    cols["Peak state (MB)"] = (data.peak_auxiliary_bytes_mean / 1e6).round(3)
    if transfer:
        cols["State updates (ms)"] = (1000 * data.training_seconds_mean).round(1)
    else:
        cols["Train (s)"] = data.training_seconds_mean.round(2)
    st.dataframe(pd.DataFrame(cols), hide_index=True, width="stretch")
    st.download_button(
        "Download comparison CSV",
        data.to_csv(index=False),
        "comparison.csv",
        "text/csv",
    )
    st.caption(
        "Peak state counts classifier statistics retained between stages. "
        "Timings cover updates to those statistics only. Feature extraction and solving the classifier are separate."
        if transfer
        else "Memory covers persistent auxiliary tensor or record contents. Joint training's unrestricted data access is outside the budget."
    )


def transfer_study(runs):
    st.subheader("Learning new classes with a frozen DINOv2 encoder")
    first = runs[0]
    shots = first["config"]["shots"]
    st.write(
        f"Each seed draws {shots} training images per class. The classifier sees each "
        "new group once and keeps statistics for later stages. No past images are replayed."
    )
    st.caption(
        f"The {first['budget_mb']:g} MB budget covers the learned state. "
        f"Frozen encoder parameters use another {first['encoder_bytes'] / 1e6:.2f} MB. "
        "Temporary computation and benchmark caches are separate."
    )
    records = frame(runs)
    summary = aggregate(records).sort_values(["dataset", "method"])
    displayed = pd.DataFrame(
        {
            "Dataset": summary.dataset.str.replace("cifar", "CIFAR-"),
            "Classifier": summary.method.map(LABELS),
            "Seeds": summary.seeds,
            "Final accuracy (%)": (100 * summary.average_accuracy_mean).round(2),
            "SD (pp)": (100 * summary.average_accuracy_std).round(2),
            "Old tasks (%)": (100 * summary.stability_mean).round(2),
            "Newest task (%)": (100 * summary.plasticity_mean).round(2),
            "Forgetting (pp)": (100 * summary.forgetting_mean).round(2),
            "Peak state (MB)": (summary.peak_auxiliary_bytes_mean / 1e6).round(4),
        }
    )
    st.dataframe(displayed, hide_index=True, width="stretch")
    st.caption(
        "SD measures variation across training draws. Forgetting measures how much "
        "accuracy on earlier tasks fell from its previous peak, in percentage points."
    )
    st.download_button(
        "Download transfer study CSV",
        displayed.to_csv(index=False),
        "transfer-study.csv",
        "text/csv",
    )
    st.markdown("#### Accuracy after each stage")
    curves = pd.DataFrame(
        [
            {
                "Dataset": run["config"]["dataset"],
                "Classifier": LABELS[run["method"]],
                "Classes": stage["learned_classes"],
                "Accuracy": stage["average_accuracy"],
            }
            for run in runs
            for stage in run["stages"]
        ]
    )
    datasets = sorted(curves.Dataset.unique())
    for column, dataset in zip(st.columns(len(datasets)), datasets):
        mean = (
            curves[curves.Dataset == dataset]
            .groupby(["Classifier", "Classes"], as_index=False)
            .Accuracy.mean()
        )
        total = int(mean.Classes.max())
        column.markdown(
            f"**{dataset.replace('cifar', 'CIFAR-')}** · {shots * total:,} training images per seed"
        )
        fig = px.line(
            mean,
            x="Classes",
            y="Accuracy",
            color="Classifier",
            markers=True,
            color_discrete_map={LABELS[m]: COLORS[m] for m in summary.method.unique()},
            labels={"Classes": "Classes seen so far", "Accuracy": "Mean accuracy"},
        )
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        fig.update_xaxes(tickvals=sorted(mean.Classes.unique()))
        fig.update_layout(
            margin={"l": 0, "r": 10, "t": 10, "b": 0},
            height=335,
            legend={"orientation": "h", "title_text": "", "y": -0.25},
        )
        column.plotly_chart(fig, width="stretch", key=f"transfer_{dataset}")
        timing = next(run for run in runs if run["config"]["dataset"] == dataset).get(
            "extraction"
        )
        if timing:
            column.caption(
                f"Shared extraction across seeds · {timing['union_train_images']:,} distinct "
                f"training images in {timing['union_train_seconds']:.1f} s and "
                f"{timing['test_images']:,} test images in {timing['test_seconds']:.1f} s."
            )
    st.caption(
        "Each point tests all classes seen by that stage. Later stages add more possible answers."
    )


def resolution_comparison(data):
    st.subheader("CIFAR-10 at 0.5 MB")
    st.caption("Complete test split, three training seeds and three epochs per stage.")
    summary = aggregate(data)
    displayed = pd.DataFrame(
        {
            "Architecture": summary.model,
            "Method": summary.method.map(LABELS),
            "Final accuracy (%)": (100 * summary.average_accuracy_mean).round(2),
            "Old tasks (%)": (100 * summary.stability_mean).round(2),
            "Newest task (%)": (100 * summary.plasticity_mean).round(2),
            "Forgetting (pp)": (100 * summary.forgetting_mean).round(2),
            "Seeds": summary.seeds,
        }
    )
    st.dataframe(
        displayed.sort_values("Final accuracy (%)", ascending=False),
        hide_index=True,
        width="stretch",
    )


def detail(runs, df, budget, directories):
    choices = eligible(df, budget)
    methods = [m for m in LABELS if m in set(choices.method)]
    left, right = st.columns(2)
    default = "dino_lda" if "dino_lda" in methods else "proposed"
    method = left.selectbox(
        "Learning method",
        methods,
        format_func=LABELS.get,
        index=methods.index(default) if default in methods else 0,
    )
    subset = choices[choices.method == method]
    seed = right.selectbox("Training seed", sorted(subset.seed.unique()))
    run_id = subset[subset.seed == seed].iloc[0].run
    run = next(r for r in runs if r["id"] == run_id)
    stages = run["stages"]
    task = st.slider("Completed training stage", 1, len(stages), len(stages))
    s = stages[task - 1]
    cols = st.columns(4)
    cols[0].metric("Average accuracy", f"{s['average_accuracy']:.1%}")
    cols[1].metric("Learned classes", str(s["learned_classes"]))
    cols[2].metric("Replay examples", f"{s['replay_records']:,}")
    cols[3].metric("Auxiliary state", f"{s['auxiliary_bytes'] / 1e6:.3f} MB")
    st.progress(task / len(stages), text=f"Stage {task} of {len(stages)}")
    a, b, c = st.tabs(
        ["Knowledge retention", "Stability & plasticity", "Confusion matrix"]
    )
    with a:
        matrix = pd.DataFrame(
            run["accuracy_matrix"][:task],
            index=range(1, task + 1),
            columns=range(1, task + 1),
        )
        fig = px.imshow(
            100 * matrix,
            labels={
                "x": "Test task",
                "y": "After training stage",
                "color": "Accuracy (%)",
            },
            zmin=0,
            zmax=100,
            color_continuous_scale="Teal",
            text_auto=".1f",
            aspect="auto",
        )
        fig.update_xaxes(dtick=1)
        fig.update_yaxes(dtick=1)
        st.plotly_chart(fig, width="stretch")
    with b:
        curves = pd.DataFrame(stages[:task]).melt(
            id_vars="task",
            value_vars=["stability", "plasticity"],
            var_name="Measure",
            value_name="Fraction",
        )
        fig = px.line(
            curves,
            x="task",
            y="Fraction",
            color="Measure",
            markers=True,
            labels={"task": "After training stage", "Fraction": "Test accuracy"},
        )
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Stability averages earlier tasks. Plasticity measures the newly introduced task. Stage 1 has no earlier task."
        )
    with c:
        names = run["names"][: s["learned_classes"]]
        with np.load(directories[run_id] / (run_id + ".npz")) as stored:
            cm = stored[f"task{task}"]
        rates = cm / cm.sum(1, keepdims=True)
        fig = px.imshow(
            rates,
            x=names,
            y=names,
            labels={"x": "Predicted label", "y": "True label", "color": "Fraction"},
            color_continuous_scale="Blues",
            zmin=0,
            zmax=1,
            aspect="auto",
        )
        fig.update_layout(height=520)
        st.plotly_chart(fig, width="stretch")
        st.download_button(
            "Download confusion counts",
            pd.DataFrame(cm, index=names, columns=names).to_csv(),
            f"{run_id}-stage{task}-confusion.csv",
            "text/csv",
        )


def main():
    st.set_page_config(page_title="CL-MemoryLab", layout="wide")
    st.title("CL-MemoryLab")
    st.write("Continual learning under a fixed memory budget")
    project_root = Path(__file__).resolve().parents[1]
    directory = Path(os.environ.get("CL_RESULTS", str(project_root / "results")))
    runs = []
    directories = {}
    for location in (
        directory,
        directory.parent / "ablation" / "results",
        directory.parent / "epoch_study" / "results",
        directory.parent / "resolution_study" / "results",
        directory.parent / "transfer" / "results",
    ):
        for record in read_runs(location):
            runs.append(record)
            directories[record["id"]] = location
    if not runs:
        monitor(directory)
        st.info("Completed comparisons appear after a run writes its result files.")
        return
    all_runs = frame(runs)
    dataset = st.sidebar.selectbox(
        "Dataset",
        sorted(all_runs.dataset.unique()),
        format_func=lambda d: d.replace("cifar", "CIFAR-"),
    )
    df = all_runs[all_runs.dataset == dataset]
    models = sorted(df.model.unique())
    model = st.sidebar.selectbox(
        "Architecture",
        models,
        index=models.index("dinov2_s14") if "dinov2_s14" in models else 0,
        format_func=lambda m: "DINOv2 ViT-S/14" if m == "dinov2_s14" else m,
    )
    df = df[df.model == model]
    epochs = st.sidebar.selectbox("Epochs per stage", sorted(df.epochs.unique()))
    df = df[df.epochs == epochs]
    available = sorted(df.loc[df.budget_mb > 0, "budget_mb"].unique())
    budget = st.sidebar.selectbox(
        "Memory budget", available or [0.0], format_func=lambda v: f"{v:g} MB"
    )
    st.sidebar.caption("1 MB = 1,000,000 bytes")
    transfer_runs = [run for run in runs if run["config"]["model"] == "dinov2_s14"]
    study_ids = {
        tag
        for tag, folder in directories.items()
        if folder.parent.name == "resolution_study"
    }
    baseline = (
        (all_runs.dataset == "cifar10")
        & (all_runs.model == "cnn")
        & (all_runs.epochs == 3)
        & (all_runs.method == "input_replay")
        & (all_runs.budget_mb == 0.5)
    )
    tabs = [
        "Method comparison",
        "Explore a run",
        "Training monitor",
        "Classify an image",
    ]
    if study_ids:
        tabs.append("Accuracy study")
    if transfer_runs:
        tabs.append("Transfer study")
    tab1, tab2, tab3, tab4, *study_tabs = st.tabs(tabs)
    if study_ids:
        with study_tabs[0]:
            resolution_comparison(all_runs[baseline | all_runs.run.isin(study_ids)])
    if transfer_runs:
        with study_tabs[-1]:
            transfer_study(transfer_runs)
    with tab3:
        monitor(directory)
    with tab1:
        overview(df, budget)
    with tab2:
        detail(runs, df, budget, directories)
    with tab4:
        classes = next(run["names"] for run in runs if run["id"] == df.run.iloc[0])
        classify(df, budget, directories, classes, all_runs)

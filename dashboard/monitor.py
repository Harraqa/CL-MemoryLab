from pathlib import Path
import streamlit as st
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def monitor(directory):
    logs = directory.parent / "experiments"
    pending = sorted(
        p
        for p in logs.glob("*")
        if p.is_dir() and not (directory / (p.name + ".json")).exists()
    )
    if not pending:
        st.caption("No unfinished run logs in this results collection.")
        return
    selected = st.selectbox("Run log", pending, format_func=lambda p: p.name)
    latest(selected)


@st.fragment(run_every=5)
def latest(selected: Path):
    events = EventAccumulator(str(selected)).Reload()
    if "average_accuracy" not in events.Tags()["scalars"]:
        st.info("Waiting for the first evaluated stage.")
        return
    point = events.Scalars("average_accuracy")[-1]
    st.metric("Latest evaluated accuracy", f"{point.value:.2%}")
    classes = events.Scalars("learned_classes")[-1].value
    st.caption(
        f"Last recorded stage {point.step} · {int(classes)} learned classes. Refresh the page to load newly completed runs."
    )

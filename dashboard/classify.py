"""Classify uploaded or official test images with a saved project model."""

import io
from http.client import HTTPException
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from src.datasets.incremental_loader import normal, prepare, resized
from src.evaluation.catalog import LABELS, eligible
from src.models.dino import FILENAME, URL, FrozenEncoder, get_weights
from src.models.incremental_head import logits
from src.models.resnet import make_model, model_input_size


class TransferModel(NamedTuple):
    encoder: FrozenEncoder
    state: dict


@st.cache_resource(max_entries=2)
def load_encoder(directory, size):
    return FrozenEncoder(get_weights(directory), size)


@st.cache_resource(max_entries=8)
def load_checkpoint(path, modified):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    architecture = checkpoint["config"]["model"]
    names = tuple(checkpoint["names"])
    if architecture == "dinov2_s14":
        size = checkpoint["config"]["side"]
        encoder = load_encoder(Path(path).parent.parent / "weights", size)
        return TransferModel(encoder, checkpoint["state"]), names, size
    model = make_model(architecture, len(names))
    model.load_state_dict(checkpoint["state"])
    return model.eval(), names, model_input_size(architecture)


@st.cache_resource(max_entries=2)
def test_images(dataset):
    _, test = prepare(Path(__file__).resolve().parents[1] / "data", dataset)
    return test


def open_image(content):
    with Image.open(io.BytesIO(content)) as source:
        if source.width * source.height > 25_000_000:
            raise ValueError("Choose an image with fewer than 25 million pixels.")
        return ImageOps.exif_transpose(source).convert("RGB")


@torch.inference_mode()
def predict(image, model, names, size):
    transfer = isinstance(model, TransferModel)
    if not transfer and image.width != image.height:
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.array(image, dtype=np.uint8))
    rgb = pixels.permute(2, 0, 1).unsqueeze(0)
    if transfer:
        # Use the same raw RGB input and encoder resize as the training pipeline.
        scores = logits(model.state, model.encoder(rgb))[0]
        view = (model.encoder.resize(rgb) * 255).round().byte()
    else:
        view = resized(rgb, size)
        scores = model(normal(view, "cpu"))[0].softmax(dim=0)
    top = scores.topk(min(3, len(names)))
    preview = Image.fromarray(view[0].permute(1, 2, 0).numpy())
    return [
        (names[i], score) for i, score in zip(top.indices.tolist(), top.values.tolist())
    ], preview


def classify(df, budget, directories, class_names=None, all_runs=None):
    choices = eligible(df, budget).copy()
    paths = {
        tag: directories[tag].parent / "checkpoints" / f"{tag}.pt"
        for tag in choices.run
    }
    choices = choices[choices.run.map(lambda tag: paths[tag].is_file())]
    if choices.empty:
        st.info("No trained checkpoint is available for this selection.")
        return

    left, right = st.columns(2)
    methods = list(dict.fromkeys(choices.method))
    default = "dino_lda" if "dino_lda" in methods else "input_replay"
    method = left.selectbox(
        "Learning method",
        methods,
        format_func=LABELS.get,
        index=methods.index(default) if default in methods else 0,
        key="classify_method",
    )
    matching = choices[choices.method == method]
    seed = right.selectbox(
        "Training seed", sorted(matching.seed.unique()), key="classify_seed"
    )
    run = matching[matching.seed == seed].iloc[0]
    path = paths[run.run]
    transfer = run.model == "dinov2_s14"
    if transfer and not (path.parent.parent / "weights" / FILENAME).is_file():
        st.caption(
            "The first prediction downloads the DINOv2 weights from Meta once "
            "(about 88 MB). Your images are processed on the machine running this app."
        )
    source = st.radio(
        "Image source", ["Upload a photo", "CIFAR test image"], horizontal=True
    )

    actual = None
    if source == "Upload a photo":
        if class_names:
            with st.expander(
                f"Which {len(class_names)} classes can this model predict?"
            ):
                st.write(", ".join(sorted(class_names)))
        uploaded = st.file_uploader(
            "Choose a JPG, PNG or WebP image", type=["jpg", "jpeg", "png", "webp"]
        )
        st.caption(
            "The model always picks from its learned CIFAR classes. An unrelated photo can still receive a high score."
        )
        if uploaded is None:
            return
        if uploaded.size > 20_000_000:
            st.error("Choose an image smaller than 20 MB.")
            return
        try:
            image = open_image(uploaded.getvalue())
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError,
        ):
            st.error(
                "Could not read the file. Choose a valid JPG, PNG or WebP under 25 million pixels."
            )
            return
    else:
        if not st.checkbox("Load the official test images", value=False):
            return
        try:
            test = test_images(run.dataset)
        except (OSError, RuntimeError) as error:
            st.error(f"Could not load the CIFAR test images. {error}")
            return
        index = st.number_input(
            "Test image number", 1, len(test), 1, key=f"classify_index_{run.dataset}"
        )
        image, label = test[index - 1]
        actual = test.classes[label]

    try:
        with st.spinner("Loading model…"):
            model, names, size = load_checkpoint(path, path.stat().st_mtime_ns)
    except (OSError, RuntimeError, ValueError, EOFError, HTTPException) as error:
        st.error(f"Could not load the model. {error}")
        if transfer:
            st.markdown(
                f"[Download the official weights]({URL}) and save the file as "
                f"`transfer/weights/{FILENAME}` in your project folder. Then retry."
            )
        return
    predictions, preview = predict(image, model, names, size)
    left, right = st.columns(2)
    left.image(image, caption="Source image", width=220)
    right.image(
        preview.resize((220, 220), Image.Resampling.NEAREST),
        caption=f"Model input at {size} × {size} pixels, enlarged for display",
        width=220,
    )
    st.metric("Predicted class", predictions[0][0])
    if actual is not None:
        st.write(f"Official test label · **{actual}**")
    score_format = ".5g" if transfer else ".1%"
    st.dataframe(
        pd.DataFrame(
            [(name, format(score, score_format)) for name, score in predictions],
            columns=["Class", "Raw score" if transfer else "Model score"],
        ),
        hide_index=True,
    )
    st.caption(
        "Higher scores rank first. The scale depends on the selected classifier. "
        "These scores do not estimate the chance that the answer is correct."
    )

    if (
        transfer
        and all_runs is not None
        and st.checkbox("Compare this image across models")
    ):
        compare_image(image, actual, model.encoder, run, all_runs, directories)


@torch.inference_mode()
def compare_image(image, actual, encoder, run, records, directories):
    """One encoder pass for all transfer heads and a separate earlier CNN prediction."""
    same = records[
        (records.dataset == run.dataset)
        & (records.seed == run.seed)
        & (records.budget_mb == run.budget_mb)
    ]
    paths = {
        tag: directories[tag].parent / "checkpoints" / f"{tag}.pt" for tag in same.run
    }
    available = same[same.run.map(lambda tag: paths[tag].is_file()).astype(bool)]
    cnn = available[(available.model == "cnn") & (available.epochs == 3)]
    prior = "balanced_replay" if run.dataset == "cifar10" else "input_replay"
    if prior not in set(cnn.method):
        prior = "proposed"
    original = cnn[cnn.method == prior]
    matched = pd.concat([available[available.model == "dinov2_s14"], original])
    pixels = torch.from_numpy(np.array(image, dtype=np.uint8))
    features = encoder(pixels.permute(2, 0, 1).unsqueeze(0))
    table = []
    for item in matched.itertuples():
        path = paths[item.run]
        model, names, size = load_checkpoint(path, path.stat().st_mtime_ns)
        if isinstance(model, TransferModel):
            guess = names[int(logits(model.state, features)[0].argmax())]
            label = "DINOv2"
        else:
            result, _ = predict(image, model, names, size)
            guess = result[0][0]
            label = "Original CNN"
        row = {
            "Encoder": label,
            "Classifier": LABELS[item.method],
            "Prediction": guess,
            "Input": f"{size} × {size}",
            "State (bytes)": f"{item.peak_auxiliary_bytes:,}",
        }
        if actual is not None:
            row["Matches label"] = "Yes" if guess == actual else "No"
        table.append(row)
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption(
        "The table shows predictions for the selected image. See Method comparison for test-set accuracy."
        if original.empty
        else "The CNN and DINOv2 experiments used different training data and image resolutions. "
        "See Method comparison for test-set accuracy."
    )

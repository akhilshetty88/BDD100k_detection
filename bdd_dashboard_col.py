import json
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px


# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(layout="wide", page_title="BDD100K Dataset Dashboard")

st.title("BDD100K Dataset Analysis Dashboard")


# -------------------------------
# Parser
# -------------------------------
class BDDDetectionParser:

    def __init__(self, image_dir, label_dir):

        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)

        self.data = []

    def parse(self):

        json_files = list(self.label_dir.glob("*.json"))

        for jf in json_files:

            with open(jf, "r") as f:
                item = json.load(f)

            image_name = item["name"]

            img_attr = item.get("attributes", {})
            weather = img_attr.get("weather")
            scene = img_attr.get("scene")
            timeofday = img_attr.get("timeofday")

            frames = item.get("frames", [])

            for frame in frames:

                objects = frame.get("objects", [])

                for obj in objects:

                    if "box2d" not in obj:
                        continue

                    box = obj["box2d"]

                    entry = {
                        "image": image_name,
                        "class": obj["category"],
                        "x1": box["x1"],
                        "y1": box["y1"],
                        "x2": box["x2"],
                        "y2": box["y2"],
                        "weather": weather,
                        "scene": scene,
                        "timeofday": timeofday,
                        "occluded": obj.get("attributes", {}).get("occluded"),
                        "truncated": obj.get("attributes", {}).get("truncated")
                    }

                    self.data.append(entry)

        return pd.DataFrame(self.data)


# -------------------------------
# Load Dataset
# -------------------------------

parser = BDDDetectionParser(
    image_dir=Path(r"D:\Bosch\bdd100k_images_100k\100k\train_subsample"),
    label_dir=Path(r"D:\Bosch\bdd100k_labels_100k\100k\val")
)

df = parser.parse()

# Bounding box metrics
df["width"] = df["x2"] - df["x1"]
df["height"] = df["y2"] - df["y1"]
df["area"] = df["width"] * df["height"]


# -------------------------------
# Dataset Summary
# -------------------------------

st.header("Dataset Summary")

col1, col2, col3 = st.columns(3)

col1.metric("Total Objects", len(df))
col2.metric("Total Images", df["image"].nunique())
col3.metric("Total Classes", df["class"].nunique())


# -------------------------------
# Row 1
# Class Distribution | Weather
# -------------------------------

col1, col2 = st.columns(2)

with col1:

    st.subheader("Class Distribution")

    class_counts = df["class"].value_counts().reset_index()
    class_counts.columns = ["class", "count"]

    fig = px.bar(
        class_counts,
        x="class",
        y="count",
        title="Object Class Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:

    st.subheader("Weather Distribution")

    weather_counts = df["weather"].value_counts().reset_index()
    weather_counts.columns = ["weather", "count"]

    fig = px.pie(
        weather_counts,
        names="weather",
        values="count",
        title="Weather Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)


# -------------------------------
# Row 2
# Scene | Time of Day
# -------------------------------

col1, col2 = st.columns(2)

with col1:

    st.subheader("Scene Distribution")

    scene_counts = df["scene"].value_counts().reset_index()
    scene_counts.columns = ["scene", "count"]

    fig = px.bar(
        scene_counts,
        x="scene",
        y="count",
        title="Scene Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:

    st.subheader("Time of Day Distribution")

    time_counts = df["timeofday"].value_counts().reset_index()
    time_counts.columns = ["timeofday", "count"]

    fig = px.pie(
        time_counts,
        names="timeofday",
        values="count",
        title="Time of Day"
    )

    st.plotly_chart(fig, use_container_width=True)


# -------------------------------
# Row 3
# Bounding Box | Occlusion
# -------------------------------

col1, col2 = st.columns(2)

with col1:

    st.subheader("Bounding Box Area Distribution")

    fig = px.histogram(
        df,
        x="area",
        nbins=50,
        title="Bounding Box Area Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:

    st.subheader("Occlusion Rate per Class")

    occlusion_stats = df.groupby("class")["occluded"].mean().reset_index()

    fig = px.bar(
        occlusion_stats,
        x="class",
        y="occluded",
        title="Occlusion Rate per Class"
    )

    st.plotly_chart(fig, use_container_width=True)


# -------------------------------
# Rare Classes
# -------------------------------

st.header("Rare Classes (<8000 samples)")

class_counts = df["class"].value_counts()
rare_classes = class_counts[class_counts < 8000]

st.write(rare_classes)

rare_samples = df[df["class"].isin(rare_classes.index)]

st.dataframe(rare_samples.head(50))
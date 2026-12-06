import json
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# 1. PROJECT PATHS
# ============================================================

Parent_Dir = Path(__file__).resolve().parent.parent

Results_Dir = (
    Parent_Dir / "question_evaluator" / "results"
)

Verified_Results_File = (
    Results_Dir / "verified_results.jsonl"
)


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(

    page_title="Visual Task Factory",

    page_icon="📊",

    layout="wide",

    initial_sidebar_state="expanded"

)


# ============================================================
# 3. CUSTOM PAGE TITLE
# ============================================================

st.title("Visual Task Factory")

st.subheader("AI Model Evaluation Dashboard")

st.markdown(
    """
    Compare vision-language models across different
    visual reasoning tasks and datasets.
    """
)

st.divider()


# ============================================================
# 4. LOAD VERIFIED RESULTS
# ============================================================

@st.cache_data
def load_results(file_path):

    records = []

    if not file_path.exists():

        return pd.DataFrame()

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if line.strip():

                try:

                    records.append(
                        json.loads(line)
                    )

                except json.JSONDecodeError:

                    continue

    return pd.DataFrame(records)


df = load_results(
    Verified_Results_File
)


# ============================================================
# 5. CHECK DATA AVAILABILITY
# ============================================================

if df.empty:

    st.warning(
        "No verified results found. "
        "Run Module 4 and Module 5 first."
    )

    st.stop()


required_columns = [
    "model_name",
    "dataset",
    "question_type",
    "verification_status",
    "score"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        f"Missing required columns: {missing_columns}"
    )

    st.stop()


# ============================================================
# 6. DATA PREPROCESSING
# ============================================================

df["response_time"] = pd.to_numeric(
    df.get(
        "response_time",
        pd.Series(index=df.index, dtype="float64")
    ),
    errors="coerce"
)

df["score"] = pd.to_numeric(
    df["score"],
    errors="coerce"
)

# Only successful comparisons count toward accuracy.

evaluated_df = df[
    df["verification_status"].isin([
        "correct",
        "incorrect"
    ])
].copy()

if evaluated_df.empty:

    st.warning(
        "There are no successfully evaluated answers yet."
    )

    st.stop()


# ============================================================
# 7. SIDEBAR FILTERS
# ============================================================

st.sidebar.header("Dashboard Filters")

all_models = sorted(
    evaluated_df["model_name"].dropna().unique()
)

all_datasets = sorted(
    evaluated_df["dataset"].dropna().unique()
)

all_question_types = sorted(
    evaluated_df["question_type"].dropna().unique()
)


selected_models = st.sidebar.multiselect(

    "Select Models",

    options=all_models,

    default=all_models

)


selected_datasets = st.sidebar.multiselect(

    "Select Datasets",

    options=all_datasets,

    default=all_datasets

)


selected_question_types = st.sidebar.multiselect(

    "Select Question Types",

    options=all_question_types,

    default=all_question_types

)


filtered_df = evaluated_df[

    evaluated_df["model_name"].isin(selected_models)

    & evaluated_df["dataset"].isin(selected_datasets)

    & evaluated_df["question_type"].isin(
        selected_question_types
    )

].copy()


if filtered_df.empty:

    st.warning(
        "No records match the selected filters."
    )

    st.stop()


# ============================================================
# 8. OVERALL PERFORMANCE
# ============================================================

st.header("Overall Performance")


total_evaluated = len(filtered_df)

total_correct = int(
    (filtered_df["score"] == 1).sum()
)

total_incorrect = int(
    (filtered_df["score"] == 0).sum()
)

overall_accuracy = (
    total_correct / total_evaluated
) * 100


col1, col2, col3, col4 = st.columns(4)


col1.metric(

    "Total Evaluated",

    f"{total_evaluated:,}"

)


col2.metric(

    "Correct Answers",

    f"{total_correct:,}"

)


col3.metric(

    "Incorrect Answers",

    f"{total_incorrect:,}"

)


col4.metric(

    "Overall Accuracy",

    f"{overall_accuracy:.2f}%"

)


st.divider()


# ============================================================
# 9. MODEL-WISE ACCURACY
# ============================================================

st.header("Model Comparison")


model_summary = (

    filtered_df

    .groupby("model_name")

    .agg(

        total_questions=("score", "count"),

        correct=("score", "sum")

    )

    .reset_index()

)


model_summary["incorrect"] = (

    model_summary["total_questions"]

    - model_summary["correct"]

)


model_summary["accuracy"] = (

    model_summary["correct"]

    / model_summary["total_questions"]

) * 100


fig_model = px.bar(

    model_summary,

    x="model_name",

    y="accuracy",

    color="model_name",

    text="accuracy",

    title="Accuracy Comparison Across Models",

    labels={

        "model_name": "AI Model",

        "accuracy": "Accuracy (%)"

    }

)


fig_model.update_traces(

    texttemplate="%{text:.2f}%",

    textposition="outside"

)


fig_model.update_layout(

    yaxis_range=[0, 105],

    showlegend=False

)


st.plotly_chart(

    fig_model,

    use_container_width=True

)


st.dataframe(

    model_summary,

    use_container_width=True,

    hide_index=True

)


st.divider()


# ============================================================
# 10. DATASET-WISE PERFORMANCE
# ============================================================

st.header("Dataset Performance")


dataset_summary = (

    filtered_df

    .groupby("dataset")

    .agg(

        total_questions=("score", "count"),

        correct=("score", "sum")

    )

    .reset_index()

)


dataset_summary["accuracy"] = (

    dataset_summary["correct"]

    / dataset_summary["total_questions"]

) * 100


fig_dataset = px.bar(

    dataset_summary,

    x="dataset",

    y="accuracy",

    color="dataset",

    text="accuracy",

    title="Accuracy Across Visual Reasoning Datasets",

    labels={

        "dataset": "Dataset",

        "accuracy": "Accuracy (%)"

    }

)


fig_dataset.update_traces(

    texttemplate="%{text:.2f}%",

    textposition="outside"

)


fig_dataset.update_layout(

    yaxis_range=[0, 105],

    showlegend=False

)


st.plotly_chart(

    fig_dataset,

    use_container_width=True

)


st.divider()


# ============================================================
# 11. MODEL VS DATASET HEATMAP
# ============================================================

st.header("Model vs Dataset Performance")


heatmap_data = filtered_df.pivot_table(

    index="model_name",

    columns="dataset",

    values="score",

    aggfunc="mean"

) * 100


fig_heatmap = px.imshow(

    heatmap_data,

    text_auto=".2f",

    aspect="auto",

    color_continuous_scale="RdYlGn",

    range_color=[0, 100],

    labels={

        "x": "Dataset",

        "y": "Model",

        "color": "Accuracy (%)"

    },

    title="Model Accuracy Heatmap"

)


st.plotly_chart(

    fig_heatmap,

    use_container_width=True

)


st.divider()


# ============================================================
# 12. QUESTION-TYPE PERFORMANCE
# ============================================================

st.header("Question Type Analysis")


question_summary = (

    filtered_df

    .groupby("question_type")

    .agg(

        total_questions=("score", "count"),

        correct=("score", "sum")

    )

    .reset_index()

)


question_summary["accuracy"] = (

    question_summary["correct"]

    / question_summary["total_questions"]

) * 100


fig_question = px.bar(

    question_summary,

    x="question_type",

    y="accuracy",

    color="question_type",

    text="accuracy",

    title="Accuracy by Question Type",

    labels={

        "question_type": "Question Type",

        "accuracy": "Accuracy (%)"

    }

)


fig_question.update_traces(

    texttemplate="%{text:.2f}%",

    textposition="outside"

)


fig_question.update_layout(

    yaxis_range=[0, 105],

    showlegend=False

)


st.plotly_chart(

    fig_question,

    use_container_width=True

)


st.divider()


# ============================================================
# 13. RESPONSE TIME ANALYSIS
# ============================================================

st.header("Model Response Time Analysis")


time_df = filtered_df.dropna(
    subset=["response_time"]
)


if not time_df.empty:

    fig_time = px.box(

        time_df,

        x="model_name",

        y="response_time",

        color="model_name",

        points="all",

        title="Response Time Distribution",

        labels={

            "model_name": "AI Model",

            "response_time": "Response Time (seconds)"

        }

    )

    st.plotly_chart(

        fig_time,

        use_container_width=True

    )


    average_time = (

        time_df

        .groupby("model_name")

        ["response_time"]

        .mean()

        .reset_index()

    )

    average_time.columns = [

        "model_name",

        "average_response_time"

    ]

    st.subheader("Average Response Time")

    st.dataframe(

        average_time,

        use_container_width=True,

        hide_index=True

    )

else:

    st.info(
        "Response-time information is not available."
    )


st.divider()


# ============================================================
# 14. CORRECT VS INCORRECT DISTRIBUTION
# ============================================================

st.header("Answer Distribution")


distribution = (

    filtered_df

    .groupby(

        ["model_name", "verification_status"]

    )

    .size()

    .reset_index(name="count")

)


fig_distribution = px.bar(

    distribution,

    x="model_name",

    y="count",

    color="verification_status",

    barmode="group",

    title="Correct vs Incorrect Answers",

    labels={

        "model_name": "AI Model",

        "count": "Number of Questions",

        "verification_status": "Result"

    }

)


st.plotly_chart(

    fig_distribution,

    use_container_width=True

)


st.divider()


# ============================================================
# 15. INCORRECT ANSWER ANALYSIS
# ============================================================

st.header("Incorrect Answer Analysis")


incorrect_df = filtered_df[

    filtered_df["verification_status"] == "incorrect"

].copy()


st.metric(

    "Total Incorrect Answers",

    len(incorrect_df)

)


if not incorrect_df.empty:

    display_columns = [

        "dataset",

        "image_id",

        "question_id",

        "question",

        "question_type",

        "model_name",

        "expected_answer",

        "model_answer"

    ]

    display_columns = [

        column for column in display_columns

        if column in incorrect_df.columns

    ]


    st.dataframe(

        incorrect_df[display_columns],

        use_container_width=True,

        hide_index=True

    )

else:

    st.success(
        "No incorrect answers in the selected filters."
    )


st.divider()


# ============================================================
# 16. COMPLETE RESULTS TABLE
# ============================================================

st.header("Complete Evaluation Records")


st.dataframe(

    filtered_df,

    use_container_width=True,

    hide_index=True

)


# ============================================================
# 17. DOWNLOAD REPORTS
# ============================================================

st.header("Download Evaluation Reports")


csv_data = filtered_df.to_csv(
    index=False
).encode("utf-8")


st.download_button(

    label="Download Filtered Results (CSV)",

    data=csv_data,

    file_name="visual_task_factory_results.csv",

    mime="text/csv"

)


json_data = filtered_df.to_json(

    orient="records",

    indent=4

)


st.download_button(

    label="Download Filtered Results (JSON)",

    data=json_data,

    file_name="visual_task_factory_results.json",

    mime="application/json"

)


# ============================================================
# 18. FOOTER
# ============================================================

st.divider()


st.caption(

    "Visual Task Factory | AI Vision Model Evaluation"

)

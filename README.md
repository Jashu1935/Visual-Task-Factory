# Visual Task Factory

**Visual Task Factory** is a Python-based prototype for generating
visual reasoning datasets and evaluating vision-language models (VLMs)
on questions about charts, geometric shapes, and spatial arrangements.

The project follows an end-to-end workflow:

1.  Generate synthetic visual samples.
2.  Save structured ground-truth metadata for each image.
3.  Generate question--answer pairs from that metadata.
4.  Submit images and questions to vision-language models.
5.  Verify model responses against the ground truth.
6.  Explore evaluation results through a Streamlit dashboard.

## Project objectives

-   Create controlled visual reasoning datasets with known answers.
-   Evaluate different vision-language models on the same task families.
-   Measure answer accuracy and inspect errors by dataset and question
    type.
-   Provide a reusable foundation for further model experimentation.

## Supported visual reasoning modules

  -----------------------------------------------------------------------
  Module                              Example capabilities
  ----------------------------------- -----------------------------------
  Bar Chart Reasoning                 Retrieve values, identify
                                      maximum/minimum, compare
                                      categories, calculate differences,
                                      and rank values

  Geometric Shape Reasoning           Count shapes and colours and
                                      interpret visual compositions

  Spatial Reasoning                   Identify object positions and
                                      reason about relative spatial
                                      relationships

  Line Chart Reasoning                Read plotted values, identify
                                      extrema, compare points, and
                                      interpret changes or trends

  Pie Chart Reasoning                 Retrieve values and percentages,
                                      compare slices, rank categories,
                                      and calculate contributions
  -----------------------------------------------------------------------

Each module maintains its own `images`, `metadata`, and `questions`
directories.

## Technology stack

-   **Language:** Python 3.12
-   **Image generation:** Matplotlib
-   **Data formats:** JSON, JSONL, CSV
-   **Local model runtime:** Ollama
-   **Vision-language models:** Qwen2.5-VL, Granite Vision, MiniCPM-V,
    and LLaVA
-   **API integrations:** OpenAI API and Google Gemini API
-   **Evaluation and data handling:** Python, Pandas
-   **Dashboard:** Streamlit and Plotly
-   **Development tools:** Visual Studio Code, Git, and GitHub

## Repository structure

The following is a representative layout of the project. Individual
generator filenames may differ depending on the current implementation.

``` text
Visual-Task-Factory/
│
├── dashboard/
│   └── dashboard.py
├── dataset/
│   ├── bar_charts/
│   │   ├── images/
│   │   ├── metadata/
│   │   └── questions/
│   ├── shapes/
│   │   ├── images/
│   │   ├── metadata/
│   │   └── questions/
│   ├── spatial/
│   │   ├── images/
│   │   ├── metadata/
│   │   └── questions/
│   ├── line_charts/
│   │   ├── images/
│   │   ├── metadata/
│   │   └── questions/
│   └── pie_charts/
│       ├── images/
│       ├── metadata/
│       └── questions/
│
├── generators/
│   ├── chart_generator.py
│   ├── line_chart_generator.py
│   ├── pie_chart_generator.py
│   ├── shape_generator.py
│   └── spatial_generator.py
│
├── models/
│   └── responses/
│       └── model_responses.jsonl
│
├── question_evaluator/
│   ├── evaluator.py
│   └── results/
│       ├── verified_results.jsonl
│       ├── evaluation_summary.json
│       ├── model_accuracy.csv
│       └── missing_ground_truth.jsonl
│
├── question_generator/
│   ├── chart_question_generator.py
│   ├── line_question_generator.py
│   ├── pie_question_generator.py
│   ├── shape_question_generator.py
│   └── spatial_question_generator.py
│
├── requirements.txt
└── README.md
```

> This layout documents the main project components and known output
> paths. Keep your actual generator and inference script filenames as
> they are in your repository.

## Installation

### 1. Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Visual-Task-Factory
```

If you already have the project locally, open its root directory in your
terminal.

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

``` powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

``` bat
py -3.12 -m venv .venv
.venv\Scripts\activate
```

### 3. Install Python dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The project requirements include the libraries used for image
generation, model integration, evaluation, and the dashboard. If your
local `requirements.txt` differs, use that file as the source of truth.

## Model setup

### Local models with Ollama

Install the Ollama application for your operating system, start the
Ollama service, and pull the models you intend to evaluate.

Examples:

``` bash
ollama pull qwen2.5vl:3b
ollama pull granite3.2-vision:2b
ollama pull minicpm-v
ollama pull llava:7b
```

Model names and availability can vary by Ollama version. Pull only the
models you plan to run; model downloads may require substantial disk
space.

The Python project uses the `ollama` package to communicate with the
local Ollama runtime. Installing the Python package alone does not
install the Ollama application or model weights.

### API-based models

For OpenAI and Google Gemini integrations:

1.  Create API credentials with the relevant provider.
2.  Store the credentials in environment variables or a local `.env`
    file.
3.  Ensure `.env` is excluded from version control.
4.  Never commit API keys to GitHub.

Use the environment variable names expected by your own inference
scripts.

## Running the project

Run the scripts from the repository root so that relative paths resolve
correctly.

### 1. Generate datasets

Run the image-generation and question-generation scripts for each of the
five modules. Each module should produce:

-   Image files in its `images/` directory.
-   Ground-truth JSON files in its `metadata/` directory.
-   Question--answer JSON files in its `questions/` directory.

Check that every generated question refers to the correct image and that
its expected answer agrees with the metadata.

### 2. Run model inference

Run the project's model-inference script to submit image/question pairs
to the configured VLMs. Store the returned answers and associated
metadata in:

``` text
models/responses/model_responses.jsonl
```

Each response record should preserve enough information to identify the
model, image, question, answer, and (where available) response time.

### 3. Verify model responses

From the project root, run:

``` bash
python evaluator/verifier.py
```

The verifier compares model responses with the corresponding
ground-truth answers and writes evaluation artifacts to
`evaluator/results/`.

### 4. Launch the evaluation dashboard

``` bash
streamlit run module_6/dashboard.py
```

The dashboard is designed to present overall performance, model-wise
comparisons, dataset-wise and question-type accuracy, response-time
information, and error analysis. It depends on the verified results
generated by the evaluator.

## Evaluation outputs

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `verified_results.jsonl`            Per-question verification records

  `evaluation_summary.json`           Aggregated evaluation summary

  `model_accuracy.csv`                Accuracy information in tabular
                                      form

  `missing_ground_truth.jsonl`        Records for which the verifier
                                      could not locate matching ground
                                      truth
  -----------------------------------------------------------------------

Treat evaluation results as provisional until the dataset mappings,
answer-comparison logic, and output records have been checked. Re-run
the verifier after any correction to the comparison logic.

## Recommended validation checks

Before reporting model performance:

-   Confirm that each image has a corresponding metadata file and
    question set.
-   Check that question IDs and image IDs match across generation and
    inference outputs.
-   Inspect missing-ground-truth records.
-   Review numeric tolerances, percentage rounding, category matching,
    boolean answers, and ranking comparisons.
-   Check a sample of records manually against the source images and
    metadata.
-   Use consistent evaluation settings when comparing models.
-   Test on unseen images and avoid overlap between training and test
    data if model training or fine-tuning is introduced.

## Current prototype status

The five visual task modules have been implemented, with image
generation, metadata generation, and question generation. The project
also includes model-inference integration, an automated
answer-verification component, and a Streamlit evaluation dashboard.

The next development priorities are to audit the complete dataset,
ensure reproducible evaluation, establish baselines, inspect model
failure cases, improve generalization, and complete end-to-end testing.

## Notes and limitations

-   This repository describes a prototype and evaluation workflow; it
    does not imply that every model has been fine-tuned.
-   Model outputs can vary with prompts, model versions, runtime
    settings, and hardware.
-   Accuracy alone does not capture all aspects of visual reasoning.
    Error analysis and manual validation remain important.
-   Local VLM execution can require significant memory, storage, and
    compute resources.

## Contributing

Contributions and improvements are welcome. Before submitting changes,
test the affected dataset generator, inference component, or evaluator
and document any changes to file formats or expected fields.

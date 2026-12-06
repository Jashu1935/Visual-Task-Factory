import os
import json
import time
import base64
import mimetypes

from pathlib import Path
from dotenv import load_dotenv

import ollama
from openai import OpenAI
from google import genai
from google.genai import types


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = PROJECT_ROOT / "dataset"

MODULE_FOLDER = Path(__file__).resolve().parent

RESULTS_FOLDER = MODULE_FOLDER / "results"

RESULTS_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = RESULTS_FOLDER / "model_responses.jsonl"


# =========================================================
# 2. DATASET FOLDER CONFIGURATION
# =========================================================

# Change the folder names here if your actual names differ.

DATASET_FOLDERS = {

    "bar_charts": "bar_charts",

    "shapes": "shapes",

    "spatial": "spatial",

    "line_charts": "line_charts",

    "pie_charts": "pie_charts"

}


# =========================================================
# 3. MODEL CONFIGURATION
# =========================================================

# Ollama models

OPEN_SOURCE_MODELS = {

    "Qwen2.5-VL": "qwen2.5vl:3b",

    "Granite-Vision": "granite3.2-vision:2b",

    "MiniCPM-V": "minicpm-v",

    "LLaVA": "llava:7b"

}


# Commercial API models

GPT_MODEL = "gpt-5.5"

GEMINI_MODEL = "gemini-3.8-flash"


# Enable or disable individual models.

ENABLE_OPEN_SOURCE = True

ENABLE_GPT = True

ENABLE_GEMINI = True


# =========================================================
# 4. EVALUATION CONFIGURATION
# =========================================================

# Start with only 2 questions per dataset.
# Set to None to evaluate every question.

MAX_QUESTIONS_PER_DATASET = 2


# Temperature = 0 for more consistent responses.

TEMPERATURE = 0


# Supported image formats

IMAGE_EXTENSIONS = [

    ".png",

    ".jpg",

    ".jpeg",

    ".webp"

]


# =========================================================
# 5. LOAD API KEYS
# =========================================================

load_dotenv(MODULE_FOLDER / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


# Initialize clients only when enabled and configured.

openai_client = None

gemini_client = None


if ENABLE_GPT and OPENAI_API_KEY:

    openai_client = OpenAI(
        api_key=OPENAI_API_KEY
    )


if ENABLE_GEMINI and GEMINI_API_KEY:

    gemini_client = genai.Client(
        api_key=GEMINI_API_KEY
    )


# =========================================================
# 6. MODEL REGISTRY
# =========================================================

def get_enabled_models():

    models = {}

    if ENABLE_OPEN_SOURCE:

        for name, model_id in OPEN_SOURCE_MODELS.items():

            models[name] = {

                "provider": "ollama",

                "model_id": model_id

            }

    if ENABLE_GPT and openai_client is not None:

        models["GPT"] = {

            "provider": "openai",

            "model_id": GPT_MODEL

        }

    if ENABLE_GEMINI and gemini_client is not None:

        models["Gemini"] = {

            "provider": "gemini",

            "model_id": GEMINI_MODEL

        }

    return models


# =========================================================
# 7. JSON QUESTION EXTRACTION
# =========================================================

def get_field(data, possible_names):

    if not isinstance(data, dict):

        return None

    for name in possible_names:

        if name in data:

            return data[name]

    return None


QUESTION_KEYS = [

    "question",

    "Question",

    "question_text",

    "Question Text"

]


QUESTION_ID_KEYS = [

    "question_id",

    "Question ID",

    "questionId"

]


IMAGE_ID_KEYS = [

    "image_id",

    "Image ID",

    "imageId"

]


def extract_questions(data, inherited_image_id=None):

    """
    Extract questions from JSON.

    Supports:
    1. A list of question dictionaries.
    2. A dictionary containing a questions list.
    3. A dictionary containing one question.
    4. An object with a parent-level image ID.
    """

    if isinstance(data, list):

        for item in data:

            yield from extract_questions(
                item,
                inherited_image_id
            )

    elif isinstance(data, dict):

        image_id = (

            get_field(data, IMAGE_ID_KEYS)

            or inherited_image_id

        )

        question_text = get_field(
            data,
            QUESTION_KEYS
        )

        if question_text is not None:

            yield {

                "image_id": image_id,

                "question_id": get_field(
                    data,
                    QUESTION_ID_KEYS
                ),

                "question": str(question_text)

            }

        else:

            for key in [

                "questions",

                "Questions",

                "question_list",

                "qa_pairs"

            ]:

                if key in data:

                    yield from extract_questions(

                        data[key],

                        image_id

                    )

                    break


# =========================================================
# 8. FIND IMAGE
# =========================================================

def find_image(image_folder, image_id, question_file):

    """
    Find image using image ID.

    If image ID is unavailable,
    use the question JSON filename.
    """

    possible_names = []

    if image_id:

        possible_names.append(
            Path(str(image_id)).stem
        )

    possible_names.append(
        question_file.stem
    )

    for name in possible_names:

        for extension in IMAGE_EXTENSIONS:

            image_path = (

                image_folder /

                (name + extension)

            )

            if image_path.exists():

                return image_path

    return None


# =========================================================
# 9. DATASET LOADER
# =========================================================

def load_dataset(dataset_type):

    folder_name = DATASET_FOLDERS[dataset_type]

    dataset_folder = DATASET_ROOT / folder_name

    image_folder = dataset_folder / "images"

    question_folder = dataset_folder / "questions"

    if not image_folder.exists():

        print(
            "Image folder not found:",
            image_folder
        )

        return []

    if not question_folder.exists():

        print(
            "Question folder not found:",
            question_folder
        )

        return []

    records = []

    question_files = sorted(
        question_folder.glob("*.json")
    )

    for question_file in question_files:

        try:

            with open(
                question_file,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

        except Exception as error:

            print(
                "JSON reading error:",
                question_file.name,
                error
            )

            continue

        questions = list(
            extract_questions(data)
        )

        for index, question_data in enumerate(
            questions,
            start=1
        ):

            image_id = (

                question_data["image_id"]

                or question_file.stem

            )

            image_path = find_image(

                image_folder,

                image_id,

                question_file

            )

            if image_path is None:

                print(
                    "Image not found:",
                    image_id
                )

                continue

            question_id = (

                question_data["question_id"]

                or f"{question_file.stem}_Q{index:03d}"

            )

            records.append({

                "dataset_type": dataset_type,

                "image_id": str(image_id),

                "question_id": str(question_id),

                "image_path": str(image_path),

                "question": question_data["question"]

            })

    print(
        f"{dataset_type}: {len(records)} questions loaded"
    )

    return records


# =========================================================
# 10. COMMON PROMPT
# =========================================================

def create_prompt(question):

    prompt = f"""
You are participating in a visual reasoning benchmark.

Carefully inspect the given image and answer the
question using only information visible in the image.

Question:

{question}

Instructions:

1. Analyze the visual information carefully.
2. Do not assume missing information.
3. Give a concise and direct answer.
4. If the answer cannot be determined, state that clearly.
5. Do not invent values or relationships.

Return only your answer.
"""

    return prompt


# =========================================================
# 11. OPEN SOURCE MODEL EVALUATION
# =========================================================

def evaluate_ollama(model_id, image_path, prompt):

    response = ollama.chat(

        model=model_id,

        messages=[

            {

                "role": "user",

                "content": prompt,

                "images": [str(image_path)]

            }

        ],

        options={

            "temperature": TEMPERATURE

        }

    )

    answer = response.message.content

    usage = {

        "input_tokens": getattr(
            response,
            "prompt_eval_count",
            None
        ),

        "output_tokens": getattr(
            response,
            "eval_count",
            None
        )

    }

    return answer, usage


# =========================================================
# 12. OPENAI GPT EVALUATION
# =========================================================

def evaluate_gpt(image_path, prompt):

    # Read image bytes.

    with open(image_path, "rb") as file:

        image_bytes = file.read()

    # Convert image into Base64.

    encoded_image = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    mime_type, _ = mimetypes.guess_type(
        str(image_path)
    )

    if mime_type is None:

        mime_type = "image/png"

    image_data = (
        f"data:{mime_type};base64,{encoded_image}"
    )

    response = openai_client.responses.create(

        model=GPT_MODEL,

        input=[

            {

                "role": "user",

                "content": [

                    {

                        "type": "input_text",

                        "text": prompt

                    },

                    {

                        "type": "input_image",

                        "image_url": image_data

                    }

                ]

            }

        ]

    )

    answer = response.output_text

    usage = {

        "input_tokens": None,

        "output_tokens": None

    }

    if response.usage:

        usage["input_tokens"] = (
            response.usage.input_tokens
        )

        usage["output_tokens"] = (
            response.usage.output_tokens
        )

    return answer, usage


# =========================================================
# 13. GOOGLE GEMINI EVALUATION
# =========================================================

def evaluate_gemini(image_path, prompt):

    mime_type, _ = mimetypes.guess_type(
        str(image_path)
    )

    if mime_type is None:

        mime_type = "image/png"

    with open(image_path, "rb") as file:

        image_bytes = file.read()

    image_part = types.Part.from_bytes(

        data=image_bytes,

        mime_type=mime_type

    )

    response = gemini_client.models.generate_content(

        model=GEMINI_MODEL,

        contents=[

            prompt,

            image_part

        ],

        config=types.GenerateContentConfig(

            temperature=TEMPERATURE

        )

    )

    answer = response.text or ""

    usage = {

        "input_tokens": None,

        "output_tokens": None

    }

    if response.usage_metadata:

        usage["input_tokens"] = getattr(

            response.usage_metadata,

            "prompt_token_count",

            None

        )

        usage["output_tokens"] = getattr(

            response.usage_metadata,

            "candidates_token_count",

            None

        )

    return answer, usage


# =========================================================
# 14. COMMON MODEL EVALUATION FUNCTION
# =========================================================

def evaluate_model(model_name, model_info, record):

    provider = model_info["provider"]

    model_id = model_info["model_id"]

    image_path = record["image_path"]

    prompt = create_prompt(
        record["question"]
    )

    start_time = time.perf_counter()

    try:

        if provider == "ollama":

            answer, usage = evaluate_ollama(

                model_id,

                image_path,

                prompt

            )

        elif provider == "openai":

            answer, usage = evaluate_gpt(

                image_path,

                prompt

            )

        elif provider == "gemini":

            answer, usage = evaluate_gemini(

                image_path,

                prompt

            )

        else:

            raise ValueError(
                f"Unknown provider: {provider}"
            )

        response_time = round(

            time.perf_counter() - start_time,

            3

        )

        return {

            "model_name": model_name,

            "model_id": model_id,

            "provider": provider,

            "model_answer": answer.strip(),

            "response_time_seconds": response_time,

            "input_tokens": usage["input_tokens"],

            "output_tokens": usage["output_tokens"],

            "status": "success",

            "error": None

        }

    except Exception as error:

        response_time = round(

            time.perf_counter() - start_time,

            3

        )

        return {

            "model_name": model_name,

            "model_id": model_id,

            "provider": provider,

            "model_answer": None,

            "response_time_seconds": response_time,

            "input_tokens": None,

            "output_tokens": None,

            "status": "error",

            "error": str(error)

        }


# =========================================================
# 15. LOAD PREVIOUSLY COMPLETED EVALUATIONS
# =========================================================

def load_completed_records():

    completed = set()

    if not OUTPUT_FILE.exists():

        return completed

    with open(
        OUTPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            try:

                result = json.loads(line)

                if result.get("status") == "success":

                    completed.add((

                        result["dataset_type"],

                        result["image_id"],

                        result["question_id"],

                        result["model_id"]

                    ))

            except Exception:

                continue

    return completed


# =========================================================
# 16. SAVE RESULTS
# =========================================================

def save_result(result):

    with open(
        OUTPUT_FILE,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(

            json.dumps(
                result,
                ensure_ascii=False
            )

            + "\n"

        )

        file.flush()


# =========================================================
# 17. MAIN EVALUATION PIPELINE
# =========================================================

def run_evaluation():

    print("\n" + "=" * 60)

    print("VISUAL TASK FACTORY")

    print("MODULE 4: AI MODEL EVALUATOR")

    print("=" * 60)

    models = get_enabled_models()

    if not models:

        print("No models are enabled or configured.")

        return

    print("\nModels selected:")

    for name, info in models.items():

        print(
            name,
            "->",
            info["model_id"]
        )

    completed = load_completed_records()

    print(
        "\nPreviously completed:",
        len(completed)
    )

    new_evaluations = 0

    for dataset_type in DATASET_FOLDERS:

        print("\n" + "-" * 60)

        print("DATASET:", dataset_type)

        print("-" * 60)

        records = load_dataset(dataset_type)

        if MAX_QUESTIONS_PER_DATASET is not None:

            records = records[
                :MAX_QUESTIONS_PER_DATASET
            ]

        for record in records:

            print(
                "\nImage:",
                record["image_id"]
            )

            print(
                "Question:",
                record["question_id"]
            )

            print(
                "Question text:",
                record["question"]
            )

            for model_name, model_info in models.items():

                model_id = model_info["model_id"]

                unique_key = (

                    record["dataset_type"],

                    record["image_id"],

                    record["question_id"],

                    model_id

                )

                if unique_key in completed:

                    print(
                        f"Skipping {model_name}: already completed"
                    )

                    continue

                print(
                    f"\nRunning {model_name}..."
                )

                model_result = evaluate_model(

                    model_name,

                    model_info,

                    record

                )

                result = {

                    "dataset_type": record["dataset_type"],

                    "image_id": record["image_id"],

                    "question_id": record["question_id"],

                    "image_path": record["image_path"],

                    "question": record["question"],

                    "evaluation_timestamp": time.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),

                    **model_result

                }

                save_result(result)

                new_evaluations += 1

                if result["status"] == "success":

                    completed.add(unique_key)

                    print(
                        "Answer:",
                        result["model_answer"]
                    )

                    print(
                        "Response time:",
                        result["response_time_seconds"],
                        "seconds"
                    )

                else:

                    print(
                        "Error:",
                        result["error"]
                    )

    print("\n" + "=" * 60)

    print("EVALUATION COMPLETED")

    print(
        "New evaluations:",
        new_evaluations
    )

    print(
        "Results file:",
        OUTPUT_FILE
    )

    print("=" * 60)


# =========================================================
# 18. PROGRAM ENTRY POINT
# =========================================================

if __name__ == "__main__":

    run_evaluation()

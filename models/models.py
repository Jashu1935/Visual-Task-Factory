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

Parent_Dir = Path(__file__).resolve().parent.parent
Dataset_Dir = Parent_Dir / "dataset"
Module_Dir = Path(__file__).resolve().parent
Results_Dir = Module_Dir / "responses"
Results_Dir.mkdir(parents=True, exist_ok=True)

Output_File = Results_Dir / "model_responses.jsonl"

Dataset_Folds = {
    "bar_charts": "bar_charts",
    "shapes": "shapes",
    "spatial": "spatial",
    "line_charts": "line_charts",
    "pie_charts": "pie_charts" 
}

Open_Source_Models = {
    "Qwen2.5-VL": "qwen2.5vl:3b",
    "Granite-Vision": "granite3.2-vision:2b",
    "MiniCPM-V": "minicpm-v",
    "LLaVA": "llava:7b",
    "Gemma3": "gemma3:4b",
    "Minicpm": "minicpm-v4.6"
}

# Open_Source_Models = {
#     "Qwen2.5-VL": "qwen2.5vl:3b"
# }

GPT_Model = "gpt-5.5"
Gemini_Model = "gemini-3.8-flash"

Enable_Open_Source = True
Enable_GPT = False
Enable_Gemini = False

Max_Images_Per_Dataset = 2
Temperature = 0

Image_Extens = [".png", ".jpg", ".jpeg", ".webp"]

load_dotenv(Module_Dir / ".env")
OpenAI_API_Key = os.getenv("OPEN_AI_KEY")
Gemini_API_Key = os.getenv("GEMINI_API_KEY")

openai_client = None
gemini_client = None

if Enable_GPT and OpenAI_API_Key:
    openai_client = OpenAI(api_key=OpenAI_API_Key)

if Enable_Gemini and Gemini_API_Key:
    gemini_client = genai.Client(api_key=Gemini_API_Key)


def get_enabled_models():

    models = {}

    if Enable_Open_Source:
        for name, model_id in Open_Source_Models.items():

            models[name] = {
                "provider": "ollama",
                "model_id": model_id
            }

    if Enable_GPT and openai_client is not None:
        models["GPT"] = {
            "provider": "openai",
            "model_id": GPT_Model
        }

    if Enable_Gemini and gemini_client is not None:
        models["Gemini"] = {
            "provider": "gemini",
            "model_id": Gemini_Model
        }

    return models


def get_field(data, possible_names):

    if not isinstance(data, dict):
        return None

    for name in possible_names:
        if name in data:
            return data[name]

    return None

Question_Keys = ["Question"]
Question_ID_Keys = ["Question ID"]
Image_ID_Keys = ["Image ID"]

def extract_questions(data, inherited_image_id=None):

    if isinstance(data, list):
        for item in data:
            yield from extract_questions(item, inherited_image_id)
    elif isinstance(data, dict):
        image_id = (get_field(data, Image_ID_Keys) or inherited_image_id)
        question_text = get_field(data, Question_Keys)

        if question_text is not None:

            yield{
                "image_id": image_id,
                "question_id": get_field(data, Question_ID_Keys),
                "question": str(question_text)
            }
        else:
            for key in ["questions", "Questions", "questions_list", "qa_pairs"]:
                if key in data:
                    yield from extract_questions(data[key], image_id)

def find_image(image_folder, image_id, question_file):

    possible_names = []

    if image_id:
        possible_names.append(Path(str(image_id)).stem)

    possible_names.append(question_file.stem)

    for name in possible_names:
        for exten in Image_Extens:
            image_path = image_folder / (name + exten)

            if image_path.exists():
                return image_path

    return None


def load_dataset(dataset_type):

    folder_name = Dataset_Folds[dataset_type]
    dataset_folder = Dataset_Dir / folder_name
    image_folder = dataset_folder / "images"
    question_folder = dataset_folder / "questions"

    if not image_folder.exists():
        print("Image folder not found : ", image_folder)
        return []

    if not question_folder.exists():
        print("Question folder not found : ", question_folder)
        return []

    records = []
    question_files = sorted(question_folder.glob("*.json"))

    for question_file in question_files:
        try:
            with open(question_file, "r", encoding="utf-8") as file:
                data = json.load(file)
        except Exception as error:
            print("Json reading error : ", question_file.name, error)
            continue

        questions = list(extract_questions(data))

        for idx, question_data in enumerate(questions, start=1):
            # print(question_data)

            image_id = (question_data["image_id"] or question_file.stem)
            image_path = find_image(image_folder, image_id, question_file)

            if image_path is None:
                print("Image not found : ", image_id)
                continue

            question_id = (question_data["question_id"] or f"{question_file.stem}_Q{idx:03d}")

            records.append({
                "dataset_type": dataset_type,
                "image_id": str(image_id),
                "question_id": str(question_id),
                "image_path": str(image_path),
                "question": question_data["question"]
            })

    print(f"{dataset_type}: {len(records)} questions loaded")

    return records

def create_prompt(question):

    prompt = f"""
        You are participating in a visual reasoning benchmark.

        Carefully inspect the given image and answer the
        question using only information visible in the image.

        Question: {question}

        Instructions:

        1. Analyze the visual information carefully.
        2. Do not assume missing information.
        3. Give a concise and direct answer.
        4. If the answer cannot be determined, state that clearly.
        5. Do not invent values or relationships.

        Return only your answer.
        """

    return prompt


def evaluate_ollama(model_id, image_path, prompt):

    responce = ollama.chat(
        model = model_id,
        messages = [{
            "role": "user",
            "content": prompt,
            "images": [str(image_path)]
        }],
        options={
            "temperature": Temperature
        },
        keep_alive="5m"
    )

    answer = responce.message.content
    usage = {
        "input_tokens": getattr(responce, "prompt_eval_count", None),
        "output_tokens": getattr(responce, "eval_count", None)
    }

    return answer, usage

def evaluate_gpt(image_path, prompt):

    with open(image_path, "rb") as file:
        image_bytes = file.read()

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    mime_type, _ = mimetypes.guess_type(str(image_path))

    if mime_type is None:
        mime_type = "image/png"

    image_data = (f"data:{mime_type};base64,{encoded_image}")
    responce = openai_client.responses.create(
        model = GPT_Model,
        input=[{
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
        }]
    )

    answer = responce.output_text
    usage = {
        "input_tokens": None,
        "output_tokens": None
    }

    if responce.usage:
        usage["input_tokens"] = (responce.usage.input_tokens)
        usage["output_tokens"] = (responce.usage.output_tokens)

    return answer, usage

def evaluate_gemini(image_path, prompt):

    mime_type, _ = mimetypes.guess_type(str(image_path))

    if mime_type is None:
        mime_type = "image/png"

    with open(image_path, "rb") as file:
        image_bytes = file.read()

    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    responce = gemini_client.models.generate_content(
        model = Gemini_Model,
        contents = [prompt, image_part],
        config = types.GenerateContentConfig(temperature=Temperature)
    )

    answer = responce.text or ""
    usage = {
        "input_tokens": None,
        "output_tokens": None
    }

    if responce.usage_metadata:
        usage["input_tokens"] = getattr(responce.usage_metadata, "prompt_token_count", None)
        usage["output_tokens"] = getattr(responce.usage_metadata, "candidates_token_count", None)

    return answer, usage

def evaluate_model(model_name, model_info, record):

    provider = model_info["provider"]
    model_id = model_info["model_id"]
    image_path = record["image_path"]

    prompt = create_prompt(record["question"])
    start_time = time.perf_counter()

    try:
        if provider == "ollama":
            answer, usage = evaluate_ollama(model_id, image_path, prompt)
        elif provider == "openai":
            answer, usage = evaluate_gpt(image_path, prompt)
        elif provider == "gemini":
            answer, usage = evaluate_gemini(image_path, prompt)
        else:
            raise ValueError(f"Unknown provider : {provider}")

        response_time = round(time.perf_counter() - start_time, 3)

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

        response_time = round(time.perf_counter() - start_time, 3)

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

def load_completed_records():

    completed = set()

    if not Output_File.exists():
        return completed

    with open(Output_File, "r", encoding="utf-8") as file:
        for line in file:
            try:
                result = json.loads(line)

                if result.get("status") == "success":
                    completed.add((result["dataset_type"], result["image_id"], result["question_id"], result["model_id"]))
            except Exception:
                continue

    return completed

def save_result(result):

    with open(Output_File, "a", encoding="utf-8") as file:
        file.write(json.dumps(result, ensure_ascii=False) + "\n")
        file.flush()


def run_evaluation():

    print("\n" + "="*60)
    print("Visual Task Factory")
    print("AI Model Evaluator")
    print("="*60)

    models = get_enabled_models()

    if not models:
        print("No models are enabled")
        return

    print("\nModels Enabled")

    for name, info in models.items():
        print(name, "->", info["model_id"])

    completed = load_completed_records()
    print("\nPreviously Completed : ", completed)

    new_evaluations = 0

    for dataset_type in Dataset_Folds:

        print("\n" + "-"*60)
        print("Dataset : ", dataset_type)
        print("-"*60)

        records = load_dataset(dataset_type)

        image_groups = {}

        for record in records:
            image_key = (record["image_id"], record["image_path"])

            if image_key not in image_groups:
                image_groups[image_key] = []

            image_groups[image_key].append(record)

        if Max_Images_Per_Dataset is not None:
            image_groups = dict(list(image_groups.items())[:Max_Images_Per_Dataset])

        # if Max_Ques_Per_Dataset is not None:
        #     records = records[:Max_Ques_Per_Dataset]

        # for record in records:

        #     print("\nImage : ", record["image_id"])
        #     print("Question : ", record["question_id"])
        #     print("Question Text : ", record["question"])

        #     for model_name, model_info in models.items():

        #         model_id = model_info["model_id"]
        #         unique_key = (record["dataset_type"], record["image_id"], record["question_id"], model_id)

        #         if unique_key in completed:
        #             print(f"Skipping {model_name}: already completed")
        #             continue

        #         print(f"\nRunning {model_name}...")

        #         model_result = evaluate_model(model_name, model_info, record)

        #         result = {
        #             "dataset_type": record["dataset_type"],
        #             "image_id": record["image_id"],
        #             "question_id": record["question_id"],
        #             "image_path": record["image_path"],
        #             "question": record["question"],
        #             "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        #             **model_result
        #         }

        #         save_result(result)
        #         new_evaluations += 1

        #         if result["status"] == "success":
        #             completed.add(unique_key)
        #             print("Answer : ", result["model_answer"])
        #             print("Response TIme : ", result["response_time_seconds"], "seconds")
        #         else:
        #             print("Error : ", result["error"])

        for image_index, (image_key, image_records) in enumerate(image_groups.items(), start=1):

            image_id, image_path = image_key

            print(f"\nImage {image_index}/{len(image_groups)}")
            print("Image ID:", image_id)
            print("Total Questions:", len(image_records))

            for model_name, model_info in models.items():

                for record in image_records:

                    model_id = model_info["model_id"]
                    unique_key = (record["dataset_type"], record["image_id"], record["question_id"], model_id)

                    if unique_key in completed:
                        print(f"Skipping {model_name}: already completed")
                        continue

                    print(f"\nRunning {model_name}...")

                    model_result = evaluate_model(model_name, model_info, record)

                    result = {
                        "dataset_type": record["dataset_type"],
                        "image_id": record["image_id"],
                        "question_id": record["question_id"],
                        "image_path": record["image_path"],
                        "question": record["question"],
                        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        **model_result
                    }

                    save_result(result)
                    new_evaluations += 1

                    if result["status"] == "success":
                        completed.add(unique_key)
                        print("Answer : ", result["model_answer"])
                        print("Response TIme : ", result["response_time_seconds"], "seconds")
                    else:
                        print("Error : ", result["error"])


    print("\n" + "="*60)
    print("Evaluation Complete")
    print("New Evaluations : ", new_evaluations)
    print("Result File : ", Output_File)
    print("="*60)

if __name__ == "__main__":
    run_evaluation()
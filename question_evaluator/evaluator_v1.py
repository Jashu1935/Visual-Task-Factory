import os
import json
import re
import csv
from pathlib import Path
from collections import defaultdict


# ============================================================
# 1. PROJECT PATHS
# ============================================================

Parent_Dir = Path(__file__).resolve().parent.parent

Dataset_Dir = Parent_Dir / "dataset"

Models_Results = (
    Parent_Dir / "models" / "responses" / "model_responses.jsonl"
)

Evaluator_Dir = Path(__file__).resolve().parent

Results_Dir = Evaluator_Dir / "results"

Results_Dir.mkdir(parents=True, exist_ok=True)


Verified_Results_File = Results_Dir / "verified_results.jsonl"

Summary_File = Results_Dir / "evaluation_summary.json"

Missing_Answers_File = Results_Dir / "missing_ground_truth.jsonl"


# ============================================================
# 2. DATASET FOLDERS
# ============================================================

Dataset_Folders = {
    "bar_charts": "bar_charts",
    "shapes": "shapes",
    "spatial": "spatial",
    "line_charts": "line_charts",
    "pie_charts": "pie_charts"
}


# ============================================================
# 3. POSSIBLE JSON FIELD NAMES
# ============================================================

Question_ID_Fields = [
    "Question ID",
    "question_id",
    "Question_ID",
    "id"
]

Image_ID_Fields = [
    "Image ID",
    "image_id",
    "Image_ID"
]

Question_Fields = [
    "Question",
    "question",
    "query"
]

Answer_Fields = [
    "Answer",
    "Correct Answer",
    "Expected Answer",
    "Ground Truth",
    "answer",
    "correct_answer",
    "expected_answer",
    "ground_truth"
]

Question_Type_Fields = [
    "Question Type",
    "question_type",
    "Type",
    "type",
    "category"
]

Model_Fields = [
    "model_name",
    "Model Name",
    "model",
    "Model"
]

Response_Fields = [
    "model_response",
    "Model Response",
    "response",
    "Response",
    "answer",
    "output",
    "model_responses",
    "model_answer"
]

Status_Fields = [
    "status",
    "Status"
]

Response_Time_Fields = [
    "response_time",
    "Response Time",
    "response_time_seconds"
]


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def get_field(data, possible_fields):

    if not isinstance(data, dict):
        return None

    for field in possible_fields:

        if field in data and data[field] is not None:

            return data[field]

    return None


def clean_id(value):

    if value is None:
        return None

    return str(value).strip()


def normalize_text(value):

    if value is None:
        return ""

    value = str(value).lower().strip()

    # Remove common punctuation
    value = re.sub(r"[^\w\s.\-]", " ", value)

    # Remove repeated spaces
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def extract_numeric_values(value):

    if value is None:
        return []

    text = str(value)

    pattern = r"[-+]?(?:\d+\.\d+|\d+|\.\d+)"

    return re.findall(pattern, text)


# ============================================================
# 5. ANSWER COMPARISON
# ============================================================

def compare_answers(expected, predicted):

    if expected is None or predicted is None:

        return False, "missing_answer"

    expected_text = normalize_text(expected)

    predicted_text = normalize_text(predicted)

    if not expected_text or not predicted_text:

        return False, "empty_answer"

    # --------------------------------------------------------
    # Numeric comparison
    # --------------------------------------------------------

    expected_numbers = extract_numeric_values(expected_text)

    predicted_numbers = extract_numeric_values(predicted_text)

    if expected_numbers:

        try:

            expected_values = [
                float(number) for number in expected_numbers
            ]

            predicted_values = [
                float(number) for number in predicted_numbers
            ]

            # Numeric answers must contain the same number
            # of numerical values and match in order.

            if len(expected_values) == len(predicted_values):

                numeric_match = all(
                    abs(a - b) <= 0.01
                    for a, b in zip(
                        expected_values,
                        predicted_values
                    )
                )

                if numeric_match:

                    return True, "numeric_match"

        except ValueError:

            pass

    # --------------------------------------------------------
    # Exact textual comparison
    # --------------------------------------------------------

    if expected_text == predicted_text:

        return True, "exact_match"

    # --------------------------------------------------------
    # Expected answer inside a longer model response
    # --------------------------------------------------------

    # This supports responses such as:
    # "The answer is Gamma."
    #
    # Word boundaries prevent matching a short answer
    # inside an unrelated longer word.

    escaped_expected = re.escape(expected_text)

    pattern = r"(?<!\w)" + escaped_expected + r"(?!\w)"

    if re.search(pattern, predicted_text):

        return True, "answer_found_in_response"

    return False, "mismatch"


# ============================================================
# 6. LOAD MODEL RESPONSES
# ============================================================

def load_model_responses():

    records = []

    if not Models_Results.exists():

        raise FileNotFoundError(
            f"Module 4 result file not found: {Models_Results}"
        )

    with open(
        Models_Results,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:

                record = json.loads(line)

                records.append(record)

            except json.JSONDecodeError:

                print(
                    f"Invalid JSON at line {line_number}. Skipping."
                )

    print(
        f"\nTotal model response records loaded: {len(records)}"
    )

    return records


# ============================================================
# 7. EXTRACT QUESTION RECORDS FROM JSON
# ============================================================

# def extract_question_records(data):

#     extracted = []

#     if isinstance(data, list):

#         for item in data:

#             extracted.extend(
#                 extract_question_records(item)
#             )

#     elif isinstance(data, dict):

#         # Check whether this dictionary itself is a question.

#         question_id = get_field(
#             data,
#             Question_ID_Fields
#         )

#         question_text = get_field(
#             data,
#             Question_Fields
#         )

#         if question_id is not None and question_text is not None:

#             extracted.append(data)

#         else:

#             # Otherwise search nested lists and dictionaries.

#             for value in data.values():

#                 if isinstance(value, (dict, list)):

#                     extracted.extend(
#                         extract_question_records(value)
#                     )

#     return extracted


# ============================================================
# 7. EXTRACT QUESTION RECORDS FROM JSON
# ============================================================

def extract_question_records(data, inherited_image_id=None):

    extracted = []

    if isinstance(data, list):

        for item in data:

            extracted.extend(
                extract_question_records(
                    item,
                    inherited_image_id
                )
            )

    elif isinstance(data, dict):

        # Get Image ID from the current dictionary.
        # If unavailable, inherit it from the parent.

        current_image_id = get_field(
            data,
            Image_ID_Fields
        )

        if current_image_id is None:

            current_image_id = inherited_image_id

        # Check whether this dictionary is an individual question.

        question_id = get_field(
            data,
            Question_ID_Fields
        )

        question_text = get_field(
            data,
            Question_Fields
        )

        if question_id is not None and question_text is not None:

            question_record = data.copy()

            # Preserve the parent's Image ID.

            question_record["__inherited_image_id"] = (
                current_image_id
            )

            extracted.append(question_record)

        else:

            # Search nested dictionaries and lists.

            for value in data.values():

                if isinstance(value, (dict, list)):

                    extracted.extend(
                        extract_question_records(
                            value,
                            current_image_id
                        )
                    )

    return extracted


# ============================================================
# 8. LOAD GROUND-TRUTH QUESTIONS
# ============================================================

def load_ground_truth():

    ground_truth = {}

    question_files = []

    for dataset_name in Dataset_Folders:

        question_folder = (
            Dataset_Dir / dataset_name / "questions"
        )

        if not question_folder.exists():

            print(
                f"Warning: Question folder missing: {question_folder}"
            )

            continue

        question_files.extend(
            question_folder.glob("*.json")
        )

    print(
        f"\nTotal question JSON files found: {len(question_files)}"
    )

    for question_file in question_files:

        dataset_name = question_file.parent.parent.name

        try:

            with open(
                question_file,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

        except (json.JSONDecodeError, OSError) as error:

            print(
                f"Could not read {question_file.name}: {error}"
            )

            continue

        question_records = extract_question_records(data)

        for question in question_records:

            question_id = clean_id(
                get_field(question, Question_ID_Fields)
            )

            image_id = clean_id(
                get_field(question, Image_ID_Fields)
            )

            if image_id is None:
                image_id = clean_id(question.get("__inherited_image_id"))

            expected_answer = get_field(
                question,
                Answer_Fields
            )

            question_text = get_field(
                question,
                Question_Fields
            )

            question_type = get_field(
                question,
                Question_Type_Fields
            )

            if not question_id:

                continue

            # If Image ID is not present in the question,
            # use the filename as a fallback only when the
            # filename itself represents the image ID.
            #
            # If your JSON file contains multiple images,
            # add Image ID to every question record.

            if image_id is None:

                image_id = question_file.stem

            key = (
                dataset_name,
                image_id,
                question_id
            )

            ground_truth[key] = {
                "dataset": dataset_name,
                "image_id": image_id,
                "question_id": question_id,
                "question": question_text,
                "question_type": (
                    question_type or "Uncategorized"
                ),
                "expected_answer": expected_answer
            }

    print(
        f"Total ground-truth questions loaded: {len(ground_truth)}"
    )

    return ground_truth


# ============================================================
# 9. FIND GROUND TRUTH FOR A MODEL RESPONSE
# ============================================================

def find_ground_truth(record, ground_truth):

    dataset_name = get_field(
        record,
        ["dataset_type", "dataset", "dataset_name", "Dataset"]
    )

    image_id = clean_id(
        get_field(record, Image_ID_Fields)
    )

    question_id = clean_id(
        get_field(record, Question_ID_Fields)
    )

    if not image_id or not question_id:

        return None

    # First try an exact dataset/image/question match.

    if dataset_name:

        key = (
            str(dataset_name),
            image_id,
            question_id
        )

        if key in ground_truth:

            return ground_truth[key]

    # If the Module 4 record does not contain a dataset name,
    # search using image ID and question ID.

    matches = [
        value
        for key, value in ground_truth.items()
        if key[1] == image_id and key[2] == question_id
    ]

    if len(matches) == 1:

        return matches[0]

    return None


# ============================================================
# 10. VERIFY MODEL RESPONSES
# ============================================================

def verify_responses(model_records, ground_truth):

    verified_records = []

    missing_records = []

    for record in model_records:

        model_name = get_field(
            record,
            Model_Fields
        )

        predicted_answer = get_field(
            record,
            Response_Fields
        )

        status = get_field(
            record,
            Status_Fields
        )

        response_time = get_field(
            record,
            Response_Time_Fields
        )

        matched_question = find_ground_truth(
            record,
            ground_truth
        )

        if matched_question is None:

            missing_records.append({
                "original_record": record,
                "reason": "Ground-truth question not found"
            })

            continue

        expected_answer = matched_question["expected_answer"]

        if expected_answer is None:

            missing_records.append({
                "original_record": record,
                "reason": "Expected answer missing from question JSON"
            })

            continue

        # Failed API/model requests are not incorrect answers.

        if status is not None and str(status).lower() not in [
            "success",
            "successful",
            "completed",
            "ok"
        ]:

            verification_status = "model_error"

            score = None

            comparison_type = "not_compared"

        elif predicted_answer is None:

            verification_status = "model_error"

            score = None

            comparison_type = "empty_model_response"

        else:

            is_correct, comparison_type = compare_answers(
                expected_answer,
                predicted_answer
            )

            verification_status = (
                "correct" if is_correct else "incorrect"
            )

            score = 1 if is_correct else 0

        verified_record = {

            "dataset": matched_question["dataset"],

            "image_id": matched_question["image_id"],

            "question_id": matched_question["question_id"],

            "question": matched_question["question"],

            "question_type": matched_question["question_type"],

            "model_name": model_name or "Unknown",

            "expected_answer": expected_answer,

            "model_answer": predicted_answer,

            "verification_status": verification_status,

            "score": score,

            "comparison_type": comparison_type,

            "response_time": response_time

        }

        verified_records.append(verified_record)

    return verified_records, missing_records


# ============================================================
# 11. SAVE JSONL RESULTS
# ============================================================

def save_jsonl(records, output_file):

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


# ============================================================
# 12. CALCULATE ACCURACY
# ============================================================

def calculate_accuracy(records, group_field):

    grouped = defaultdict(list)

    for record in records:

        if record["verification_status"] not in [
            "correct",
            "incorrect"
        ]:

            continue

        group_name = record.get(
            group_field,
            "Unknown"
        )

        grouped[group_name].append(record["score"])

    summary = {}

    for group_name, scores in grouped.items():

        total = len(scores)

        correct = sum(scores)

        accuracy = (
            correct / total
        ) * 100 if total else 0

        summary[group_name] = {

            "total_evaluated": total,

            "correct": correct,

            "incorrect": total - correct,

            "accuracy": round(accuracy, 2)

        }

    return summary


# ============================================================
# 13. GENERATE COMPLETE SUMMARY
# ============================================================

def generate_summary(records):

    evaluated_records = [
        record for record in records
        if record["verification_status"] in [
            "correct",
            "incorrect"
        ]
    ]

    correct = sum(
        record["score"] == 1
        for record in evaluated_records
    )

    total = len(evaluated_records)

    overall_accuracy = (
        correct / total
    ) * 100 if total else 0

    model_summary = calculate_accuracy(
        records,
        "model_name"
    )

    dataset_summary = calculate_accuracy(
        records,
        "dataset"
    )

    question_type_summary = calculate_accuracy(
        records,
        "question_type"
    )

    summary = {

        "overall": {

            "total_model_responses": len(records),

            "total_evaluated": total,

            "correct": correct,

            "incorrect": total - correct,

            "accuracy": round(overall_accuracy, 2)

        },

        "model_performance": model_summary,

        "dataset_performance": dataset_summary,

        "question_type_performance": question_type_summary

    }

    return summary


# ============================================================
# 14. SAVE SUMMARY AS JSON
# ============================================================

def save_summary(summary):

    with open(
        Summary_File,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# 15. EXPORT MODEL PERFORMANCE AS CSV
# ============================================================

def save_model_csv(summary):

    csv_file = Results_Dir / "model_accuracy.csv"

    model_summary = summary["model_performance"]

    with open(
        csv_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Model",
            "Total Evaluated",
            "Correct",
            "Incorrect",
            "Accuracy"
        ])

        for model_name, values in model_summary.items():

            writer.writerow([
                model_name,
                values["total_evaluated"],
                values["correct"],
                values["incorrect"],
                values["accuracy"]
            ])

    print(f"Model CSV saved: {csv_file}")


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

def main():

    print("\n===================================")
    print("MODULE 5 - ANSWER VERIFICATION")
    print("===================================")

    model_records = load_model_responses()

    ground_truth = load_ground_truth()

    verified_records, missing_records = verify_responses(
        model_records,
        ground_truth
    )

    save_jsonl(
        verified_records,
        Verified_Results_File
    )

    save_jsonl(
        missing_records,
        Missing_Answers_File
    )

    summary = generate_summary(
        verified_records
    )

    save_summary(summary)

    save_model_csv(summary)

    print("\n===================================")
    print("VERIFICATION COMPLETED")
    print("===================================")

    print(
        "\nOverall Accuracy:",
        summary["overall"]["accuracy"],
        "%"
    )

    print(
        "Total Evaluated:",
        summary["overall"]["total_evaluated"]
    )

    print(
        "Correct:",
        summary["overall"]["correct"]
    )

    print(
        "Incorrect:",
        summary["overall"]["incorrect"]
    )

    print(
        "Missing Ground Truth:",
        len(missing_records)
    )

    print("\nResults saved in:", Results_Dir)


if __name__ == "__main__":

    main()

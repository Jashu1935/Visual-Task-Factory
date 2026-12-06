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
    "Question ID", "question_id", "Question_ID", "id"
]

Image_ID_Fields = [
    "Image ID", "image_id", "Image_ID"
]

Question_Fields = [
    "Question", "question", "query"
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

Ground_Truth_Value_Fields = [
    "Ground Truth Value",
    "ground_truth_value",
    "Ground_Truth_Value"
]

Question_Type_Fields = [
    "Question Type",
    "question_type",
    "Type",
    "type",
    "category"
]

Model_Fields = [
    "model_name", "Model Name", "model", "Model"
]

Response_Fields = [
    "model_answer",
    "model_response",
    "Model Response",
    "response",
    "Response",
    "answer",
    "output",
    "model_responses"
]

Status_Fields = [
    "status", "Status"
]

Response_Time_Fields = [
    "response_time_seconds",
    "response_time",
    "Response Time"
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

    value = re.sub(r"[^\w\s.\-]", " ", value)

    value = re.sub(r"\s+", " ", value)

    return value.strip()


def extract_numeric_values(value):

    if value is None:
        return []

    pattern = r"[-+]?(?:\d+\.\d+|\d+|\.\d+)"

    return re.findall(pattern, str(value))


def extract_answer_segment(text):

    if not isinstance(text, str):
        return str(text)

    patterns = [
        r"(?:the\s+)?final\s+answer\s+is\s*[:\-]?\s*(.*)",
        r"(?:the\s+)?answer\s+is\s*[:\-]?\s*(.*)",
        r"(?:the\s+)?answer\s*[:\-]\s*(.*)",
        r"therefore\s*[:,]?\s*(.*)"
    ]

    for pattern in patterns:

        matches = re.findall(
            pattern,
            text,
            flags=re.IGNORECASE | re.DOTALL
        )

        if matches:
            return matches[-1].strip()

    return text.strip()


# ============================================================
# 5. CATEGORY-VALUE EXTRACTION
# ============================================================

def extract_category_value_pairs(text):

    if not isinstance(text, str):
        return {}

    pattern = (
        r"\b([A-Za-z][A-Za-z0-9 _-]*)\s*"
        r"(?:is|=|:)\s*"
        r"([-+]?\d+(?:\.\d+)?)"
    )

    matches = re.findall(
        pattern,
        text,
        flags=re.IGNORECASE
    )

    pairs = {}

    for category, value in matches:

        category = category.strip().lower()

        try:
            pairs[category] = float(value)

        except ValueError:
            continue

    return pairs


def extract_category_order(text, categories):

    if not isinstance(text, str):
        return []

    positions = []

    for category in categories:

        pattern = (
            r"(?<!\w)"
            + re.escape(str(category))
            + r"(?!\w)"
        )

        matches = list(
            re.finditer(
                pattern,
                text,
                flags=re.IGNORECASE
            )
        )

        if matches:

            positions.append(
                (matches[0].start(), str(category).lower())
            )

    positions.sort(key=lambda item: item[0])

    return [
        category
        for _, category in positions
    ]


# ============================================================
# 6. BOOLEAN ANSWER COMPARISON
# ============================================================

def compare_boolean(expected, predicted):

    predicted_text = extract_answer_segment(
        str(predicted)
    ).lower()

    matches = re.findall(
        r"\b(yes|no|true|false)\b",
        predicted_text
    )

    if not matches:
        return False, "boolean_not_found"

    predicted_boolean = matches[-1] in [
        "yes",
        "true"
    ]

    return (
        expected == predicted_boolean,
        "boolean_match"
    )


# ============================================================
# 7. NUMERIC ANSWER COMPARISON
# ============================================================

def compare_numeric(
    expected,
    predicted,
    question=None,
    tolerance=0.01
):

    try:
        expected_value = float(expected)

    except (ValueError, TypeError):
        return False, "invalid_expected_numeric"

    # --------------------------------------------------------
    # Check category-value pairs first
    # --------------------------------------------------------

    pairs = extract_category_value_pairs(
        str(predicted)
    )

    if question and pairs:

        question_lower = str(question).lower()

        for category, value in pairs.items():

            if re.search(
                r"(?<!\w)" + re.escape(category) + r"(?!\w)",
                question_lower
            ):

                return (
                    abs(expected_value - value) <= tolerance,
                    "category_numeric_match"
                )

    # --------------------------------------------------------
    # Extract the final answer
    # --------------------------------------------------------

    answer_segment = extract_answer_segment(
        str(predicted)
    )

    numbers = extract_numeric_values(
        answer_segment
    )

    # Avoid accepting a matching number from a response
    # containing several unrelated numerical values.

    if len(numbers) != 1:

        return False, "ambiguous_numeric_response"

    try:

        predicted_value = float(numbers[0])

    except ValueError:

        return False, "invalid_predicted_numeric"

    is_correct = (
        abs(expected_value - predicted_value) <= tolerance
    )

    return is_correct, "numeric_match"


# ============================================================
# 8. CATEGORY ANSWER COMPARISON
# ============================================================

def compare_categories(
    expected,
    predicted,
    question_type
):

    expected_categories = {
        normalize_text(category)
        for category in expected
    }

    predicted_text = extract_answer_segment(
        str(predicted)
    )

    pairs = extract_category_value_pairs(
        str(predicted)
    )

    # --------------------------------------------------------
    # Maximum and minimum identification
    # --------------------------------------------------------

    if pairs and question_type in [
        "maximum_identification",
        "minimum_identification"
    ]:

        if question_type == "maximum_identification":

            extreme_value = max(pairs.values())

        else:

            extreme_value = min(pairs.values())

        predicted_categories = {
            category
            for category, value in pairs.items()
            if abs(value - extreme_value) <= 0.01
        }

        return (
            expected_categories == predicted_categories,
            "category_value_extreme_match"
        )

    # --------------------------------------------------------
    # Direct category identification
    # --------------------------------------------------------

    predicted_categories = set()

    for category in expected_categories:

        pattern = (
            r"(?<!\w)"
            + re.escape(category)
            + r"(?!\w)"
        )

        # FIX: Case-insensitive comparison

        if re.search(
            pattern,
            predicted_text,
            flags=re.IGNORECASE
        ):

            predicted_categories.add(category)

    if predicted_categories == expected_categories:

        return True, "category_set_match"

    return False, "category_mismatch"


# ============================================================
# 9. TIE-AWARE RANKING COMPARISON
# ============================================================

def compare_ranking(
    expected,
    predicted,
    ground_truth_value
):

    if not isinstance(expected, list):

        return False, "invalid_ranking_ground_truth"

    expected_categories = [
        str(category).lower()
        for category in expected
    ]

    # --------------------------------------------------------
    # FALLBACK:
    # If numerical ground-truth values are unavailable,
    # use exact ranking order.
    # --------------------------------------------------------

    if not isinstance(ground_truth_value, dict):

        predicted_order = extract_category_order(
            str(predicted),
            expected_categories
        )

        if predicted_order == expected_categories:

            return True, "exact_ranking_match"

        return False, "ranking_order_mismatch"

    # --------------------------------------------------------
    # TIE-AWARE RANKING
    # --------------------------------------------------------

    value_map = {}

    for category, value in ground_truth_value.items():

        try:

            value_map[str(category).lower()] = float(value)

        except (ValueError, TypeError):

            continue

    if not value_map:

        return False, "ranking_values_unavailable"

    if set(expected_categories) != set(value_map):

        return False, "ranking_ground_truth_mismatch"

    predicted_order = extract_category_order(
        str(predicted),
        list(value_map.keys())
    )

    # Every expected category must appear exactly once.

    if len(predicted_order) != len(expected_categories):

        return False, "ranking_category_count_mismatch"

    if set(predicted_order) != set(expected_categories):

        return False, "ranking_category_mismatch"

    predicted_values = [
        value_map[category]
        for category in predicted_order
    ]

    # Descending order; tied values may appear either way.

    is_descending = all(
        predicted_values[i] >= predicted_values[i + 1]
        for i in range(len(predicted_values) - 1)
    )

    if is_descending:

        return True, "tie_aware_ranking_match"

    return False, "ranking_order_mismatch"


# ============================================================
# 10. MAIN ANSWER COMPARISON
# ============================================================

def compare_answers(
    expected,
    predicted,
    question_type=None,
    ground_truth_value=None,
    question=None
):

    if expected is None or predicted is None:

        return False, "missing_answer"

    if isinstance(predicted, str) and not predicted.strip():

        return False, "empty_answer"

    question_type = (
        str(question_type).lower().strip()
        if question_type is not None
        else ""
    )

    # --------------------------------------------------------
    # Boolean comparison
    # --------------------------------------------------------

    if isinstance(expected, bool):

        return compare_boolean(
            expected,
            predicted
        )

    # --------------------------------------------------------
    # Ranking comparison
    # --------------------------------------------------------

    if question_type == "ranking":

        return compare_ranking(
            expected,
            predicted,
            ground_truth_value
        )

    # --------------------------------------------------------
    # Multiple-category comparison
    # --------------------------------------------------------

    if isinstance(expected, list):

        if all(
            isinstance(item, str)
            for item in expected
        ):

            return compare_categories(
                expected,
                predicted,
                question_type
            )

    # --------------------------------------------------------
    # Numeric comparison
    # --------------------------------------------------------

    if isinstance(expected, (int, float)):

        # Percentage tolerance:
        # 13.92 and 13.9% should be treated as equivalent
        # within a tolerance of approximately 0.05.

        question_text = (
            str(question).lower()
            if question is not None
            else ""
        )

        predicted_text = str(predicted).lower()

        is_percentage = (
            "%" in predicted_text
            or "percentage" in question_text
            or "percent" in question_text
            or "proportion" in question_text
        )

        tolerance = 0.051 if is_percentage else 0.01

        return compare_numeric(
            expected,
            predicted,
            question,
            tolerance
        )

    # --------------------------------------------------------
    # Text comparison
    # --------------------------------------------------------

    expected_text = normalize_text(expected)

    predicted_text = normalize_text(
        extract_answer_segment(str(predicted))
    )

    if expected_text == predicted_text:

        return True, "exact_match"

    return False, "text_mismatch"


# ============================================================
# 11. LOAD MODEL RESPONSES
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
# 12. EXTRACT QUESTION RECORDS FROM JSON
# ============================================================

def extract_question_records(
    data,
    inherited_image_id=None
):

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

        current_image_id = get_field(
            data,
            Image_ID_Fields
        )

        if current_image_id is None:

            current_image_id = inherited_image_id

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

            question_record["__inherited_image_id"] = (
                current_image_id
            )

            extracted.append(question_record)

        else:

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
# 13. LOAD GROUND-TRUTH QUESTIONS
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

        for question_record in question_records:

            question_id = clean_id(
                get_field(
                    question_record,
                    Question_ID_Fields
                )
            )

            image_id = clean_id(
                get_field(
                    question_record,
                    Image_ID_Fields
                )
            )

            if image_id is None:

                image_id = clean_id(
                    question_record.get("__inherited_image_id")
                )

            expected_answer = get_field(
                question_record,
                Answer_Fields
            )

            question_text = get_field(
                question_record,
                Question_Fields
            )

            question_type = get_field(
                question_record,
                Question_Type_Fields
            )

            ground_truth_value = get_field(
                question_record,
                Ground_Truth_Value_Fields
            )

            if not question_id:
                continue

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

                "expected_answer": expected_answer,

                "ground_truth_value": ground_truth_value

            }

    print(
        f"Total ground-truth questions loaded: {len(ground_truth)}"
    )

    return ground_truth


# ============================================================
# 14. FIND GROUND TRUTH FOR A MODEL RESPONSE
# ============================================================

def find_ground_truth(record, ground_truth):

    dataset_name = get_field(
        record,
        [
            "dataset_type",
            "dataset",
            "dataset_name",
            "Dataset"
        ]
    )

    image_id = clean_id(
        get_field(
            record,
            Image_ID_Fields
        )
    )

    question_id = clean_id(
        get_field(
            record,
            Question_ID_Fields
        )
    )

    if not image_id or not question_id:

        return None

    if dataset_name:

        key = (
            str(dataset_name),
            image_id,
            question_id
        )

        if key in ground_truth:

            return ground_truth[key]

    matches = [
        value
        for key, value in ground_truth.items()
        if key[1] == image_id and key[2] == question_id
    ]

    if len(matches) == 1:

        return matches[0]

    return None


# ============================================================
# 15. VERIFY MODEL RESPONSES
# ============================================================

def verify_responses(
    model_records,
    ground_truth
):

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

        # ----------------------------------------------------
        # Model/API error handling
        # ----------------------------------------------------

        if status is not None and str(status).lower() not in [
            "success",
            "successful",
            "completed",
            "ok"
        ]:

            verification_status = "model_error"

            score = None

            comparison_type = "not_compared"

        elif predicted_answer is None or (
            isinstance(predicted_answer, str)
            and not predicted_answer.strip()
        ):

            verification_status = "model_error"

            score = None

            comparison_type = "empty_model_response"

        else:

            is_correct, comparison_type = compare_answers(

                expected=expected_answer,

                predicted=predicted_answer,

                question_type=matched_question["question_type"],

                ground_truth_value=matched_question[
                    "ground_truth_value"
                ],

                question=matched_question["question"]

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
# 16. SAVE JSONL RESULTS
# ============================================================

def save_jsonl(records, output_file):

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


# ============================================================
# 17. CALCULATE ACCURACY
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

        grouped[group_name].append(
            record["score"]
        )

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
# 18. GENERATE COMPLETE SUMMARY
# ============================================================

def generate_summary(records):

    evaluated_records = [

        record
        for record in records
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

    model_errors = sum(
        record["verification_status"] == "model_error"
        for record in records
    )

    summary = {

        "overall": {

            "total_model_responses": len(records),

            "total_evaluated": total,

            "correct": correct,

            "incorrect": total - correct,

            "model_errors": model_errors,

            "accuracy": round(overall_accuracy, 2)

        },

        "model_performance": model_summary,

        "dataset_performance": dataset_summary,

        "question_type_performance": question_type_summary

    }

    return summary


# ============================================================
# 19. SAVE SUMMARY AS JSON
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
# 20. EXPORT MODEL PERFORMANCE AS CSV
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

    print(
        f"Model CSV saved: {csv_file}"
    )


# ============================================================
# 21. MAIN EXECUTION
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
        "Total Model Responses:",
        summary["overall"]["total_model_responses"]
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
        "Model Errors:",
        summary["overall"]["model_errors"]
    )

    print(
        "Missing Ground Truth:",
        len(missing_records)
    )

    print(
        "\nResults saved in:",
        Results_Dir
    )


if __name__ == "__main__":

    main()

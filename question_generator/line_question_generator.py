import os
import json

saved_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\line_charts\metadata"
output_folder_questions = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\line_charts\questions"
os.makedirs(output_folder_questions, exist_ok=True)

def add_question(result, count, question_type, question, answer, ground_truth, categories):

    result["Questions"].append({
        "Question ID": f'Q{count:03d}',
        "Question Type": question_type,
        "Question": question,
        "Answer": answer,
        "Ground Truth Value": ground_truth,
        "Referenced Categories": categories
    })

    return count + 1

for filename in os.listdir(saved_folder_metadata):
    if filename.endswith(".json"):
        file_path = os.path.join(saved_folder_metadata, filename)

        with open(file_path, "r") as file:
            metadata = json.load(file)

        image_id = metadata["Image ID"]
        data = metadata["Data"]
        categories = list(data.keys())
        values = list(data.values())

        result = {
            "Image ID": image_id,
            "Questions": []
        }

        count = 1


        max_value = max(values)
        highest_categories = [month for month in categories if data[month] == max_value]
        answer = highest_categories
        question = "Which month has the highest value?"
        count = add_question(result, count, "maximum_identification", question, answer, answer, categories)


        min_value = min(values)
        lowest_categories = [month for month in categories if data[month] == min_value]
        answer = lowest_categories
        question = "Which month has the lowest value?"
        count = add_question(result, count, "minimum_identification", question, answer, answer, categories)


        selected_month = "March"
        answer = data[selected_month]
        question = f"What is the value in {selected_month}?"
        count = add_question(result, count, "value_retrieval", question, answer, answer, [selected_month])


        month1 = "January"
        month2 = "April"
        difference = abs(data[month1] - data[month2])
        answer = difference
        question = f"What is the difference between {month1} and {month2}?"
        count = add_question(result, count, "difference_calculation", question, answer, answer, [month1, month2])


        month1 = "February"
        month2 = "May"
        answer = "Yes" if data[month1] > data[month2] else "No"
        question = f"Is {month1} greater than {month2}?"
        count = add_question(result, count, "pairwise_comparison", question, answer, answer, [month1, month2])


        ranking = sorted(categories, key=lambda month: data[month], reverse=True)
        answer = ranking
        question = "Arrange the months in descending order of values."
        count = add_question(result, count, "ranking", question, answer, answer, categories)


        changes = []
        for i in range(len(categories) - 1):

            change = data[categories[i + 1]] - data[categories[i]]
            changes.append({
                "From": categories[i],
                "To": categories[i + 1],
                "Change": change
            })

        max_increase = max(item["Change"] for item in changes)

        if max_increase > 0:
            increase_pairs = [f'{item["From"]} to {item["To"]}' for item in changes if item["Change"] == max_increase]
        else:
            increase_pairs = ["No increase occurred"]

        answer = increase_pairs
        question = "Between which consecutive months did the largest increase occur?"
        count = add_question(result, count, "maximum_increase", question, answer, answer, categories)


        min_change = min(item["Change"] for item in changes)

        if min_change < 0:
            decrease_pairs = [f'{item["From"]} to {item["To"]}' for item in changes if item["Change"] == min_change]
        else:
            decrease_pairs = ["No decrease occurred"]

        answer = decrease_pairs
        question = "Between which consecutive months did the largest decrease occur?"
        count = add_question(result, count, "maximum_decrease", question, answer, answer, categories)


        first_month = categories[0]
        last_month = categories[-1]

        if data[last_month] > data[first_month]:
            trend = "Increased"
        elif data[last_month] < data[first_month]:
            trend = "Decreased"
        else:
            trend = "Remained the same"

        answer = trend
        question = f"Did the value increase or decrease from {first_month} to {last_month}?"
        count = add_question(result, count, "overall_trend", question, answer, answer, [first_month, last_month])


        assert len(result["Questions"]) == 9

        question_ids = [q["Question ID"] for q in result["Questions"]]
        assert len(question_ids) == len(set(question_ids))

        for q in result["Questions"]:
            assert q["Answer"] == q["Ground Truth Value"]
            assert all(category in categories for category in q["Referenced Categories"])

        output_path = os.path.join(output_folder_questions, f"{image_id}_questions.json")

        with open(output_path, "w") as file:
            json.dump(result, file, indent=4)

print("Complete")
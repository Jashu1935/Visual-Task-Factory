import os
import json

saved_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\pie_charts\metadata"
saved_folder_image = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\pie_charts\images"
output_folder_questions = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\pie_charts\questions"
os.makedirs(output_folder_questions, exist_ok=True)

expected_categories = ["Food", "Transport", "Housing", "Education", "Healthcare"]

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
        percentages = metadata["Percentages"]

        categories = list(data.keys())

        result = {
            "Image ID": image_id,
            "Questions": []
        }

        count = 1


        max_value = max(data.values())
        highest_categories = [category for category in categories if data[category] == max_value]
        answer = highest_categories
        question = "Which category has the largest contribution?"
        count = add_question(result, count, "maximum_identification", question, answer, answer, categories)


        min_value = min(data.values())
        lowest_categories = [category for category in categories if data[category] == min_value]
        answer = lowest_categories
        question = "Which category has the smallest contribution?"
        count = add_question(result, count, "minimum_identification", question, answer, answer, categories)


        selected_categories = ["Food", "Transport"]

        for category in selected_categories:

            answer = data[category]
            question = f"What is the value of {category}?"
            count = add_question(result, count, "value_retrieval", question, answer, answer, [category])


        selected_categories = ["Food", "Housing"]

        for category in selected_categories:

            answer = percentages[category]
            question = f"What percentage does {category} contribute?"
            count = add_question(result, count, "percentage_retrieval", question, answer, answer, [category])


        category_pairs = [("Food", "Housing"), ("Transport", "Education")]

        for category1, category2 in category_pairs:

            difference = abs(data[category1] - data[category2])
            answer = difference
            question = (f"What is the difference between " f"{category1} and {category2}?")
            count = add_question(result, count, "difference_calculation", question, answer, answer, [category1, category2])


        category_pairs = [("Transport", "Education"), ("Food", "Healthcare")]

        for category1, category2 in category_pairs:

            answer = ("Yes" if data[category1] > data[category2] else "No")
            question = (f"Does {category1} contribute more than {category2}?")
            count = add_question(result, count, "pairwise_comparison", question, answer, answer, [category1, category2])


        ranking = sorted(categories, key=lambda category: data[category], reverse=True)
        answer = ranking
        question = ("Arrange the categories in descending order of contribution.")
        count = add_question(result, count, "ranking", question, answer, answer, categories)


        total_value = sum(data.values())
        answer = total_value
        question = "What is the total value represented by the pie chart?"
        count = add_question(result, count, "total_calculation", question, answer, answer, categories)


        category_pairs = [("Food", "Healthcare"), ("Housing", "Transport")]

        for category1, category2 in category_pairs:

            difference = round(abs(percentages[category1] - percentages[category2]), 2)
            answer = difference
            question = (f"What is the absolute percentage-point difference " f"between {category1} and {category2}?")
            count = add_question(result, count, "percentage_comparison", question, answer, answer, [category1, category2])


        category_pairs = [("Food", "Transport"), ("Housing", "Education")]

        for category1, category2 in category_pairs:

            combined_percentage = round(percentages[category1] + percentages[category2], 2)
            answer = combined_percentage
            question = (f"What is the combined percentage contribution " f"of {category1} and {category2}?")
            count = add_question(result, count, "combined_contribution", question, answer, answer, [category1, category2])


        assert len(result["Questions"]) == 16

        question_ids = [q["Question ID"] for q in result["Questions"]]
        assert len(question_ids) == len(set(question_ids))

        for q in result["Questions"]:
            assert q["Answer"] == q["Ground Truth Value"]
            assert all(category in categories for category in q["Referenced Categories"])

        output_path = os.path.join(output_folder_questions, f"{image_id}_questions.json")

        with open(output_path, "w") as file:
            json.dump(result, file, indent=4)
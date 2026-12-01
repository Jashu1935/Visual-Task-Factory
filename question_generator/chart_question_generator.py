import os
import json

saved_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\charts\metadata"
output_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\charts\questions"
os.makedirs(output_folder_metadata,exist_ok=True)

for filename in os.listdir(saved_folder_metadata):
    if filename.endswith(".json"):


        file_path = os.path.join(saved_folder_metadata,filename)

        with open(file_path, 'r') as file:
            metadata = json.load(file)

        data = metadata["Original_Data"]
        max_value = max(data.values())
        min_value = min(data.values())
        highest_categories = [cat for cat in data.keys() if data[cat] == max_value]
        lowest_categories = [cat for cat in data.keys() if data[cat] == min_value]

        image_id = os.path.splitext(filename)[0]



        result = {
            "Image ID": image_id,
            "Questions":[
                {
                    "Question ID": f"Q001",
                    "Question Type": "maximum_identification",
                    "Question": "Which category or categories have the highest value?",
                    "Answer": highest_categories,
                    "Ground Truth Value": max_value
                },

                {
                    "Question ID": f"Q002",
                    "Question Type": "minimum_identification",
                    "Question": "Which category or categories have the lowest value?",
                    "Answer": lowest_categories,
                    "Ground Truth Value": min_value
                },
            ]
        }

        count = 3
        for category, value in data.items():
            result["Questions"].append(
                {
                    "Question ID": f"Q{count:03d}",
                    "Question Type": "value_retrieval",
                    "Question": f"What is the value of {category}?",
                    "Answer": value,
                    "Ground Truth Value": value
                }
            )
            count += 1

        categories = list(data.keys())

        for i in range(len(categories)):
            for j in range(i+1,len(categories)):

                cat1 = categories[i]
                cat2 = categories[j]

                val1 = data[cat1]
                val2 = data[cat2]

                result["Questions"].append({
                    "Question ID": f"Q{count:03d}",
                    "Question Type": "comparison",
                    "Question": f"Is {cat1} greater than or equal to {cat2}?",
                    "Answer": val1 >= val2,
                    "Ground Truth Value": {
                        cat1: val1,
                        cat2: val2
                    }
                })

                count += 1

                difference = abs(val1 - val2)

                result["Questions"].append({
                    "Question ID": f"Q{count:03d}",
                    "Question Type": "difference_calculation",
                    "Question": f"What is the difference between {cat1} and {cat2}?",
                    "Answer": difference,
                    "Ground Truth Value": difference
                })

                count += 1

        rank_cats = sorted(data,key=data.get,reverse=True)
        result["Questions"].append(
            {
                "Question ID": f"Q{count:03d}",
                "Question Type": "ranking",
                "Question": "Arrange the categories in descending order of their values.",
                "Answer": rank_cats,
                "Ground Truth Value": {cat: data[cat] for cat in rank_cats}
            }
        )

        with open(os.path.join(output_folder_metadata, image_id + "_questions.json"), 'w') as file:
            json.dump(result,file,indent=4)
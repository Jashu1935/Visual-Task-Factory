import os
import json

saved_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\shapes\metadata"
output_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\shapes\questions"

os.makedirs(output_folder_metadata,exist_ok=True)

for filename in os.listdir(saved_folder_metadata):
    if filename.endswith(".json"):
        file_path = os.path.join(saved_folder_metadata,filename)

        with open(file_path, 'r') as file:
            metadata = json.load(file)

        image_id = metadata["Image ID"]

        shapes = list(metadata["Shape Counts"].keys())
        colors = list(metadata["Color Counts"].keys())

        result = {
            "Image ID": image_id,
            "Questions": []
        }

        count = 1
        for i in shapes:
            result["Questions"].append({
                "Question ID": f"Q{count:03d}",
                "Question Type": "shape_counting",
                "Question": f"How many {i}s are present?",
                "Answer": metadata["Shape Counts"][i],
                "Ground Truth Value": metadata["Shape Counts"][i]
            })
            count += 1

        for i in colors:
            result["Questions"].append({
                "Question ID": f"Q{count:03d}",
                "Question Type": "color_counting",
                "Question": f"How many {i} shapes are present?",
                "Answer": metadata["Color Counts"][i],
                "Ground Truth Value": metadata["Color Counts"][i]
            })
            count += 1

        result["Questions"].append({
            "Question ID": f"Q{count:03d}",
            "Question Type": "shapes_identification",
            "Question": "Which shapes are present?",
            "Answer": [i for i in metadata["Shape Counts"].keys() if metadata["Shape Counts"][i] != 0],
            "Ground Truth Value": [i for i in metadata["Shape Counts"].keys() if metadata["Shape Counts"][i] != 0]
        })
        count += 1

        freq_shape = []
        freq_shape_count = metadata["Shape Counts"][max(metadata["Shape Counts"],key=metadata["Shape Counts"].get)]
        for i in metadata["Shape Counts"].keys():
            if metadata["Shape Counts"][i] == freq_shape_count:
                freq_shape.append(i)

        result["Questions"].append({
            "Question ID": f"Q{count:03d}",
            "Question Type": "most_frequent_shape",
            "Question": "Which shape appears most frequently?",
            "Answer": freq_shape,
            "Ground Truth Value": freq_shape
        })
        count += 1

        all_shape_count = 0
        for i in metadata["Shape Counts"].keys():
            all_shape_count += metadata["Shape Counts"][i]

        result["Questions"].append({
            "Question ID": f"Q{count:03d}",
            "Question Type": "total_shape_counting",
            "Question": "How many shapes are present altogether?",
            "Answer": all_shape_count,
            "Ground Truth Value": all_shape_count
        })
        count += 1

    

        with open(os.path.join(output_folder_metadata, f"{image_id}_questions.json"), 'w') as file:
            json.dump(result,file,indent=4)
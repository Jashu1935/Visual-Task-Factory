import os
import random
import json
import matplotlib.pyplot as plt

output_folder_image = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\pie_charts\images"
output_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\pie_charts\metadata"
os.makedirs(output_folder_image, exist_ok=True)
os.makedirs(output_folder_metadata, exist_ok=True)

random_seed = 1

categories = ["Food", "Transport", "Housing", "Education", "Healthcare"]
colors = ["red", "blue", "green", "orange", "purple"]

for image_count in range(int(input("Enter no.of images needed: \n"))):

    seed = random_seed + image_count
    rng = random.Random(seed)
    values = [rng.randint(10, 100) for i in range(5)]

    data = dict(zip(categories, values))
    total_value = sum(data.values())

    percentages = {category: round((value / total_value) * 100, 2) for category, value in data.items()}

    max_value = max(data.values())
    min_value = min(data.values())
    highest_categories = [category for category in categories if data[category] == max_value]
    lowest_categories = [category for category in categories if data[category] == min_value]

    image_id = f"PC_{image_count:03d}"

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.pie(values, labels=categories, colors=colors, autopct="%1.1f%%", startangle=90)
    ax.set_title("Category-wise Distribution")
    ax.axis("equal")

    image_filename = f"{image_id}.png"
    image_path = os.path.join(output_folder_image, image_filename)
    plt.savefig(image_path, bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "Image ID": image_id,
        "Random Seed": seed,
        "Total Categories": len(categories),
        "Data": data,
        "Total Value": total_value,
        "Percentages": percentages,
        "Maximum Value": max_value,
        "Minimum Value": min_value,
        "Highest Categories": highest_categories,
        "Lowest Categories": lowest_categories,
        "Image Filename": image_filename
    }

    assert len(data) == 5
    assert len(values) == 5
    assert all(10 <= value <= 100 for value in values)
    assert total_value == sum(values)
    assert abs(sum(percentages.values()) - 100) <= 0.05
    assert all(data[category] == max_value for category in highest_categories)
    assert all(data[category] == min_value for category in lowest_categories)

    metadata_path = os.path.join(output_folder_metadata, f"{image_id}.json")

    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)

print("Complete")
import os
import random
import json
import matplotlib.pyplot as plt

output_folder_image = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\line_charts\images"
output_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\line_charts\metadata"
os.makedirs(output_folder_image, exist_ok=True)
os.makedirs(output_folder_metadata, exist_ok=True)

random_seed = 1

categories = ["January", "February", "March", "April", "May", "June"]

for image_count in range(int(input("Enter no.of images needed: \n"))):

    seed = random_seed + image_count
    rng = random.Random(seed)
    values = [rng.randint(10, 100) for i in range(6)]
    data = dict(zip(categories, values))

    max_value = max(data.values())
    min_value = min(data.values())
    highest_category = [month for  month in categories if data[month] == max_value]
    lowest_category = [month for  month in categories if data[month] == min_value]

    image_id = f"LC_{image_count:03d}"

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(categories, values, marker="o", linewidth=2, markersize=7)
    ax.set_title("Monthly Values")
    ax.set_xlabel("Month")
    ax.set_ylabel("Value")
    ax.set_ylim(0, 110)
    ax.grid(True)
    plt.xticks(rotation=30)

    plt.savefig(os.path.join(output_folder_image, f"{image_id}.png"), bbox_inches="tight")
    plt.close(fig)

    metadata = {
        "Image ID": image_id,
        "Random Seed": seed,
        "Total Categories": len(categories),
        "Data": data,
        "Maximum Value": max_value,
        "Minimum Value": min_value,
        "Highest Category": highest_category,
        "Lowest Category": lowest_category,
        "Image Filename": f"{image_id}.png",
    }

    assert len(data) == 6
    assert len(values) == 6
    assert all(10 <= value <= 100 for value in values)
    assert max_value == max(values)
    assert min_value == min(values)

    with open(os.path.join(output_folder_metadata, f"{image_id}.json"), "w") as file:
        json.dump(metadata, file, indent=4)

print("Complete")
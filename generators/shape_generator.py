import os
import random
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon

output_folder_image = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\shapes\images"
output_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\shapes\metadata"

os.makedirs(output_folder_image,exist_ok=True)
os.makedirs(output_folder_metadata,exist_ok=True)

random_seed = 1

types = ["circle", "square", "triangle"]
colors = ["red", "green", "blue"]

positions = [
    (1.5, 2), (4, 2), (6.5, 2), (9, 2),
    (1.5, 5), (4, 5), (6.5, 5), (9, 5),
    (1.5, 8), (4, 8), (6.5, 8), (9, 8)
]

for image_count in range(int(input("Enter no.of images needed: \n"))):

    rng = random.Random(image_count + random_seed)
    select_positions = rng.sample(positions, rng.randint(6,12))

    records = []

    fig, ax = plt.subplots(figsize=(8,8))

    for x, y in select_positions:

        shape = rng.choice(types)
        color = rng.choice(colors)

        if shape == "circle":
            patch = Circle((x , y), 0.65, facecolor=color, edgecolor="black")
        elif shape == "square":
            patch = Rectangle((x - 0.65 , y - 0.65), 1.3, 1.3, facecolor=color, edgecolor="black")
        else:
            patch = Polygon([(x , y + 0.75), (x - 0.75 , y - 0.65), (x + 0.75 , y - 0.65)], facecolor=color, edgecolor="black")

        ax.add_patch(patch)

        records.append({
            "Shape": shape,
            "Color": color, 
            "Position": [x,y]
        })

    image_id = f"shape_{image_count:03d}"

    ax.set_xlim(0,10.5)
    ax.set_ylim(0,10)
    ax.set_aspect("equal")
    ax.axis("off")

    plt.savefig(os.path.join(output_folder_image, f"{image_id}.png"), bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    metadata = {
        "Image ID": image_id,
        "Random Seed": random_seed + image_count,
        "Total Shapes": len(records),
        "Shapes": records
    }

    shape_counts = {shape: 0 for shape in types}
    color_counts = {color: 0 for color in colors}

    for i in metadata["Shapes"]:
        shape_counts[i["Shape"]] += 1
        color_counts[i["Color"]] += 1

    assert sum(shape_counts.values()) == len(records)
    assert sum(color_counts.values()) == len(records)

    metadata["Shape Counts"] = shape_counts
    metadata["Color Counts"] = color_counts

    with open(os.path.join(output_folder_metadata, f"{image_id}.json"), 'w') as file:
        json.dump(metadata, file, indent=4)

print("Complete")
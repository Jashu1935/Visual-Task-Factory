import os
import random
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon
from itertools import product

output_folder_image = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\spatial\images"
output_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\spatial\metadata"

os.makedirs(output_folder_image,exist_ok=True)
os.makedirs(output_folder_metadata,exist_ok=True)

random_seed = 1

types = ["circle", "triangle", "square"]
colors = ["red", "blue", "green"]

positions = [
    (1.5, 2), (4, 2), (6.5, 2), (9, 2),
    (1.5, 5), (4, 5), (6.5, 5), (9, 5),
    (1.5, 8), (4, 8), (6.5, 8), (9, 8)
]

combinations = list(product(types, colors))



for image_count in range(int(input("Enter no.of images needed : \n"))):

    rng = random.Random(random_seed + image_count)
    rng_int = rng.randint(6,9)
    selected_positions = rng.sample(positions, rng_int)
    selected_combos = rng.sample(combinations, rng_int)

    object_ids = {}
    temp_count = 1
    for i in selected_combos:
        object_ids[i] = f"O{temp_count:03d}"
        temp_count += 1

    records = []

    fig, ax = plt.subplots(figsize=(8,8))

    for i in range(len(selected_combos)):
        shape = selected_combos[i][0]
        color = selected_combos[i][1]
        px = selected_positions[i][0]
        py = selected_positions[i][1]

        if shape == "circle":
            patch = Circle((px , py), 0.65, facecolor=color, edgecolor="black")
        elif shape == "square":
            patch = Rectangle((px - 0.65 , py - 0.65), 1.3, 1.3, facecolor=color, edgecolor="black")
        else:
            patch = Polygon([(px , py + 0.75), (px - 0.75 , py - 0.65), (px + 0.75 , py - 0.65)], facecolor=color, edgecolor="black")

        ax.add_patch(patch)
        
        records.append({
            "Object ID": object_ids[(shape,color)],
            "Shape": shape,
            "Color": color, 
            "Position": {
                "X": px,
                "Y": py
            }
        })

    assert 6 <= len(records) <= 9
    assert len(set(record["Object ID"] for record in records)) == len(records)
    assert len(set((record["Shape"], record["Color"]) for record in records)) == len(records)

    image_id = f"spatial_{image_count:03d}"

    ax.set_xlim(0,10.5)
    ax.set_ylim(0,10)
    ax.set_aspect("equal")
    ax.axis("off")

    plt.savefig(os.path.join(output_folder_image, f"{image_id}.png"), bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    metadata = {
        "Image ID": image_id,
        "Random Seed": random_seed + image_count,
        "Total Objects": len(records),
        "Objects": records
    }

    with open(os.path.join(output_folder_metadata, f"{image_id}.json"), 'w') as file:
        json.dump(metadata,file,indent=4)
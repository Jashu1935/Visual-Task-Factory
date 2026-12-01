import matplotlib.pyplot as plt
import random
import json
import os

output_folder_image = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\charts\images"
output_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\charts\metadata"

os.makedirs(output_folder_image,exist_ok=True)
os.makedirs(output_folder_metadata,exist_ok=True)

random_seed = 1
random.seed(random_seed)

for image_count in range(int(input("Enter no.of images requried: \n"))):
    labels = ['Alpha', 'Beta', 'Gamma', 'Delta']
    data = {}
    for i in labels:
        data[i] = random.randint(10,100)

    categories = list(data.keys())
    values = list(data.values())

    plt.figure()
    bars = plt.bar(categories,values)
    plt.title('Category Wise Random Values')
    plt.xlabel('Category')
    plt.ylabel('Values')
    plt.bar_label(bars,values)
    plt.savefig(os.path.join(output_folder_image, f'chart_{image_count:03d}.png'))
    plt.close()

    max_value = max(data.values())
    min_value = min(data.values())
    Highest_Category = [cat for cat in data.keys() if data[cat] == max_value]
    Lowest_Category = [cat for cat in data.keys() if data[cat] == min_value]

    result = {
        "Image ID": f"chart_{image_count:03d}",
        "Original_Data": data,
        "Random Seed": random_seed,
        "Analysis": {
            "Max Value": max_value,
            "Min Value": min_value,
            "Highest Category": Highest_Category,
            "Lowest Category": Lowest_Category
        }
    }

    with open(os.path.join(output_folder_metadata, f'chart_{image_count:03d}.json'), "w") as file:
        json.dump(result,file,indent=4)
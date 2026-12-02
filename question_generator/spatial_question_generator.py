import os
import json
import math
import random

saved_folder_metadata = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\spatial\metadata"
output_folder_questions = r"C:\Users\jashw\OneDrive\Desktop\Visual Task Factory\Visual-Task-Factory\dataset\spatial\questions"
os.makedirs(output_folder_questions, exist_ok=True)

def get_left_objects(reference_object, objects):

    reference_x = reference_object["Position"]["X"]
    left_objects = []

    for obj in objects:
        if obj["Object ID"] == reference_object["Object ID"]:
            continue

        if obj["Position"]["X"] < reference_x:
            left_objects.append(obj)

    return left_objects

def get_right_objects(reference_object, objects):

    reference_x = reference_object["Position"]["X"]
    right_objects = []

    for obj in objects:
        if obj["Object ID"] == reference_object["Object ID"]:
            continue

        if obj["Position"]["X"] > reference_x:
            right_objects.append(obj)

    return right_objects


def get_above_objects(reference_object, objects):

    reference_y = reference_object["Position"]["Y"]
    above_objects = []

    for obj in objects:
        if obj["Object ID"] == reference_object["Object ID"]:
            continue

        if obj["Position"]["Y"] > reference_y:
            above_objects.append(obj)

    return above_objects


def get_below_objects(reference_object, objects):

    reference_y = reference_object["Position"]["Y"]
    below_objects = []

    for obj in objects:
        if obj["Object ID"] == reference_object["Object ID"]:
            continue

        if obj["Position"]["Y"] < reference_y:
            below_objects.append(obj)

    return below_objects


def get_distance(object1, object2):

    x1 = object1["Position"]["X"]
    y1 = object1["Position"]["Y"]

    x2 = object2["Position"]["X"]
    y2 = object2["Position"]["Y"]

    distance = math.sqrt((x2-x1)**2 + (y2-y1)**2)

    return distance


def get_description(obj):

    return f'{obj["Color"].capitalize()} {obj["Shape"]}'


def get_between_objects(object1, object2, objects):

    x1 = object1["Position"]["X"]
    y1 = object1["Position"]["Y"]

    x2 = object2["Position"]["X"]
    y2 = object2["Position"]["Y"]

    dx = x2 - x1
    dy = y2 - y1

    between_objects = []

    for obj in objects:

        if obj["Object ID"] in [object1["Object ID"], object2["Object ID"]]:
            continue

        x = obj["Position"]["X"]
        y = obj["Position"]["Y"]

        cross_product = dx * (y-y1) - dy * (x-x1)
        dot_product = (x-x1)*dx + (y-y1)*dy
        length_squared = dx**2 + dy**2

        if length_squared == 0:
            continue

        if abs(cross_product) < 0.000001 and 0 < dot_product < length_squared:
            between_objects.append(obj)

    return between_objects


def add_question(result, count, question_type, question, answer, ground_truth):

    result["Questions"].append({
        "Question ID": f"Q{count:03d}",
        "Question Type": question_type,
        "Question": question,
        "Answer": answer,
        "Ground Truth Value": ground_truth
    })

    return count + 1


for filename in os.listdir(saved_folder_metadata):
    if filename.endswith(".json"):
        file_path = os.path.join(saved_folder_metadata, filename)

        with open(file_path, 'r') as file:
            metadata = json.load(file)

        image_id = metadata["Image ID"]
        objects = metadata["Objects"]

        result = {
            "Image ID": image_id,
            "Questions": []
        }

        count = 1

        rng = random.Random(metadata["Random Seed"])

        horizontal_candidates = []

        for reference in objects:

            left_objects = get_left_objects(reference, objects)
            right_objects = get_right_objects(reference, objects)

            # if left_objects:
            #     nearest_left = max(left_objects, key=lambda obj: obj["Position"]["X"])
            #     horizontal_candidates.append((reference, nearest_left, "left"))

            # if right_objects:
            #     nearest_right = min(right_objects, key=lambda obj: obj["Position"]["X"])
            #     horizontal_candidates.append((reference, nearest_right, "right"))

            same_row_left = [obj for obj in left_objects if obj["Position"]["Y"] == reference["Position"]["Y"]]
            same_row_right = [obj for obj in right_objects if obj["Position"]["Y"] == reference["Position"]["Y"]]

            if same_row_left:
                nearest_left = max(same_row_left, key=lambda obj: obj["Position"]["X"])
                horizontal_candidates.append((reference, nearest_left, "left"))

            if same_row_right:
                nearest_right = min(same_row_right, key=lambda obj: obj["Position"]["X"])
                horizontal_candidates.append((reference, nearest_right, "right"))

        rng.shuffle(horizontal_candidates)

        for reference, target, direction in horizontal_candidates[:4]:

            if direction == "left":
                question = f'Which object is immediately to the left of the {get_description(reference)}?'
            else:
                question = f'Which object is immediately to the right of the {get_description(reference)}?'

            answer = get_description(target)
            count = add_question(result, count, "left_right", question, answer, target["Object ID"])

        vertical_candidates = []

        for reference in objects:
            above_objects = get_above_objects(reference, objects)
            below_objects = get_below_objects(reference, objects)

            # if above_objects:
            #     nearest_above = min(above_objects, key=lambda obj: obj["Position"]["Y"])
            #     vertical_candidates.append((reference, nearest_above, "above"))

            # if below_objects:
            #     nearest_below = max(below_objects, key=lambda obj: obj["Position"]["Y"])
            #     vertical_candidates.append((reference, nearest_below, "below"))

            same_column_above = [obj for obj in above_objects if obj["Position"]["X"] == reference["Position"]["X"]]
            same_column_below = [obj for obj in below_objects if obj["Position"]["X"] == reference["Position"]["X"]]

            if same_column_above:
                nearest_above = min(same_column_above, key=lambda obj: obj["Position"]["Y"])
                vertical_candidates.append((reference, nearest_above, "above"))

            if same_column_below:
                nearest_below = max(same_column_below, key=lambda obj: obj["Position"]["Y"])
                vertical_candidates.append((reference, nearest_below, "below"))

        rng.shuffle(vertical_candidates)

        for reference, target, direction in vertical_candidates[:4]:

            if direction == "above":
                question = f'Which object is immediately above the {get_description(reference)}?'
            else:
                question = f'Which object is immediately below the {get_description(reference)}?'

            answer = get_description(target)
            count = add_question(result, count, "above_below", question, answer, target["Object ID"])

        nearest_candidates = []

        # for reference in objects:

        #     other_objects = [obj for obj in objects if obj["Object ID"] != reference["Object ID"]]

        #     if other_objects:
        #         nearest = min(other_objects, key=lambda obj: get_distance(reference, obj))
        #         nearest_candidates.append((reference, nearest))

        for reference in objects:
        
            other_objects = [obj for obj in objects if obj["Object ID"] != reference["Object ID"]]

            if other_objects:
                distances = [(obj, get_distance(reference, obj)) for obj in other_objects]
                minimum_distance = min(d for obj, d in distances)
                nearest_objects = [obj for obj, d in distances if math.isclose(d, minimum_distance)]

                if len(nearest_objects) == 1:
                    nearest_candidates.append((reference, nearest_objects[0]))

        rng.shuffle(nearest_candidates)

        for reference, target in nearest_candidates[:3]:

            question = f'Which object is closest to the {get_description(reference)}?'
            answer = get_description(target)
            count = add_question(result, count, "nearest_object", question, answer, target["Object ID"])

        farthest_candidates = []

        # for reference in objects:

        #     other_objects = [obj for obj in objects if obj["Object ID"] != reference["Object ID"]]

        #     if other_objects:

        #         farthest = max(other_objects, key=lambda obj: get_distance(reference, obj))
        #         farthest_candidates.append((reference, farthest))

        for reference in objects:
        
            other_objects = [obj for obj in objects if obj["Object ID"] != reference["Object ID"]]

            if other_objects:
                distances = [(obj, get_distance(reference, obj)) for obj in other_objects]
                maximum_distance = max(d for obj, d in distances)
                farthest_objects = [obj for obj, d in distances if math.isclose(d, maximum_distance)]

                if len(farthest_objects) == 1:
                    farthest_candidates.append((reference, farthest_objects[0]))

        rng.shuffle(farthest_candidates)

        for reference, target in farthest_candidates[:3]:

            question = f'Which object is farthest from the {get_description(reference)}?'
            answer = get_description(target)
            count = add_question(result, count, "farthest_object", question, answer, target["Object ID"])

        relative_candidates = []

        # for reference in objects:

        #     reference_x = reference["Position"]["X"]
        #     reference_y = reference["Position"]["Y"]

        #     for target in objects:

        #         if target["Object ID"] == reference["Object ID"]:
        #             continue

        #         target_x = target["Position"]["X"]
        #         target_y = target["Position"]["Y"]

        #         if target_x != reference_x and target_y != reference_y:

        #             if target_x > reference_x and target_y > reference_y:
        #                 direction = "above and to the right"
        #             elif target_x < reference_x and target_y > reference_y:
        #                 direction = "above and to the left"
        #             elif target_x > reference_x and target_y < reference_y:
        #                 direction = "below and to the right"
        #             else:
        #                 direction = "below and to the left"

        #             relative_candidates.append((reference, target, direction))

        # rng.shuffle(relative_candidates)
        
        # for reference, target, direction in relative_candidates[:4]:

        #     question = f'Which object is {direction} of the {get_description(reference)}?'
        #     answer = get_description(target)
        #     count = add_question(result, count, "relative_spatial", question, answer, target["Object ID"])

        for reference in objects:
        
            reference_x = reference["Position"]["X"]
            reference_y = reference["Position"]["Y"]

            direction_groups = {
                "above and to the right": [],
                "above and to the left": [],
                "below and to the right": [],
                "below and to the left": []
            }

            for target in objects:

                if target["Object ID"] == reference["Object ID"]:
                    continue

                target_x = target["Position"]["X"]
                target_y = target["Position"]["Y"]

                if target_x > reference_x and target_y > reference_y:
                    direction_groups["above and to the right"].append(target)
                elif target_x < reference_x and target_y > reference_y:
                    direction_groups["above and to the left"].append(target)
                elif target_x > reference_x and target_y < reference_y:
                    direction_groups["below and to the right"].append(target)
                elif target_x < reference_x and target_y < reference_y:
                    direction_groups["below and to the left"].append(target)

            for direction, targets in direction_groups.items():

                if len(targets) == 1:
                    relative_candidates.append((reference, targets[0], direction))

        rng.shuffle(relative_candidates)

        for reference, target, direction in relative_candidates[:4]:

            question = f'Which object is {direction} of the {get_description(reference)}?'
            answer = get_description(target)
            count = add_question(result, count, "relative_spatial", question, answer, target["Object ID"])

        between_candidates = []

        for i in range(len(objects)):
            for j in range(i+1, len(objects)):

                object1 = objects[i]
                object2 = objects[j]

                between_objects = get_between_objects(object1, object2, objects)

                # for target in between_objects:
                #     between_candidates.append((object1, object2, target))

                if len(between_objects) == 1:
                    between_candidates.append((object1, object2, between_objects[0]))

        rng.shuffle(between_candidates)

        used_targets = set()

        for object1, object2, target in between_candidates:

            if len([q for q in result["Questions"] if q["Question Type"] == "between"]) >= 3:
                break

            if target["Object ID"] in used_targets:
                continue

            question = (f'Which object is between the ' f'{get_description(object1)} and ' f'{get_description(object2)}?')
            answer = get_description(target)
            count = add_question(result, count, "between", question, answer, target["Object ID"])
            used_targets.add(target["Object ID"])

        counting_candidates = []

        for reference in objects:

            left_objects = get_left_objects(reference, objects)
            right_objects = get_right_objects(reference, objects)
            above_objects = get_above_objects(reference, objects)
            below_objects = get_below_objects(reference, objects)

            counting_candidates.append((reference, "left", left_objects))
            counting_candidates.append((reference, "right", right_objects))
            counting_candidates.append((reference, "above", above_objects))
            counting_candidates.append((reference, "below", below_objects))

        counting_candidates = [candidate for candidate in counting_candidates if len(candidate[2]) > 0]
        rng.shuffle(counting_candidates)

        for reference, direction, matching_objects in counting_candidates[:3]:

            question = f'How many objects are to the {direction} of the {get_description(reference)}?'
            answer = len(matching_objects)
            count = add_question(result, count, "spatial_counting", question, answer, answer)

        assert len(result["Questions"]) <= 24

        question_ids = [q["Question ID"] for q in result["Questions"]]
        assert len(question_ids) == len(set(question_ids))

        output_path = os.path.join(output_folder_questions, f"{image_id}_questions.json")

        with open(output_path, 'w') as file:
            json.dump(result, file, indent=4)


print("Complete")
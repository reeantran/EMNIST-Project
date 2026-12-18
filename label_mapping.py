import os

def load_emnist_mapping():

    mapping_path = os.path.join(
        "data",
        "EMNIST",
        "raw",
        "emnist-balanced-mapping.txt"
    )

    label_map = {}

    with open(mapping_path, "r") as f:
        for line in f:
            label, ascii_code = line.split()
            label = int(label)
            ascii_code = int(ascii_code)

            label_map[label] = chr(ascii_code)

    return label_map


# load once when file is imported
label_map = load_emnist_mapping()


def label_to_char(label):
    return label_map[label]


def get_all_characters():
    return [label_map[i] for i in range(len(label_map))]
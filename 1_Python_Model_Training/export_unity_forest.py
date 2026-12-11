"""Export the trained scikit-learn forest to a compact Unity-readable binary.

asl labels and gen trees in binary format for unity """

from __future__ import annotations

import argparse
import pickle
import struct
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(__file__).parent / "model.pickle")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"X:\WorkspaceVariant\aslGuideAttempt\Assets\Plugins\Android\assets\asl_landmark_forest.bin"),
    )
    args = parser.parse_args()

    # This file is a trusted Python pickle, not the file Unity will consume.
    with args.model.open("rb") as stream:
        payload = pickle.load(stream)
    model = payload["model"]
    classes = [str(c) for c in model.classes_]
    # The C# inference code must use the same fixed 42-value feature order as Python.
    if len(classes) > 255 or payload.get("feature_count") != 42:
        raise ValueError("Expected a 42-feature model with at most 255 classes.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as out:
        # Binary contract (little-endian numbers): 4-byte magic "ASLF", then
        # a uint16 class count and each UTF-8 label prefixed by a uint16 byte length.
        # This is a new compact representation; Unity cannot load model.pickle itself.
        out.write(b"ASLF")
        out.write(struct.pack("<H", len(classes)))
        for label in classes:
            encoded = label.encode("utf-8")
            out.write(struct.pack("<H", len(encoded)))
            out.write(encoded)
        # Store a uint32 tree count, followed by each tree in scikit-learn node order.
        out.write(struct.pack("<I", len(model.estimators_)))

        for estimator in model.estimators_:
            tree = estimator.tree_
            out.write(struct.pack("<I", tree.node_count))
            # Each node starts with feature, threshold, left child, right child.
            # A negative feature marks a leaf; its class vote counts are normalized
            # into probabilities and written sparsely as (class-index, float) pairs.
            values = tree.value[:, 0, :]
            for node in range(tree.node_count):
                feature = int(tree.feature[node])
                if feature < 0:
                    # Leaf record: common node fields, then a byte count and class probabilities.
                    out.write(struct.pack("<ifii", -1, float(tree.threshold[node]), -1, -1))
                    counts = values[node]
                    total = float(counts.sum())
                    nonzero = [i for i, value in enumerate(counts) if value > 0]
                    out.write(struct.pack("<B", len(nonzero)))
                    for class_index in nonzero:
                        out.write(struct.pack("<Bf", class_index, float(counts[class_index] / total)))
                else:
                    # Split record: common fields plus a reserved zero byte.
                    # The Unity reader must consume this exact layout and traverse the
                    # stored child indices using the corresponding feature/threshold.
                    out.write(
                        struct.pack(
                            "<ifiiB",
                            feature,
                            float(tree.threshold[node]),
                            int(tree.children_left[node]),
                            int(tree.children_right[node]),
                            0,
                        )
                    )
    print(f"Exported {len(model.estimators_)} trees and {len(classes)} classes to {args.output.resolve()}")


if __name__ == "__main__":
    main()

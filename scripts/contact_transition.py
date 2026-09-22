"""Metrics for timing gripper open-to-close commands in Lift trajectories."""


def extract_close_transitions(gripper):
    """Return frame indices for gripper commands that change from open (0) to close (1)."""
    values = gripper.detach().reshape(-1).cpu().tolist()
    return [index for index in range(1, len(values)) if values[index - 1] == 0 and values[index] == 1]


def gripper_transition_f1(predicted_gripper, target_gripper, tolerance=1):
    """Compare 0->1 gripper transitions with greedy one-to-one frame matching.

    A prediction is a true positive only if an unused target transition lies
    within ``tolerance`` frames. The closest such target is used, preventing
    multiple predicted close commands from claiming the same demonstration
    transition.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")

    predicted = extract_close_transitions(predicted_gripper)
    target = extract_close_transitions(target_gripper)
    unmatched_target = set(target)
    matched_pairs = []

    for predicted_frame in predicted:
        candidates = [
            target_frame for target_frame in unmatched_target
            if abs(predicted_frame - target_frame) <= tolerance
        ]
        if candidates:
            target_frame = min(candidates, key=lambda frame: (abs(predicted_frame - frame), frame))
            unmatched_target.remove(target_frame)
            matched_pairs.append({"predicted_frame": predicted_frame, "target_frame": target_frame})

    true_positives = len(matched_pairs)
    false_positives = len(predicted) - true_positives
    false_negatives = len(target) - true_positives
    precision = true_positives / (true_positives + false_positives) if predicted else None
    recall = true_positives / (true_positives + false_negatives) if target else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "tolerance": int(tolerance),
        "predicted_transitions": predicted,
        "target_transitions": target,
        "matched_pairs": matched_pairs,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

def aggregate_transition_metrics(metrics):
    """Aggregate per-demo transition matches as micro precision, recall, and F1."""
    true_positives = sum(item["true_positives"] for item in metrics)
    false_positives = sum(item["false_positives"] for item in metrics)
    false_negatives = sum(item["false_negatives"] for item in metrics)
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else None
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else None
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "demos": len(metrics),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

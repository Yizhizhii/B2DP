"""Metrics for contact-augmented RoboMimic Lift trajectories."""


def close_contact_alignment(encoded_actions):
    """Measure P(contact[t + 1] = 1 | gripper_close[t]).

    ``encoded_actions`` ends with [gripper_open_score, gripper_close_score,
    contact_score]. The final time step cannot be compared because it has no
    following contact label. A trajectory with no comparable close command has
    an undefined (``None``) alignment rather than a vacuous score of one.
    """
    if encoded_actions.shape[-1] < 3:
        raise ValueError("encoded actions must end with gripper one-hot and contact")
    if encoded_actions.shape[-2] < 1:
        raise ValueError("encoded actions must contain at least one time step")

    action_tail = encoded_actions[..., -3:]
    gripper_closed = action_tail[..., :-1, :2].argmax(dim=-1) == 1
    next_contact = action_tail[..., 1:, 2] >= 0.5
    close_count = int(gripper_closed.sum().item())
    aligned_count = int((gripper_closed & next_contact).sum().item())
    comparable_count = int(gripper_closed.numel())

    return {
        "close_count": close_count,
        "aligned_count": aligned_count,
        "comparable_count": comparable_count,
        "alignment": aligned_count / close_count if close_count else None,
    }

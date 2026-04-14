"""Default hyperparameters for MPPI and evaluation."""

MPPI_DEFAULTS = {
    "K": 100,
    "H": 10,
    "sigma": 0.2,
    "temperature": 0.5,
    "action_dim": 4,
    "action_low": -1.0,
    "action_high": 1.0,
    "latency_budget_ms": 20.0,
}

RACING_COST_DEFAULTS = {
    "gate_progress_weight": 1.0,
    "gate_passage_bonus": 10.0,
    "next_gate_weight": 1.0,
    "follow_gate_weight": 0.35,
    "follow_passage_scale": 0.3,
    "velocity_alignment_weight": 0.3,
    "collision_weight": 50.0,
    "smoothness_weight": 0.1,
    "terminal_value_weight": 1.0,
    "collision_margin_m": 0.35,
}

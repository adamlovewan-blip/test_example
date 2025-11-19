"""CLI for printing the EqM experiment specification."""

from __future__ import annotations

from eqm_project.datasets import describe_dataset_catalog
from eqm_project.experiments import build_efficiency_experiments, build_multimodal_experiments
from eqm_project.models import build_default_model
from eqm_project.training import describe_training_schedule


def main() -> None:
    datasets = describe_dataset_catalog()
    base_dataset = datasets["base"]

    print("=== Stage 1: Training Configurations ===")
    for stage in describe_training_schedule(base_dataset).values():
        print(stage.describe())

    print("\n=== Model Summary ===")
    model = build_default_model()
    print(model.summary())

    print("\n=== Stage 2: Efficiency Experiments ===")
    for experiment in build_efficiency_experiments():
        print(experiment.describe())

    print("\n=== Stage 3: Multi-Modal Experiments ===")
    for experiment in build_multimodal_experiments():
        print(experiment.describe())


if __name__ == "__main__":
    main()

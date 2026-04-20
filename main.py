"""Entrypoint for local simulation demos."""

from __future__ import annotations

from pathlib import Path

from data.simulated_data import FaultType, RotatingSystemSimulator


def main() -> None:
    simulator = RotatingSystemSimulator()
    dataset = simulator.generate_dataframe(
        fault_type=FaultType.BEARING_FAILURE,
        severity=0.55,
    )

    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "simulated_rotating_system_data.csv"
    dataset.to_csv(output_path, index=False)

    print("Generated dataset:")
    print(f"  rows: {len(dataset)}")
    print(f"  output: {output_path}")
    print(dataset.head(5).to_string(index=False))


if __name__ == "__main__":
    main()

"""Run the full end-to-end V2 pipeline in one reproducible command."""

from src.data.prepare_data import prepare_airbnb_dataset
from src.models.baselines import train_baselines
from src.models.multimodal_net import train_multimodal_network
from src.uncertainty.conformal import run_conformal_and_deals


def main() -> None:
    prepare_airbnb_dataset()
    train_baselines()
    train_multimodal_network()
    run_conformal_and_deals()
    print("\nFull V2 pipeline completed cleanly.")


if __name__ == "__main__":
    main()
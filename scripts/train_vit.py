from vit_pipeline.config_loader import load_config
from vit_pipeline.train_vit_core import run_vit_training

def main() -> None:
    cfg = load_config("configs/train_vit.yaml")
    run_vit_training(cfg)

if __name__ == "__main__":
    main()

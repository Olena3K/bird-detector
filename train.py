import argparse
import shutil
from pathlib import Path
import yaml
from ultralytics import YOLO


def prepare_yaml(yaml_path: Path) -> Path:
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f) or {}

    # Anchor paths to the directory containing data.yaml so it works anywhere
    data_cfg["path"] = str(yaml_path.parent.resolve())
    data_cfg["nc"] = 1
    data_cfg["names"] = {0: "bird"}
    data_cfg.pop("test", None)

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False)

    return yaml_path.resolve()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO26n for bird detection."
    )
    parser.add_argument(
        "--data", type=str, default="data/data.yaml", help="Path to dataset YAML"
    )
    parser.add_argument(
        "--model", type=str, default="yolo26n.pt", help="Pretrained YOLO26 weights"
    )
    parser.add_argument(
        "--epochs", type=int, default=30, help="Number of training epochs"
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--project", type=str, default="runs/train", help="Output directory"
    )
    parser.add_argument("--name", type=str, default="yolo26n_bird", help="Run name")
    return parser.parse_args()


def main():
    args = parse_args()
    resolved_yaml = prepare_yaml(Path(args.data))

    model = YOLO(args.model)
    results = model.train(
        data=str(resolved_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
    )

    best_path = Path(results.save_dir) / "weights" / "best.pt"
    if best_path.exists():
        weights_out = Path("weights/best.pt")
        weights_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_path, weights_out)
        print(f"\nCopied best weights to: {weights_out.resolve()}")

    # Evaluate best weights on validation split to print clean metrics
    eval_model = YOLO(str(weights_out if weights_out.exists() else best_path))
    metrics = eval_model.val(data=str(resolved_yaml))
    print("\n--- Validation Metrics ---")
    print(f"Precision (P): {metrics.box.mp:.4f}")
    print(f"Recall (R):    {metrics.box.mr:.4f}")
    print(f"mAP@50:        {metrics.box.map50:.4f}")
    print(f"mAP@50-95:     {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()

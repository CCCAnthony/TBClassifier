"""Download explicitly selected checkpoints from the linked Hugging Face repo."""
import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download

FILES = {
    "uni": ("pytorch_model.bin", "uni"),
    "hovernet": ("hovernet_fast_pannuke_type_tf2pytorch.tar", ""),
    "swin-base": ("swin_base_patch4_window7_224.pth", ""),
    "classifier": ("best_checkpoint.pth", ""),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=[*FILES, "all"])
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parents[1] / "weights")
    args = parser.parse_args()
    for name in FILES if "all" in args.models else dict.fromkeys(args.models):
        filename, folder = FILES[name]
        target = args.directory / folder
        target.mkdir(parents=True, exist_ok=True)
        print(hf_hub_download(repo_id="CarmeloAnthony/TBClassifier", filename=filename, local_dir=target))

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run the IPN ResNet-50 RGB+Seg ablation.")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    notebook = Path(__file__).resolve().with_name("AirClay_IPN_Exp1_ResNet50_RGBSeg.ipynb")
    setup = {"__name__": __name__, "EXP1_NOTEBOOK_DIR": notebook.parent, "EXP1_CHECKPOINT": args.checkpoint}
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"{notebook.name}#{cell['id']}", "exec"), setup)


if __name__ == "__main__":
    main()

import argparse
import os
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch


DEFAULT_WEIGHTS = Path("data/weights/esm3_sm_open_v1.pth")
ANNOTATIONS = Path("data/uniref90_and_mgnify90_residue_annotations_gt_1k_proteins.csv")


def _model_paths(weights):
    # Keep the snapshot path intact even if the checkpoint is a symlink.
    weights = Path(weights).expanduser().absolute()
    if weights.is_dir():
        if weights.name == "weights":
            weights = weights / DEFAULT_WEIGHTS.name
        elif weights.name == "data":
            weights = weights / "weights" / DEFAULT_WEIGHTS.name
        else:
            weights = weights / DEFAULT_WEIGHTS
    if not weights.is_file():
        raise FileNotFoundError(
            f"ESM3 weights not found: {weights}. "
            "Use -weights /path/to/data/weights/esm3_sm_open_v1.pth"
        )

    # The ESM3 tokenizer also opens data/... relative to the model root.
    roots = []
    for file in (weights, weights.resolve()):
        folder = file.parent
        if folder.name == "weights":
            folder = folder.parent
        roots.append(folder.parent if folder.name == "data" else folder)
    roots.extend([Path.cwd(), Path(__file__).resolve().parent])
    for root in dict.fromkeys(roots):
        if (root / ANNOTATIONS).is_file():
            return weights, root
    raise FileNotFoundError(
        f"ESM3 annotation file not found: {roots[0] / ANNOTATIONS}. "
        "Keep the complete esm3-sm-open-v1/data directory, including weights/."
    )


@lru_cache(maxsize=1)
def _load_esm3(weights, root):
    os.environ["INFRA_PROVIDER"] = "True"
    try:
        from esm.models.esm3 import ESM3
        from esm.sdk.api import ESMProtein, SamplingConfig
    except ModuleNotFoundError as exc:
        if exc.name != "httpx":
            raise
        raise ModuleNotFoundError(
            "ESM3 requires httpx. Install it in this environment with "
            "python -m pip install httpx", name="httpx"
        ) from exc

    import torch
    device = torch.device("cuda:0")
    standard = root / DEFAULT_WEIGHTS
    if standard.is_file() and weights.samefile(standard):
        model = ESM3.from_pretrained('esm3_sm_open_v1', device=device)
        return model, ESMProtein, SamplingConfig

    from esm import pretrained

    # Compatibility with custom checkpoint names or separate weight folders.
    class LocalWeights:
        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def load(f, *args, **kwargs):
            if isinstance(f, (str, os.PathLike)) and Path(f).name == DEFAULT_WEIGHTS.name:
                f = weights
            return torch.load(f, *args, **kwargs)

    with patch.object(pretrained, "torch", LocalWeights()):
        model = ESM3.from_pretrained('esm3_sm_open_v1', device=device)
    return model, ESMProtein, SamplingConfig


def get_emb(inp, weights=DEFAULT_WEIGHTS):
    inp = Path(inp).expanduser().absolute()
    weights, root = _model_paths(weights)
    previous = Path.cwd()
    try:
        # Some ESM versions defer reading annotation files until encoding.
        os.chdir(root)
        model, ESMProtein, SamplingConfig = _load_esm3(weights, root)
        _extract(inp, model, ESMProtein, SamplingConfig)
    except FileNotFoundError as exc:
        if exc.filename and not Path(exc.filename).is_absolute():
            raise FileNotFoundError(f"Missing ESM3 resource: {Path(exc.filename).absolute()}") from exc
        raise
    finally:
        os.chdir(previous)


def _extract(inp, model, ESMProtein, SamplingConfig):
    import torch
    embeddings = []
    for idx, i in enumerate(inp.read_text().splitlines()):
        try:
            embedding = []
            for seq in i.split('""'):
                protein = ESMProtein(sequence=seq)
                protein_tensor = model.encode(protein)

                output = model.forward_and_sample(
                    protein_tensor, SamplingConfig(return_per_residue_embeddings=True)
                )

                embedding.append(output.per_residue_embedding[1:-1])
            embeddings.append(torch.cat(embedding, dim=0))

        except FileNotFoundError:
            raise
        except Exception:
            print(idx, len(i))

    torch.save(embeddings, str(inp.with_suffix('.pt')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-input', default='1zdk', help='input ID (default: 1zdk)')
    parser.add_argument('-weights', '--weights', type=Path, default=DEFAULT_WEIGHTS,
                        help='ESM3 checkpoint path or model directory (default: %(default)s)')
    args = parser.parse_args()
    get_emb(f'esm{args.input}.seq', args.weights)

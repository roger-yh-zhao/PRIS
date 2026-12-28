import os
import sys
from pathlib import Path

# Locate Open Babel plugins before importing libraries that may use them.
if not os.environ.get("BABEL_LIBDIR"):
    babel_root = Path(sys.prefix) / "lib" / "openbabel"
    babel_dir = babel_root / "3.1.0"
    if babel_dir.is_dir():
        os.environ["BABEL_LIBDIR"] = str(babel_dir)
    else:
        versions = [p for p in babel_root.glob("[0-9]*") if p.is_dir()]
        if len(versions) == 1:
            os.environ["BABEL_LIBDIR"] = str(versions[0])

import numpy as np
import torch as th
from joblib import Parallel, delayed
import pandas as pd
import argparse
import MDAnalysis as mda
#sys.path.append("/home/shenchao/rtmscorepyg/code")
sys.path.append("..")
from torch_geometric.loader import DataLoader
from PRIS.data.data import VSDataset4test,PDBbindDataset
from PRIS.model_seq.utils import run_an_eval_epoch
from PRIS.model_seq.model import PRIScore, GraphTransformer, GatedGCN
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')


def save_ids(filename, pdb_ids, affinity=None):
    if affinity is None:
        labels = np.arange(1, len(pdb_ids) + 1)
    else:
        labels = np.atleast_1d(np.asarray(affinity, dtype=float))
        if labels.shape != (len(pdb_ids),):
            raise ValueError("Expected one affinity value per PDB ID")
    dtype = np.result_type(np.asarray(pdb_ids, dtype=str).dtype, '<U32')
    np.save(filename, np.array([pdb_ids, labels], dtype=dtype))


def main(pdb='1zdk', affinity=None):

	cut=10

	ligslist = [f"lig{pdb}.pt", f"{pdb}_n.pdb"]
	proslist = [f"pro{pdb}.pt", f"{pdb}_p.pdb"]

	data = VSDataset4test(ligs=ligslist,
    					pros=proslist,
    					cutoff=cut,		
    					gen_pocket=False,
    					reflig=None,
    					explicit_H=False, 
    					use_chirality=True,
    					parallel=False);
	save_ids(f"ids{pdb}.npy", [pdb], affinity)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-input', default='1zdk', help='input ID (default: 1zdk)')
    parser.add_argument('-affinity', type=float, default=None,
                        help='Signed affinity label (default: one-based placeholder)')
    args = parser.parse_args()
    main(args.input, args.affinity)




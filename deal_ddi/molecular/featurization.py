"""Build sequence inputs and bond graphs without any interaction labels."""

import csv

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from torch_geometric.data import Data


class ESPFTokenizer:
    """Apply caller-supplied BPE merges and the matching token order."""

    def __init__(self, bpe, vocabulary):
        self.bpe = bpe
        self.tokens = {word: i for i, word in enumerate(vocabulary)}
        if not self.tokens or len(self.tokens) != len(vocabulary):
            raise ValueError("Expected a nonempty vocabulary of unique tokens.")

    @classmethod
    def from_files(cls, codes, vocabulary):
        from subword_nmt.apply_bpe import BPE

        with open(codes, encoding="utf-8-sig") as stream:
            bpe = BPE(stream, merges=-1, separator="")
        with open(vocabulary, encoding="utf-8-sig", newline="") as stream:
            words = [row["index"] for row in csv.DictReader(stream)]
        return cls(bpe, words)

    def __call__(self, smiles):
        pieces = self.bpe.process_line(smiles).split()
        try:
            ids = [self.tokens[word] for word in pieces]
        except KeyError:
            # The pretrained encoder replaces the entire unknown sequence.
            ids = [0]
        if not ids:
            raise ValueError("The token sequence is empty.")
        ids = ids[:50]
        active = torch.arange(50) < len(ids)
        tokens = torch.zeros(50, dtype=torch.long)
        tokens[active] = torch.tensor(ids)
        return tokens.unsqueeze(0), active.unsqueeze(0)


def parse_smiles(smiles):
    from rdkit import Chem

    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Expected a nonempty SMILES string.")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Cannot encode an invalid or empty molecule.")
    return mol


def _atom(atom):
    # The GIN consumes atomic number and chirality only.
    number = atom.GetAtomicNum()
    chiral = ("CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER")
    return (number - 1 if 1 <= number <= 118 else 117, chiral.index(str(atom.GetChiralTag())))


def _bond(bond):
    kinds = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
    stereos = ("STEREONONE", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS", "STEREOANY")
    directions = ("NONE", "ENDUPRIGHT", "ENDDOWNRIGHT")
    kind = str(bond.GetBondType())
    direction = str(bond.GetBondDir())
    return (
        kinds.index(kind) if kind in kinds else len(kinds),
        stereos.index(str(bond.GetStereo())),
        directions.index(direction) if direction in directions else len(directions) - 1,
    )


def _distances(n, edge_index):
    # Paths may traverse atoms beyond the attention window.
    u, v = edge_index.numpy()
    adj = csr_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    size = min(n, 50)
    paths = shortest_path(adj, directed=False, unweighted=True, indices=np.arange(size))
    padded = np.zeros((1, 50, 50), dtype=np.int64)
    padded[0, :size, :size] = np.minimum(paths[:, :size], 510).astype(np.int64)
    return torch.from_numpy(padded)


def molecule_graph(smiles, tokenizer):
    """Preserve the original string for tokenization and canonicalize atom order."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(Chem.MolToSmiles(parse_smiles(smiles)))
    tokens, active = tokenizer(smiles)
    atoms = torch.tensor([_atom(a) for a in mol.GetAtoms()], dtype=torch.long)
    edges, attributes = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend(((i, j), (j, i)))
        features = _bond(bond)
        attributes.extend((features, features))
    edge_index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()
    return Data(
        x=atoms,
        edge_index=edge_index,
        edge_attr=torch.tensor(attributes, dtype=torch.long).reshape(-1, 3),
        tokens=tokens,
        active=active,
        distance=_distances(len(atoms), edge_index),
    )

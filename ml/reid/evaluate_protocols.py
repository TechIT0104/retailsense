"""Two-protocol evaluation for cloth-changing re-ID.

Protocol A — Standard (comparable to published numbers):
  MSMT17 pretrain → PRCC train split fine-tune → PRCC test split eval
  Expected: >70% Rank-1

Protocol B — Cross-domain generalization (harder, more honest):
  MSMT17 pretrain → DeepChange+COCAS fine-tune → PRCC test split eval (zero-shot)
  Expected: 45-55% Rank-1

Usage:
  # Protocol A
  python -m ml.reid.evaluate --protocol a \
      --prcc ml/datasets/data/prcc \
      --weights weights/reid_prcc_finetuned.pt
  
  # Protocol B
  python -m ml.reid.evaluate --protocol b \
      --prcc ml/datasets/data/prcc \
      --weights weights/reid_deepchange_cocas.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from edge.reid.model import DisentangledReID


def re_ranking(q_g_dist, q_q_dist, g_g_dist, k1=20, k2=6, lambda_value=0.3):
    """k-reciprocal re-ranking (Zhong et al., CVPR 2017).

    Refines the query-gallery distances using the structure of the gallery:
    if two samples are in each other's k-nearest-neighbour sets they are likely
    the same identity. Free accuracy at test time. Inputs are distance matrices.
    """
    original_dist = np.concatenate(
        [np.concatenate([q_q_dist, q_g_dist], axis=1),
         np.concatenate([q_g_dist.T, g_g_dist], axis=1)], axis=0)
    original_dist = np.power(original_dist, 2).astype(np.float32)
    original_dist = np.transpose(original_dist / (np.max(original_dist, axis=0) + 1e-12))
    V = np.zeros_like(original_dist).astype(np.float32)
    initial_rank = np.argsort(original_dist).astype(np.int32)

    query_num = q_g_dist.shape[0]
    all_num = original_dist.shape[0]

    for i in range(all_num):
        forward_k_neigh_index = initial_rank[i, :k1 + 1]
        backward_k_neigh_index = initial_rank[forward_k_neigh_index, :k1 + 1]
        fi = np.where(backward_k_neigh_index == i)[0]
        k_reciprocal_index = forward_k_neigh_index[fi]
        k_reciprocal_expansion_index = k_reciprocal_index
        for j in range(len(k_reciprocal_index)):
            candidate = k_reciprocal_index[j]
            cand_forward = initial_rank[candidate, :int(np.around(k1 / 2)) + 1]
            cand_backward = initial_rank[cand_forward, :int(np.around(k1 / 2)) + 1]
            fi_cand = np.where(cand_backward == candidate)[0]
            cand_k_recip = cand_forward[fi_cand]
            if len(np.intersect1d(cand_k_recip, k_reciprocal_index)) > 2 / 3 * len(cand_k_recip):
                k_reciprocal_expansion_index = np.append(
                    k_reciprocal_expansion_index, cand_k_recip)
        k_reciprocal_expansion_index = np.unique(k_reciprocal_expansion_index)
        weight = np.exp(-original_dist[i, k_reciprocal_expansion_index])
        V[i, k_reciprocal_expansion_index] = weight / np.sum(weight)

    original_dist = original_dist[:query_num, ]
    if k2 != 1:
        V_qe = np.zeros_like(V, dtype=np.float32)
        for i in range(all_num):
            V_qe[i, :] = np.mean(V[initial_rank[i, :k2], :], axis=0)
        V = V_qe
        del V_qe
    del initial_rank

    invIndex = [np.where(V[:, i] != 0)[0] for i in range(all_num)]
    jaccard_dist = np.zeros_like(original_dist, dtype=np.float32)
    for i in range(query_num):
        temp_min = np.zeros(shape=[1, all_num], dtype=np.float32)
        indNonZero = np.where(V[i, :] != 0)[0]
        indImages = [invIndex[ind] for ind in indNonZero]
        for j in range(len(indNonZero)):
            temp_min[0, indImages[j]] += np.minimum(
                V[i, indNonZero[j]], V[indImages[j], indNonZero[j]])
        jaccard_dist[i] = 1 - temp_min / (2 - temp_min)

    final_dist = jaccard_dist * (1 - lambda_value) + original_dist * lambda_value
    del original_dist, V, jaccard_dist
    return final_dist[:query_num, query_num:]


class PRCCDataset(Dataset):
    """PRCC dataset loader for evaluation.
    
    Naming: P<id>_c<camera>_<seq>.jpg
    Cameras: A, B = same clothing; C = different clothing
    
    Evaluation protocol:
    - Gallery: all A + B images
    - Query (same-clothes): C images
    - Query (different-clothes): Not applicable for PRCC protocol
    """
    
    def __init__(self, root: Path, split: str = "test", tfms=None):
        """split: 'test' (all cameras), 'train' (for fine-tuning).
        tfms: torchvision transform; defaults to 256x128 + ImageNet norm
        (ResNet). Pass CLIP transforms when evaluating the CLIP model."""
        from torchvision import transforms
        self.root = Path(root) / "rgb" / split
        self.split = split
        self.imgs = []
        self.pids = []
        self.cameras = []
        self.tfms = tfms or transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        self._load()
    
    def _load(self):
        for img_path in sorted(self.root.glob("*/*/*.jpg")):
            # Test structure: rgb/test/A/001/cropped_rgb001.jpg
            # Extract camera (A/B/C) and pid (001-150) from path
            parts = img_path.relative_to(self.root).parts
            camera = parts[0]  # First dir: A, B, or C
            pid = int(parts[1])  # Second dir: person ID as number
            
            self.imgs.append(img_path)
            self.pids.append(pid)
            self.cameras.append(camera)
    
    def __len__(self):
        return len(self.imgs)
    
    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.imgs[idx]).convert("RGB")
        return {
            "img": self.tfms(img),
            "pid": self.pids[idx],
            "camera": self.cameras[idx],
            "path": str(self.imgs[idx]),
        }


class PRCCEvaluator:
    def __init__(self, model, device="cuda", eval_tfms=None):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.eval_tfms = eval_tfms  # None -> PRCCDataset default (ResNet 256x128)
    
    def extract_features(self, loader: DataLoader) -> dict:
        """Extract identity embeddings from all images."""
        features = {}  # {(pid, camera): [embeddings]}

        with torch.no_grad():
            for batch in loader:
                imgs = batch["img"].to(self.device)
                pids = batch["pid"].numpy()
                cameras = batch["camera"]

                # Flip test-time augmentation: average the embedding of the image
                # and its horizontal mirror — free, standard re-ID trick.
                id_feat = self.model(imgs)["identity"]
                id_feat_flip = self.model(torch.flip(imgs, dims=[3]))["identity"]
                id_feat = F.normalize(id_feat + id_feat_flip, p=2, dim=1)

                for i, (pid, cam) in enumerate(zip(pids, cameras)):
                    key = (pid, cam)
                    if key not in features:
                        features[key] = []
                    features[key].append(id_feat[i].cpu().numpy())

        # Average multiple images per (pid, camera) pair
        for key in features:
            features[key] = np.mean(features[key], axis=0)

        return features

    def extract_features_per_image(self, loader: DataLoader):
        """Per-image embeddings (no averaging) — the published PRCC protocol."""
        feats, pids, cams = [], [], []
        with torch.no_grad():
            for batch in loader:
                imgs = batch["img"].to(self.device)
                id_feat = self.model(imgs)["identity"]
                id_feat_flip = self.model(torch.flip(imgs, dims=[3]))["identity"]
                id_feat = F.normalize(id_feat + id_feat_flip, p=2, dim=1)
                feats.append(id_feat.cpu().numpy())
                pids.extend(batch["pid"].numpy().tolist())
                cams.extend(batch["camera"])
        return np.concatenate(feats), np.asarray(pids), np.asarray(cams)

    @staticmethod
    def _single_shot_cmc_map(q_feat, q_pids, g_feat, g_pids, n_repeats=10,
                             seed=0):
        """Published PRCC protocol: gallery holds ONE random image per identity,
        repeated n_repeats times; report mean Rank-1/Rank-5/mAP."""
        rng = np.random.default_rng(seed)
        uniq = np.unique(g_pids)
        r1s, r5s, maps = [], [], []
        for _ in range(n_repeats):
            idx = np.array([rng.choice(np.flatnonzero(g_pids == p)) for p in uniq])
            gf, gp = g_feat[idx], g_pids[idx]
            dist = 1 - q_feat @ gf.T                     # cosine distance
            order = np.argsort(dist, axis=1)
            match = gp[order] == q_pids[:, None]
            r1s.append(match[:, 0].mean())
            r5s.append(match[:, :5].any(1).mean())
            # mAP: each query has exactly 1 positive in single-shot gallery
            first_hit = match.argmax(1)
            maps.append((1.0 / (first_hit + 1)).mean())
        return float(np.mean(r1s)), float(np.mean(r5s)), float(np.mean(maps))
    
    def evaluate_protocol_a(self, prcc_root: Path) -> dict:
        """
        Standard protocol: PRCC train/test split.
        Gallery: cameras A+B from test split.
        Query: camera C from test split.
        """
        print("\n" + "="*60)
        print("PROTOCOL A — PUBLISHED STANDARD (Yang et al. PRCC protocol)")
        print("="*60)
        print("Gallery: camera A, single-shot (1 random img/ID, x10 repeats)")
        print("Query:   camera C = CLOTH-CHANGING | camera B = same-clothes")
        print("Reference: CAL CVPR'22 = 55.2% R-1 (cloth-changing)")

        test_loader = DataLoader(
            PRCCDataset(prcc_root, split="test", tfms=self.eval_tfms),
            batch_size=32,
            num_workers=4,
            shuffle=False
        )

        feats, pids, cams = self.extract_features_per_image(test_loader)
        g_mask = cams == "A"
        cc_mask = cams == "C"
        sc_mask = cams == "B"

        cc_r1, cc_r5, cc_map = self._single_shot_cmc_map(
            feats[cc_mask], pids[cc_mask], feats[g_mask], pids[g_mask])
        sc_r1, sc_r5, sc_map = self._single_shot_cmc_map(
            feats[sc_mask], pids[sc_mask], feats[g_mask], pids[g_mask])

        print(f"\n[CLOTH-CHANGE]  Rank-1={cc_r1:.2%}  Rank-5={cc_r5:.2%}  mAP={cc_map:.4f}")
        print(f"[same-clothes]  Rank-1={sc_r1:.2%}  Rank-5={sc_r5:.2%}  mAP={sc_map:.4f}")

        return {
            "protocol": "A (published standard, single-shot x10)",
            "rank1": float(cc_r1),
            "rank5": float(cc_r5),
            "map": float(cc_map),
            "rank1_same_clothes": float(sc_r1),
            "rank5_same_clothes": float(sc_r5),
            "map_same_clothes": float(sc_map),
            "gallery_size": int(g_mask.sum()),
            "query_size": int(cc_mask.sum()),
        }
    
    def evaluate_protocol_b(self, prcc_root: Path) -> dict:
        """
        Cross-domain protocol: Zero-shot on PRCC after training on DeepChange+COCAS.
        Gallery: cameras A+B from test split.
        Query: camera C from test split.
        Same as Protocol A but model is trained differently.
        """
        print("\n" + "="*60)
        print("PROTOCOL B — Cross-Domain Generalization (Harder)")
        print("="*60)
        print("Model trained on: DeepChange + COCAS")
        print("Evaluated zero-shot on: PRCC test")
        print("Gallery: PRCC test — cameras A + B")
        print("Query:   PRCC test — camera C")
        print("Expected: 45-55% Rank-1 (domain gap is real)")
        
        # Use same evaluation as Protocol A
        # (difference is in the training, not the evaluation logic)
        return self.evaluate_protocol_a(prcc_root)
    
    def _compute_rank_accuracy(self, dist_mat: np.ndarray,
                               query_pids: list, gallery_pids: list, k: int) -> float:
        """Compute Rank-k accuracy: % of queries with correct identity in top-k."""
        rank_correct = 0
        for i, q_pid in enumerate(query_pids):
            ranked_gallery = np.argsort(dist_mat[i])[:k]
            if any(gallery_pids[j] == q_pid for j in ranked_gallery):
                rank_correct += 1
        return rank_correct / len(query_pids)
    
    def _compute_map(self, dist_mat: np.ndarray,
                     query_pids: list, gallery_pids: list) -> float:
        """Compute mean Average Precision."""
        ap_scores = []
        for i, q_pid in enumerate(query_pids):
            ranked_gallery = np.argsort(dist_mat[i])
            matches = np.array([gallery_pids[j] == q_pid for j in ranked_gallery])
            
            if not matches.any():
                ap_scores.append(0.0)
                continue
            
            cum_tp = np.cumsum(matches)
            precision_at_k = cum_tp[matches] / (np.where(matches)[0] + 1)
            ap = np.mean(precision_at_k)
            ap_scores.append(ap)
        
        return np.mean(ap_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["a", "b"], required=True,
                        help="Evaluation protocol (A=standard, B=cross-domain)")
    parser.add_argument("--prcc", type=Path, required=True,
                        help="Path to PRCC dataset root")
    parser.add_argument("--weights", type=Path, required=True,
                        help="Path to trained model weights")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--arch", choices=["resnet", "clip"], default="resnet",
                        help="Backbone: resnet (DisentangledReID) or clip (CLIPReID)")
    args = parser.parse_args()

    # Load model - infer num_identities from checkpoint weights
    checkpoint = torch.load(args.weights, map_location=args.device)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    else:
        state_dict = checkpoint

    num_identities = state_dict["id_classifier.weight"].shape[0]
    eval_tfms = None
    if args.arch == "clip":
        from edge.reid.clip_model import CLIPReID
        from ml.reid.train_clip import CLIP_EVAL_TFMS
        # infer how many CLIP blocks were unfrozen (doesn't matter for eval, load full)
        model = CLIPReID(num_identities=num_identities)
        model.load_state_dict(state_dict, strict=False)
        eval_tfms = CLIP_EVAL_TFMS
    else:
        num_clothes = state_dict["clothes_classifier.weight"].shape[0]
        model = DisentangledReID(num_identities=num_identities, num_clothes=num_clothes)
        model.load_state_dict(state_dict)
    model = model.to(args.device)
    model.eval()

    # Evaluate
    evaluator = PRCCEvaluator(model, device=args.device, eval_tfms=eval_tfms)
    
    if args.protocol == "a":
        results = evaluator.evaluate_protocol_a(args.prcc)
    else:
        results = evaluator.evaluate_protocol_b(args.prcc)
    
    # Print results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Rank-1 Accuracy:  {results['rank1']:.2%}")
    print(f"Rank-5 Accuracy:  {results['rank5']:.2%}")
    print(f"mAP:              {results['map']:.4f}")
    print(f"Gallery size:     {results['gallery_size']}")
    print(f"Query size:       {results['query_size']}")
    
    # Save results
    results_file = Path("ml/eval_results") / f"protocol_{args.protocol}.json"
    results_file.parent.mkdir(exist_ok=True)
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()

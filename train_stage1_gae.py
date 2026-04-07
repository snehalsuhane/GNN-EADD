"""
GNN-EADD Stage 1: Unsupervised Graph Autoencoder Training (Fixed)
=================================================================
Implements the GAE from Paper Section IV.C using:
  - Type-specific GCN encoder (Paper Eq. 7)
  - Inner-product decoder (Paper Eq. 8)
  - Binary cross-entropy reconstruction loss (Paper Eq. 9)

Key fixes over previous version:
  1. Uses torch.sparse.mm (GPU CUDA) instead of custom_spmm for autograd support
  2. Excludes self-loops from positive edge sampling
  3. Uses float32 throughout for stable gradient flow
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import time

# ---------------------------------------------------------
# 1. Data Loading Utilities
# ---------------------------------------------------------

def load_csr_as_sparse(prefix, num_rows, total_cols):
    """
    Load CSR binary files and convert to a row-normalized
    PyTorch sparse COO tensor on GPU.
    Supports autograd for the dense input in torch.sparse.mm().
    """
    rp = np.fromfile(f"{prefix}_row_ptr.bin", dtype=np.int32)
    ci = np.fromfile(f"{prefix}_col_idx.bin", dtype=np.int32)

    # CSR → COO conversion
    row_counts = np.diff(rp)
    row_indices = np.repeat(np.arange(num_rows, dtype=np.int64), row_counts)
    col_indices = ci.astype(np.int64)

    # Row-normalized values: each edge weight = 1 / degree(source)
    values = np.zeros(len(ci), dtype=np.float32)
    for i in range(num_rows):
        deg = int(row_counts[i])
        if deg > 0:
            values[rp[i]:rp[i+1]] = 1.0 / deg

    indices = torch.stack([
        torch.from_numpy(row_indices),
        torch.from_numpy(col_indices)
    ])
    vals = torch.from_numpy(values)

    adj = torch.sparse_coo_tensor(indices, vals, size=(num_rows, total_cols))
    return adj.coalesce().cuda()


def extract_edges_no_selfloops(prefix, src_offset, num_src):
    """
    Extract edge list (global IDs) from CSR, excluding self-loops.
    Self-loops were added for GCN message passing but should NOT
    be used as positive reconstruction targets.
    """
    rp = np.fromfile(f"{prefix}_row_ptr.bin", dtype=np.int32)
    ci = np.fromfile(f"{prefix}_col_idx.bin", dtype=np.int32)

    src_list, dst_list = [], []
    for i in range(num_src):
        global_i = i + src_offset
        for pos in range(rp[i], rp[i+1]):
            dst = int(ci[pos])
            if dst != global_i:  # skip self-loops
                src_list.append(global_i)
                dst_list.append(dst)

    return (
        torch.tensor(src_list, dtype=torch.long, device='cuda'),
        torch.tensor(dst_list, dtype=torch.long, device='cuda')
    )


def load_graph_data():
    """Load all graph data: features, adjacency matrices, and edge lists."""
    print("Loading node counts...")
    with open('node_counts.json', 'r') as f:
        counts = json.load(f)

    N_u = counts['users']
    N_p = counts['products']
    N_s = counts['sellers']
    num_nodes = counts['total']

    print(f"  Users: {N_u} | Products: {N_p} | Sellers: {N_s} | Total: {num_nodes}")

    # --- Adjacency matrices as PyTorch sparse tensors (GPU + autograd) ---
    print("Loading adjacency matrices as sparse tensors...")
    adj_epu   = load_csr_as_sparse('epu',   N_u, num_nodes)  # user → product+self
    adj_epu_T = load_csr_as_sparse('epu_T', N_p, num_nodes)  # product → user+self
    adj_eps   = load_csr_as_sparse('eps',   N_p, num_nodes)  # product → seller+self
    adj_eps_T = load_csr_as_sparse('eps_T', N_s, num_nodes)  # seller → product+self
    adj_euu   = load_csr_as_sparse('euu',   N_u, num_nodes)  # user → user+self

    # --- Clean edge lists for reconstruction loss (no self-loops) ---
    print("Extracting clean edge lists for reconstruction...")
    edges_epu = extract_edges_no_selfloops('epu', src_offset=0,        num_src=N_u)
    edges_euu = extract_edges_no_selfloops('euu', src_offset=0,        num_src=N_u)
    edges_eps = extract_edges_no_selfloops('eps', src_offset=N_u,      num_src=N_p)

    # --- Node features (float32 for stable gradients) ---
    print("Loading 128-D node features (float32)...")
    X_memmap = np.memmap('X_combined.memmap', dtype='float16', mode='r',
                         shape=(num_nodes, 128))
    X_tensor = torch.from_numpy(np.array(X_memmap)).float().cuda()

    print(f"  Feature matrix: {X_tensor.shape}, dtype={X_tensor.dtype}")
    print(f"  Non-zero feature rows: {(X_tensor.abs().sum(dim=1) > 0).sum().item()}/{num_nodes}")

    return (X_tensor, N_u, N_p, N_s, num_nodes,
            adj_epu, adj_epu_T, adj_eps, adj_eps_T, adj_euu,
            edges_epu, edges_euu, edges_eps)


# ---------------------------------------------------------
# 2. Type-Specific GCN Layer (Paper Eq. 7)
# ---------------------------------------------------------

class HeteroGCNLayer(nn.Module):
    """
    One layer of the heterogeneous GCN encoder.

    For each node type, aggregates messages from its typed neighbors
    using type-specific weight matrices W_r (Paper Eq. 7):

        h_v^(l) = σ( Σ_r W_r^(l) · AGG(h_u : u ∈ N_r(v)) + b^(l) )
    """
    def __init__(self, in_dim, out_dim):
        super().__init__()
        # Type-specific weight matrices
        self.W_pu = nn.Linear(in_dim, out_dim, bias=True)   # user ← products
        self.W_uu = nn.Linear(in_dim, out_dim, bias=True)   # user ← users
        self.W_up = nn.Linear(in_dim, out_dim, bias=True)   # product ← users
        self.W_ps = nn.Linear(in_dim, out_dim, bias=True)   # product ← sellers
        self.W_sp = nn.Linear(in_dim, out_dim, bias=True)   # seller ← products

    def forward(self, X, adj_epu, adj_epu_T, adj_eps, adj_eps_T, adj_euu):
        """
        X: [N_total, dim] — full node feature matrix (float32)
        adj_*: sparse [n_src, N_total] — normalized adjacency matrices

        Returns: [N_total, out_dim] — concatenated [H_user; H_product; H_seller]
        """
        # User representation: aggregate from purchased products + co-purchase users
        agg_pu = torch.sparse.mm(adj_epu, X)    # [N_u, dim]
        agg_uu = torch.sparse.mm(adj_euu, X)    # [N_u, dim]
        H_user = F.relu(self.W_pu(agg_pu) + self.W_uu(agg_uu))

        # Product representation: aggregate from buyers + sellers
        agg_up = torch.sparse.mm(adj_epu_T, X)  # [N_p, dim]
        agg_ps = torch.sparse.mm(adj_eps, X)     # [N_p, dim]
        H_product = F.relu(self.W_up(agg_up) + self.W_ps(agg_ps))

        # Seller representation: aggregate from products
        agg_sp = torch.sparse.mm(adj_eps_T, X)  # [N_s, dim]
        H_seller = F.relu(self.W_sp(agg_sp))

        # Unified representation: [Users | Products | Sellers]
        return torch.cat([H_user, H_product, H_seller], dim=0)


# ---------------------------------------------------------
# 3. Two-Layer Graph Autoencoder (Paper Sec. IV.C)
# ---------------------------------------------------------

class GNN_EADD_GAE(nn.Module):
    """
    Two-layer GAE with type-specific GCN encoder + inner-product decoder.
    Paper: embedding_dim = 128, 2 GCN layers, 200 epochs, Adam lr=0.001
    """
    def __init__(self, in_dim=128, hidden_dim=128, out_dim=128):
        super().__init__()
        self.layer1 = HeteroGCNLayer(in_dim, hidden_dim)
        self.layer2 = HeteroGCNLayer(hidden_dim, out_dim)

    def encode(self, X, *adj_args):
        """Two-hop neighborhood encoding → latent space Z."""
        H1 = self.layer1(X, *adj_args)   # 1st hop
        Z  = self.layer2(H1, *adj_args)  # 2nd hop
        return Z

    def decode(self, Z, src, dst):
        """Inner-product decoder: score(u,v) = z_u · z_v  (Paper Eq. 8)"""
        return (Z[src] * Z[dst]).sum(dim=-1)

    def forward(self, X, *adj_args):
        return self.encode(X, *adj_args)


# ---------------------------------------------------------
# 4. Training Loop (Paper Sec. V.A.4)
# ---------------------------------------------------------

def train_gae():
    data = load_graph_data()
    (X, N_u, N_p, N_s, num_nodes,
     adj_epu, adj_epu_T, adj_eps, adj_eps_T, adj_euu,
     edges_epu, edges_euu, edges_eps) = data

    model = GNN_EADD_GAE(in_dim=128, hidden_dim=128, out_dim=128).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Combine all edge types for positive sampling
    all_pos_src = torch.cat([edges_epu[0], edges_euu[0], edges_eps[0]])
    all_pos_dst = torch.cat([edges_epu[1], edges_euu[1], edges_eps[1]])
    total_pos_edges = len(all_pos_src)

    print(f"\nReconstruction edges (no self-loops): {total_pos_edges:,}")
    print(f"  E_pu: {len(edges_epu[0]):,} | E_uu: {len(edges_euu[0]):,} | E_ps: {len(edges_eps[0]):,}")

    # --- Training ---
    print(f"\n{'='*60}")
    print(f"Starting Stage 1: Unsupervised 2-Layer GAE Training")
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Epochs: 200 | LR: 0.001 | Samples/epoch: 10000")
    print(f"{'='*60}\n")

    t0 = time.time()
    num_samples = min(10000, total_pos_edges)

    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()

        # 1. Encode: get latent embeddings Z
        Z = model(X, adj_epu, adj_epu_T, adj_eps, adj_eps_T, adj_euu)

        # 2. Sample positive edges (real edges, no self-loops)
        idx = torch.randint(0, total_pos_edges, (num_samples,), device='cuda')
        pos_src = all_pos_src[idx]
        pos_dst = all_pos_dst[idx]

        # 3. Decode: inner-product scores
        pos_score = model.decode(Z, pos_src, pos_dst)

        # 4. Negative sampling (random destination nodes)
        neg_dst = torch.randint(0, num_nodes, (num_samples,), device='cuda')
        neg_score = model.decode(Z, pos_src, neg_dst)

        # 5. BCE reconstruction loss (Paper Eq. 9)
        labels = torch.cat([torch.ones(num_samples, device='cuda'),
                            torch.zeros(num_samples, device='cuda')])
        preds = torch.cat([pos_score, neg_score])
        loss = F.binary_cross_entropy_with_logits(preds, labels)

        # 6. Backprop (gradients now flow through ALL layers!)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            with torch.no_grad():
                pos_prob = torch.sigmoid(pos_score).mean().item()
                neg_prob = torch.sigmoid(neg_score).mean().item()
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f} | "
                  f"P(pos): {pos_prob:.3f} | P(neg): {neg_prob:.3f}")

    elapsed = time.time() - t0
    print(f"\nTraining Complete in {elapsed:.2f}s!")

    # --- Save Outputs ---
    model.eval()
    with torch.no_grad():
        Z_final = model(X, adj_epu, adj_epu_T, adj_eps, adj_eps_T, adj_euu)

        # Anomaly score: L2 distance from mean embedding
        mean_Z = Z_final.mean(dim=0)
        anomaly_scores = torch.norm(Z_final - mean_Z, dim=1).cpu().numpy()

    np.save('anomaly_scores.npy', anomaly_scores)
    np.save('Z_embeddings.npy', Z_final.cpu().numpy())

    print(f"\nSaved anomaly scores for {num_nodes} nodes to 'anomaly_scores.npy'")
    print(f"Saved 128-D embeddings to 'Z_embeddings.npy'")

    print(f"\nAnomaly Score Statistics:")
    print(f"  Mean: {anomaly_scores.mean():.4f}")
    print(f"  Std:  {anomaly_scores.std():.4f}")
    print(f"  Min:  {anomaly_scores.min():.4f}")
    print(f"  Max:  {anomaly_scores.max():.4f}")


if __name__ == "__main__":
    train_gae()

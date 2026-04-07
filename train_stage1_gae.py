"""
GNN-EADD Stage 1: Unsupervised Graph Autoencoder Training
==========================================================
GPU Implementation using Custom CUDA SpMM Kernel + PyTorch Autograd

Paper: GNN-EADD Section IV.C — Stage 1: Unsupervised Representation Learning
  - Encoder: 2-layer heterogeneous GCN with type-specific weights (Eq. 7)
  - Decoder: Inner-product reconstruction A_hat = σ(Z Z^T)  (Eq. 8)
  - Loss:    Binary cross-entropy reconstruction loss        (Eq. 9)
  - Normalization: Symmetric 1/sqrt(|N(v)||N(u)|)            (Eq. 6)

Architecture:
  - Forward pass:  Custom CUDA warp-aligned SpMM kernel (spmm_kernel.cu)
  - Backward pass: torch.sparse.mm on GPU (autograd-compatible)
  - Both paths execute entirely on GPU/CUDA
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import time

# Custom CUDA kernel (compiled via setup.py)
import custom_spmm


# ---------------------------------------------------------
# 1. Autograd-Compatible CUDA SpMM Wrapper
# ---------------------------------------------------------

class CUDASpMMFunction(torch.autograd.Function):
    """
    Custom autograd Function that:
      Forward:  Uses our custom CUDA kernel (spmm_kernel.cu)
      Backward: Uses torch.sparse.mm with the transposed adjacency (also GPU)

    This enables gradient flow through ALL GCN layers while using
    the custom CUDA kernel for the compute-heavy forward pass.
    """

    @staticmethod
    def forward(ctx, x, row_ptr, col_idx, edge_vals, adj_transpose_sparse):
        ctx.save_for_backward(adj_transpose_sparse)
        # Convert to half for our optimized FP16 CUDA kernel
        x_half = x.half()
        # Custom CUDA kernel: warp-aligned CSR SpMM with per-edge weights
        return custom_spmm.forward(row_ptr, col_idx, edge_vals, x_half)

    @staticmethod
    def backward(ctx, grad_output):
        adj_t, = ctx.saved_tensors
        # Backward: dL/dX = A^T @ dL/dY  (runs on GPU via torch.sparse.mm)
        grad_x = torch.sparse.mm(adj_t, grad_output)
        return grad_x, None, None, None, None


def cuda_spmm(x, row_ptr, col_idx, edge_vals, adj_transpose):
    """Convenience wrapper for the autograd Function."""
    return CUDASpMMFunction.apply(x, row_ptr, col_idx, edge_vals, adj_transpose)


# ---------------------------------------------------------
# 2. Data Loading with Symmetric Normalization (Paper Eq. 6)
# ---------------------------------------------------------

def load_adjacency(prefix, num_rows, total_cols):
    """
    Load CSR binary files, compute symmetric normalization weights,
    and build both:
      1. CSR arrays + edge weights → for CUDA kernel forward
      2. Transpose sparse tensor  → for autograd backward

    Symmetric normalization (Paper Eq. 6):
      edge_weight(i,j) = 1 / sqrt(deg_row(i) * deg_col(j))
    """
    rp = np.fromfile(f"{prefix}_row_ptr.bin", dtype=np.int32)
    ci = np.fromfile(f"{prefix}_col_idx.bin", dtype=np.int32)

    # Row degrees (how many neighbors each source node has)
    row_deg = np.diff(rp).astype(np.float32)

    # Column degrees (how many source nodes point to each dest node)
    col_deg = np.zeros(total_cols, dtype=np.float32)
    for c in ci:
        col_deg[c] += 1.0

    # Symmetric normalization weights: 1/sqrt(d_i * d_j)
    vals = np.zeros(len(ci), dtype=np.float32)
    for i in range(num_rows):
        d_i = row_deg[i]
        if d_i > 0:
            for pos in range(rp[i], rp[i + 1]):
                j = ci[pos]
                d_j = col_deg[j]
                if d_j > 0:
                    vals[pos] = 1.0 / np.sqrt(d_i * d_j)

    # --- For CUDA kernel forward ---
    row_ptr_t = torch.from_numpy(rp).int().cuda()
    col_idx_t = torch.from_numpy(ci).int().cuda()
    edge_vals_t = torch.from_numpy(vals).float().cuda()

    # --- For autograd backward: build transpose sparse tensor ---
    row_indices = np.repeat(np.arange(num_rows, dtype=np.int64), np.diff(rp))
    col_indices = ci.astype(np.int64)

    # Transpose: swap row ↔ col (A^T has same values for symmetric norm)
    t_indices = torch.stack([
        torch.from_numpy(col_indices.copy()),  # dest becomes source
        torch.from_numpy(row_indices.copy()),   # source becomes dest
    ])
    t_vals = torch.from_numpy(vals.copy())
    adj_t = torch.sparse_coo_tensor(
        t_indices, t_vals, size=(total_cols, num_rows)
    ).coalesce().cuda()

    return (row_ptr_t, col_idx_t, edge_vals_t, adj_t)


def extract_edges_no_selfloops(prefix, src_offset, num_src):
    """Extract clean edge list (global IDs) from CSR, excluding self-loops."""
    rp = np.fromfile(f"{prefix}_row_ptr.bin", dtype=np.int32)
    ci = np.fromfile(f"{prefix}_col_idx.bin", dtype=np.int32)

    src_list, dst_list = [], []
    for i in range(num_src):
        global_i = i + src_offset
        for pos in range(rp[i], rp[i + 1]):
            dst = int(ci[pos])
            if dst != global_i:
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

    # --- Adjacency data (CSR for CUDA + transpose sparse for autograd) ---
    print("Loading adjacency matrices with symmetric normalization...")
    adj_epu   = load_adjacency('epu',   N_u, num_nodes)
    adj_epu_T = load_adjacency('epu_T', N_p, num_nodes)
    adj_eps   = load_adjacency('eps',   N_p, num_nodes)
    adj_eps_T = load_adjacency('eps_T', N_s, num_nodes)
    adj_euu   = load_adjacency('euu',   N_u, num_nodes)

    # --- Clean edge lists for reconstruction (no self-loops) ---
    print("Extracting clean edge lists for reconstruction loss...")
    edges_epu = extract_edges_no_selfloops('epu', src_offset=0,   num_src=N_u)
    edges_euu = extract_edges_no_selfloops('euu', src_offset=0,   num_src=N_u)
    edges_eps = extract_edges_no_selfloops('eps', src_offset=N_u,  num_src=N_p)

    # --- Node features (float32 for stable training) ---
    print("Loading 128-D node features...")
    X_memmap = np.memmap('X_combined.memmap', dtype='float16', mode='r',
                         shape=(num_nodes, 128))
    X_tensor = torch.from_numpy(np.array(X_memmap)).float().cuda()

    print(f"  Feature matrix: {X_tensor.shape}, dtype={X_tensor.dtype}")

    return (X_tensor, N_u, N_p, N_s, num_nodes,
            adj_epu, adj_epu_T, adj_eps, adj_eps_T, adj_euu,
            edges_epu, edges_euu, edges_eps)


# ---------------------------------------------------------
# 3. Type-Specific GCN Layer (Paper Eq. 7)
# ---------------------------------------------------------

class HeteroGCNLayer(nn.Module):
    """
    One layer of the heterogeneous GCN encoder (Paper Eq. 7):

      h_v^(l) = σ( Σ_r  W_r^(l) · AGG_r(h_u : u ∈ N_r(v)) + b^(l) )

    Uses custom CUDA kernel for forward SpMM, autograd for backward.
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W_pu = nn.Linear(in_dim, out_dim, bias=True)
        self.W_uu = nn.Linear(in_dim, out_dim, bias=True)
        self.W_up = nn.Linear(in_dim, out_dim, bias=True)
        self.W_ps = nn.Linear(in_dim, out_dim, bias=True)
        self.W_sp = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, X, adj_epu, adj_epu_T, adj_eps, adj_eps_T, adj_euu):
        # User: aggregate from purchased products + co-purchase users
        agg_pu = cuda_spmm(X, *adj_epu)     # [N_u, dim]
        agg_uu = cuda_spmm(X, *adj_euu)     # [N_u, dim]
        H_user = F.relu(self.W_pu(agg_pu) + self.W_uu(agg_uu))

        # Product: aggregate from buyers + sellers
        agg_up = cuda_spmm(X, *adj_epu_T)   # [N_p, dim]
        agg_ps = cuda_spmm(X, *adj_eps)      # [N_p, dim]
        H_product = F.relu(self.W_up(agg_up) + self.W_ps(agg_ps))

        # Seller: aggregate from products
        agg_sp = cuda_spmm(X, *adj_eps_T)    # [N_s, dim]
        H_seller = F.relu(self.W_sp(agg_sp))

        return torch.cat([H_user, H_product, H_seller], dim=0)


# ---------------------------------------------------------
# 4. Two-Layer GAE (Paper Sec. IV.C)
# ---------------------------------------------------------

class GNN_EADD_GAE(nn.Module):
    """
    Two-layer GAE: GCN encoder + inner-product decoder.
    Paper specs: 128-D embeddings, 2 GCN layers, Adam lr=0.001, 200 epochs.
    """

    def __init__(self, in_dim=128, hidden_dim=128, out_dim=128):
        super().__init__()
        self.layer1 = HeteroGCNLayer(in_dim, hidden_dim)
        self.layer2 = HeteroGCNLayer(hidden_dim, out_dim)

    def encode(self, X, *adj_args):
        H1 = self.layer1(X, *adj_args)  # 1st hop
        Z  = self.layer2(H1, *adj_args) # 2nd hop → latent space
        return Z

    def decode(self, Z, src, dst):
        """Inner-product decoder (Paper Eq. 8): score(u,v) = z_u · z_v"""
        return (Z[src] * Z[dst]).sum(dim=-1)

    def forward(self, X, *adj_args):
        return self.encode(X, *adj_args)


# ---------------------------------------------------------
# 5. Training Loop (Paper Sec. V.A.4)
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

    adj_data = (adj_epu, adj_epu_T, adj_eps, adj_eps_T, adj_euu)

    print(f"\nReconstruction edges (no self-loops): {total_pos_edges:,}")
    print(f"  E_pu: {len(edges_epu[0]):,} | E_uu: {len(edges_euu[0]):,} | E_ps: {len(edges_eps[0]):,}")
    print(f"\n{'='*60}")
    print(f"Stage 1: Unsupervised 2-Layer GAE Training")
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Normalization: Symmetric 1/sqrt(d_i * d_j) [Paper Eq. 6]")
    print(f"  Forward SpMM: Custom CUDA kernel (spmm_kernel.cu)")
    print(f"  Backward: torch.sparse.mm on GPU (autograd)")
    print(f"  Epochs: 200 | LR: 0.001 | Neg samples/epoch: 10000")
    print(f"{'='*60}\n")

    t0 = time.time()
    num_samples = min(10000, total_pos_edges)

    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()

        # Encode
        Z = model(X, *adj_data)

        # Sample positive edges (real edges, NO self-loops)
        idx = torch.randint(0, total_pos_edges, (num_samples,), device='cuda')
        pos_src, pos_dst = all_pos_src[idx], all_pos_dst[idx]
        pos_score = model.decode(Z, pos_src, pos_dst)

        # Negative sampling
        neg_dst = torch.randint(0, num_nodes, (num_samples,), device='cuda')
        neg_score = model.decode(Z, pos_src, neg_dst)

        # BCE reconstruction loss (Paper Eq. 9)
        labels = torch.cat([torch.ones(num_samples, device='cuda'),
                            torch.zeros(num_samples, device='cuda')])
        preds = torch.cat([pos_score, neg_score])
        loss = F.binary_cross_entropy_with_logits(preds, labels)

        # Backprop — gradients flow through ALL layers via autograd.Function
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            with torch.no_grad():
                pp = torch.sigmoid(pos_score).mean().item()
                np_ = torch.sigmoid(neg_score).mean().item()
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f} | "
                  f"P(pos): {pp:.3f} | P(neg): {np_:.3f}")

    elapsed = time.time() - t0
    print(f"\nStage 1 Training Complete in {elapsed:.2f}s!")

    # --- Save ONLY embeddings (Stage 2 computes anomaly scores) ---
    model.eval()
    with torch.no_grad():
        Z_final = model(X, *adj_data)
    np.save('Z_stage1_embeddings.npy', Z_final.cpu().numpy())
    print(f"\nSaved Stage 1 embeddings ({Z_final.shape}) to 'Z_stage1_embeddings.npy'")
    print(f"  → These embeddings initialize Stage 2 (GAT) for anomaly detection.")


if __name__ == "__main__":
    train_gae()

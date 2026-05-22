import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, dimX: int, dimQK: int, dimV: int, nHeads: int, device: torch.device):
        super().__init__()
        # initialize projectors to q, v, and k, and backprojector from concatenated value space to next hidden
        self.dimQK = dimQK
        self.dimV = dimV
        self.numHeads = nHeads
        self.dimX = dimX
        self.Mqk = nn.Linear(dimX, dimQK * nHeads * 2, bias=True, device=device)
        self.Mv = nn.Linear(dimX, dimV * nHeads, bias=True, device=device)
        self.Mo = nn.Linear(dimV * nHeads, dimX, bias=True, device=device)

    def forward(self, x: torch.Tensor):
        xShape = x.shape
        # Make sure the input is in the shape (batch_size, seq_len, dimX)
        assert len(xShape) == 3 and xShape[2] == self.dimX, f"Expected input shape (batch_size, seq_len, dimX), got {xShape}"
        batchSize, seqLen, _ = xShape

        # Project input to query, key, and value spaces
        qk: torch.Tensor = self.Mqk(x)  # Shape: (batch_size, seq_len, dimQK * nHeads)
        qk = qk.view(batchSize, seqLen, self.numHeads, 2 * self.dimQK)  # Shape: (batch_size, seq_len, nHeads, 2 * dimQK)
        qk = qk.permute(0, 2, 1, 3)  # Shape: (batch_size, nHeads, seq_len, 2 * dimQK)
        q, k = qk[..., :self.dimQK], qk[..., self.dimQK:]  # Shapes: (batch_size, nHeads, seq_len, dimQK)
        # This is where we should put a flashattention kernel, but for now we will just do the attention in a naive way
        # Compute attention scores
        attnScores = torch.matmul(q, k.transpose(-2, -1)) / (self.dimQK ** 0.5)  # Shape: (batch_size, nHeads, seq_len, seq_len)
        attnWeights = torch.softmax(attnScores, dim=-1)  # Shape: (batch_size, nHeads, seq_len, seq_len)
        v: torch.Tensor = self.Mv(x)  # Shape: (batch_size, seq_len, dimV * nHeads)
        v = v.view(batchSize, seqLen, self.numHeads, self.dimV)  # Shape: (batch_size, seq_len, nHeads, dimV)
        v = v.permute(0, 2, 1, 3)  # Shape: (batch_size, nHeads, seq_len, dimV)
        attnOutput = torch.matmul(attnWeights, v)  # Shape: (batch_size, nHeads, seq_len, dimV)
        attnOutput = attnOutput.permute(0, 2, 1, 3).contiguous()  # Shape: (batch_size, seq_len, nHeads, dimV)
        attnOutput = attnOutput.view(batchSize, seqLen, self.numHeads * self.dimV)  # Shape: (batch_size, seq_len, nHeads * dimV)
        output = self.Mo(attnOutput)  # Shape: (batch_size, seq_len, dimX)
        return output


class TPMultiHeadAttention(nn.Module):
    def __init__(self, dimX: int, dimQK: int, dimV: int, nHeads: int, device: torch.device, worldSize: int, rank: int):
        super().__init__()
        # initialize projectors to q, v, and k, and backprojector from concatenated value space to next hidden
        self.dimQK = dimQK
        self.dimV = dimV
        self.numHeads = nHeads
        self.dimX = dimX
        self.Mqk = nn.Linear(dimX, dimQK * nHeads * 2, bias=True, device=device)
        self.Mv = nn.Linear(dimX, dimV * nHeads, bias=True, device=device)
        self.Mo = nn.Linear(dimV * nHeads, dimX, bias=True, device=device)

    def forward(self, x: torch.Tensor):
        # This is where we should put a flashattention kernel, but for now we will just do the attention in a naive way
        raise NotImplementedError("TPMultiHeadAttention is not implemented yet")
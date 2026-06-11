import numpy as np
from scipy.special import softmax

from src.extract import extract_qkv
from src.compress import compute_svd

def sv_16(Q_head, K_head, V_head, Uk, Sk, Vtk, Uv, Sv, Vtv):
    d_k = 64
    attention_weights = softmax((Q_head @ K_head.T) / np.sqrt(d_k), axis=-1)
    attention = attention_weights @ V_head

    K_approx = Uk[:, :16] @ np.diag(Sk[:16]) @ Vtk[:16, :]
    Uk_approx = Uk[:, :16]
    Vtk_approx = Vtk[:16, :]

    V_approx = Uv[:, :16] @ np.diag(Sv[:16]) @ Vtv[:16, :]
    Uv_approx = Uv[:, :16]
    Vtv_approx = Vtv[:16, :]

    attention_approx = softmax(
        (Q_head @ (Uk_approx @ np.diag(Sk[:16]) @ Vtk_approx).T) / np.sqrt(d_k), axis=-1
    ) @ (Uv_approx @ np.diag(Sv[:16]) @ Vtv_approx)

    attention_error = np.linalg.norm(attention - attention_approx)
    full_KV_memory = K_head.nbytes + V_head.nbytes
    compressed_KV_memory = Uk_approx.nbytes + Vtk_approx.nbytes + Uv_approx.nbytes + Vtv_approx.nbytes

    return attention_error, compressed_KV_memory, full_KV_memory


if __name__ == "__main__":
    outputs, Q_layers, K_layers, V_layers = extract_qkv()
    svd_K, svd_V = compute_svd(K_layers, V_layers)
    Uk, Sk, Vtk = svd_K[0]
    Uv, Sv, Vtv = svd_V[0]

    attention_error, compressed_KV_memory, full_KV_memory = sv_16(
        Q_layers[0], K_layers[0], V_layers[0], Uk, Sk, Vtk, Uv, Sv, Vtv
    )
    print("Full rank memory (bytes):", full_KV_memory)
    print("Compressed memory (bytes):", compressed_KV_memory)
    print("Compression Ratio:", full_KV_memory / compressed_KV_memory)
    print("Error:", attention_error)

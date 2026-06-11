from src.extract import extract_qkv
from src.compress import compute_svd
from src.evaluate_layer import compression_experiment, quantization_experiment
from src.plot import plot_results

outputs, Q_layers, K_layers, V_layers = extract_qkv()
svd_K, svd_V = compute_svd(K_layers, V_layers)

adapted_rs, attention_errors, compressed_KV_memories, full_KV_memories = compression_experiment(
    Q_layers, K_layers, V_layers, svd_K, svd_V, X=10
)
plot_results(adapted_rs, attention_errors, compressed_KV_memories, full_KV_memories[0])

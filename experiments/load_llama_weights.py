import torch
from safetensors.torch import load_file
from experiments.llama3_2 import Llama3Model, LLAMA32_CONFIG, load_weights_into_llama

def load_model_weights(model_path, device):
    weights = load_file(model_path)
    model = Llama3Model(LLAMA32_CONFIG)
    load_weights_into_llama(model, LLAMA32_CONFIG, weights)
    model.to(device)
    model.eval()
    return model

if __name__ == "__main__":
    import sys
    model_path = sys.argv[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model_weights(model_path, device)
    print("Model loaded and weights assigned.")

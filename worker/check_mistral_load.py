import torch, os
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
os.environ.setdefault("BNB_CUDA_VERSION", "121")

path = os.getenv("MISTRAL_MODEL_PATH", "/app/data/models/mistral_local")
print("CUDA avail:", torch.cuda.is_available(), "torch:", torch.__version__, "cuda:", torch.version.cuda)

bnb4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                          bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=False)
m = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, quantization_config=bnb4,
                                         torch_dtype=torch.float16, device_map={"":"cuda"})
print("✅ Mistral 4-bit OK")

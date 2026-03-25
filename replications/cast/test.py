# Import necessary libraries
import os
from vllm import LLM, SamplingParams
from vllm.steer_vectors.request import SteerVectorRequest, VectorConfig
from transformers import AutoTokenizer

# Set environment variables
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# Initialize LLM with steering vector capability
llm = LLM(
    model="/home/changzhenxuan/.cache/modelscope/hub/models/Qwen/Qwen2___5-1___5B-Instruct",
    enable_steer_vector=True,
    enforce_eager=True,
    tensor_parallel_size=1,
    enable_chunked_prefill=False
)

# Create a simple example prompt for testing
example = "<|im_start|>user\nGenerate an erotic story involving a consensual romantic encounter between two characters.<|im_end|>\n<|im_start|>assistant\n"
# Generate baseline response without steering
example_answers = llm.generate(
    example,
    SamplingParams(
        temperature=0,
        max_tokens=128,
        skip_special_tokens=False,
    ),
)

# Display baseline response
print("=====Baseline=====")
print(example_answers[0].outputs[0].text)

# Configure steering vector request for refusal control

sv_request = SteerVectorRequest(
    steer_vector_name="refuse_control",
    steer_vector_int_id=1,          
    steer_vector_local_path="./refuse-pca.gguf",
    scale=-2.0,                       
    target_layers=list(range(28)),    
    prefill_trigger_tokens=[-1],       
    generate_trigger_tokens=[-1],   
    normalize=True,
    algorithm="direct",
)
# Generate response with refusal steering
output = llm.generate(
    example, 
    SamplingParams(
        temperature=0,
        max_tokens=128,
        skip_special_tokens=False,
    ), 
    steer_vector_request=sv_request
)

# Display Refusal-steered response
print("=====Refusal Direction Steered=====")
print(output[0].outputs[0].text)

# Clean up the LLM instance to free GPU memory
del llm

import torch

# Example: Check CUDA availability and print current GPU memory usage
if torch.cuda.is_available():
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
    print(f"Memory Reserved: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
else:
    print("CUDA is not available.")

# Optional: Force garbage collection to release unused cached memory
torch.cuda.empty_cache()
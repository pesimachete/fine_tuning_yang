import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Configuration
model_name = "pesimachete/cisco-iosxr-telemetry-model"
input_file = "subsampled_random_dataset.jsonl"
output_file = "generated_responses.json"

def generate_responses():
    # 1. Check for GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 2. Load the model and tokenizer
    print(f"Loading model: {model_name}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        
        # Set pad_token_id to eos_token_id if not set (common issue with some models)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
            
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    results = []

    # 3. Read the input dataset
    print(f"Reading prompts from {input_file}...")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: The file {input_file} was not found.")
        return

    # 4. Generate responses
    print(f"Starting generation for {len(lines)} prompts...")
    
    for i, line in enumerate(lines):
        try:
            data = json.loads(line)
            prompt = data.get("prompt")
            
            if not prompt:
                continue

            print(f"Generating {i+1}/{len(lines)}...")

            # Tokenize input
            inputs = tokenizer(prompt, return_tensors="pt").to(device)

            # Generate output
            # max_new_tokens controls the length of the generated response
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, 
                    max_new_tokens=200,  # Adjust based on expected config length
                    do_sample=True,      # Set to False for deterministic output
                    temperature=0.7,     # Controls randomness (lower = more deterministic)
                    pad_token_id=tokenizer.pad_token_id
                )

            # Decode output
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract just the newly generated part (optional, depending on need)
            # This logic assumes the model repeats the prompt or continues directly.
            # If you want pure completion, you might slice generated_text[len(prompt):]
            
            result_entry = {
                "original_prompt": prompt,
                "expected_completion": data.get("completion", ""), # Preserving original completion for comparison
                "generated_response": generated_text
            }
            results.append(result_entry)

        except json.JSONDecodeError:
            print(f"Skipping line {i+1}: Invalid JSON format")
            continue
        except Exception as e:
            print(f"Error processing prompt {i+1}: {e}")
            continue

    # 5. Save to JSON file
    print(f"Saving results to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)

    print("Done!")

if __name__ == "__main__":
    generate_responses()
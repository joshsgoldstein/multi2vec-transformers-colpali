#!/usr/bin/env python3

import os
import sys
import logging
import json
import torch

logging.basicConfig(level=logging.INFO)

def save_trust_remote_code(trust_remote_code: bool):
  if not os.path.exists("./models"):
    os.makedirs("./models")
  with open(f"./models/trust_remote_code", "w") as f:
    f.write(f"{'true' if trust_remote_code else 'false'}")

def save_model_name(model_name: str):
  with open(f"./models/model_name", "w") as f:
    f.write(model_name)

# Get environment variables
trust_remote_code = os.getenv("TRUST_REMOTE_CODE", "false").lower() == "true"
save_trust_remote_code(trust_remote_code)

colpali_model_name = os.getenv('COLPALI_MODEL_NAME')
if colpali_model_name is None or colpali_model_name == "":
  # Default to recommended ColQwen2 model
  colpali_model_name = "vidore/colqwen2-v1.0"
  logging.info(f"No COLPALI_MODEL_NAME specified, using default: {colpali_model_name}")

logging.info(f"Downloading ColPali model: {colpali_model_name}")

try:
  from colpali_engine.models import ColPali, ColQwen2, ColPaliProcessor, ColQwen2Processor
except ImportError:
  logging.error("Fatal: colpali-engine not installed. Run: pip install colpali-engine")
  sys.exit(1)

# Auto-detect model type and download
try:
  if 'colqwen2' in colpali_model_name.lower():
    logging.info(f"Detected ColQwen2 model: {colpali_model_name}")
    
    # Download ColQwen2 model
    model = ColQwen2.from_pretrained(
      colpali_model_name,
      torch_dtype=torch.bfloat16,
      device_map="cpu"  # Download to CPU first
    )
    processor = ColQwen2Processor.from_pretrained(colpali_model_name)
    
    # Save to local directory
    cache_dir = "./models/colqwen2"
    os.makedirs(cache_dir, exist_ok=True)
    model.save_pretrained(cache_dir)
    processor.save_pretrained(cache_dir)
    
    logging.info(f"Successfully downloaded ColQwen2 model to {cache_dir}")
    
  elif 'colsmol' in colpali_model_name.lower():
    logging.info(f"Detected ColSmol model: {colpali_model_name}")
    
    # Download ColSmol model (same as ColPali)
    model = ColPali.from_pretrained(
      colpali_model_name,
      torch_dtype=torch.bfloat16,
      device_map="cpu"
    )
    processor = ColPaliProcessor.from_pretrained(colpali_model_name)
    
    # Save to local directory
    cache_dir = "./models/colpali"
    os.makedirs(cache_dir, exist_ok=True)
    model.save_pretrained(cache_dir)
    processor.save_pretrained(cache_dir)
    
    logging.info(f"Successfully downloaded ColSmol model to {cache_dir}")
    
  else:
    # Default to ColPali
    logging.info(f"Detected ColPali model: {colpali_model_name}")
    
    model = ColPali.from_pretrained(
      colpali_model_name,
      torch_dtype=torch.bfloat16,
      device_map="cpu"
    )
    processor = ColPaliProcessor.from_pretrained(colpali_model_name)
    
    # Save to local directory
    cache_dir = "./models/colpali"
    os.makedirs(cache_dir, exist_ok=True)
    model.save_pretrained(cache_dir)
    processor.save_pretrained(cache_dir)
    
    logging.info(f"Successfully downloaded ColPali model to {cache_dir}")

  # Save model name for runtime loading
  save_model_name(colpali_model_name)

  # Save model configuration
  config = {
    "model_name": colpali_model_name,
    "model_type": "colqwen2" if 'colqwen2' in colpali_model_name.lower() else "colpali",
    "trust_remote_code": trust_remote_code
  }
  
  with open("./models/config.json", 'w') as f:
    json.dump(config, f, indent=2)
  
  logging.info("Model download and configuration complete!")

except Exception as e:
  logging.error(f"Fatal: Failed to download ColPali model {colpali_model_name}: {str(e)}")
  sys.exit(1)

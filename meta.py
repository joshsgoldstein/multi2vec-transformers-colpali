import json
from os import path
from transformers import AutoConfig

class Meta:

  def __init__(self):
    try:
      if path.exists('./models/config.json'):
        # Load saved config from download.py
        with open('./models/config.json', 'r') as f:
          base_config = json.load(f)
          
        self._config = {
          "model_name": base_config.get("model_name", "unknown"),
          "model_type": base_config.get("model_type", "colpali"),
          "trust_remote_code": base_config.get("trust_remote_code", False),
          "description": "ColQwen2 document retrieval model using transformers",
          "capabilities": [
            "multi-vector embeddings",
            "document understanding", 
            "visual-textual layout analysis",
            "MaxSim similarity scoring"
          ]
        }
        
        # Try to load model config details
        if path.exists('./models/colqwen2/config.json'):
          with open('./models/colqwen2/config.json', 'r') as f:
            model_config = json.load(f)
            self._config['model_config'] = model_config
        elif path.exists('./models/colpali/config.json'):
          with open('./models/colpali/config.json', 'r') as f:
            model_config = json.load(f)
            self._config['model_config'] = model_config
            
      elif path.exists('./models/model_name'):
        # Fallback: load from model_name file
        with open('./models/model_name', 'r') as f:
          model_name = f.read().strip()
          
        self._config = {
          "model_name": model_name,
          "model_type": "colqwen2" if 'colqwen2' in model_name.lower() else "colpali",
          "description": "ColQwen2 document retrieval model using transformers",
          "capabilities": [
            "multi-vector embeddings",
            "document understanding",
            "visual-textual layout analysis", 
            "MaxSim similarity scoring"
          ]
        }
        
      else:
        # Default config
        self._config = {
          "model_name": "vidore/colqwen2-v1.0-hf",
          "model_type": "colqwen2", 
          "description": "ColQwen2 document retrieval model using transformers (default)",
          "capabilities": [
            "multi-vector embeddings",
            "document understanding",
            "visual-textual layout analysis",
            "MaxSim similarity scoring"
          ]
        }
        
    except Exception as e:
      # Error fallback
      self._config = {
        "error": f"Failed to load model configuration: {str(e)}",
        "model_type": "colpali",
        "description": "ColQwen2 document retrieval model using transformers (error state)"
      }
    
    # Ensure serializable
    self._config = json.loads(json.dumps(self._config, default=str))

  async def get(self):
    return self._config

import os
from logging import getLogger
from fastapi import FastAPI, Response, status
from contextlib import asynccontextmanager
from colqwen2 import ColQwen2, ColQwen2Input
from meta import Meta



colqwen2 : ColQwen2
meta_config : Meta
logger = getLogger('uvicorn')


@asynccontextmanager
async def lifespan(app: FastAPI):
	global colqwen2
	global meta_config

	def get_trust_remote_code() -> bool:
		if os.path.exists("./models/trust_remote_code"):
			with open("./models/trust_remote_code", "r") as f:
				trust_remote_code = f.read()
				return trust_remote_code == "true"
		return os.getenv("TRUST_REMOTE_CODE", "false").lower() == "true"

	trust_remote_code = get_trust_remote_code()

	cuda_env = os.getenv("ENABLE_CUDA")
	cuda_support=False
	cuda_core=""

	if cuda_env is not None and cuda_env == "true" or cuda_env == "1":
		cuda_support=True
		cuda_core = os.getenv("CUDA_CORE")
		if cuda_core is None or cuda_core == "":
			cuda_core = "cuda:0"
		logger.info(f"CUDA_CORE set to {cuda_core}")
	else:
		logger.info("Running on CPU")

	colqwen2 = ColQwen2(cuda_support, cuda_core, trust_remote_code)
	meta_config = Meta()
	logger.info("ColQwen2 model initialization complete")
	yield

app = FastAPI(lifespan=lifespan)

@app.get("/.well-known/live", response_class=Response)
@app.get("/.well-known/ready", response_class=Response)
async def live_and_ready(response: Response):
	response.status_code = status.HTTP_204_NO_CONTENT


@app.get("/meta")
async def meta():
	return await meta_config.get()


@app.post("/vectorize")
async def vectorize_documents(payload: ColQwen2Input, response: Response):
	try:
		result = await colqwen2.vectorize(payload)
		
		# ColQwen2 response with multi-vector embeddings and similarity scores
		response_data = {
			"textVectors": result.text_vectors,
			"imageVectors": result.image_vectors
		}
		
		# Include similarity scores if available
		if result.similarity_scores is not None:
			response_data["similarityScores"] = result.similarity_scores
			
		return response_data
		
	except Exception as e:
		logger.exception(
            'Something went wrong while processing document retrieval.'
        )
		response.status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
		return {"error": str(e)}


# Legacy endpoint alias for backward compatibility
@app.post("/vectorize-clip")
async def vectorize_clip_legacy(payload: ColQwen2Input, response: Response):
	"""Legacy CLIP-style endpoint that returns single vectors (mean pooled)"""
	try:
		result = await colqwen2.vectorize(payload)
		
		# Convert multi-vector to single vector by mean pooling for backward compatibility
		single_text_vectors = []
		if result.text_vectors:
			import torch
			for multi_vec in result.text_vectors:
				if isinstance(multi_vec, list) and len(multi_vec) > 0 and isinstance(multi_vec[0], list):
					# Multi-vector: mean pool across sequence dimension
					tensor = torch.tensor(multi_vec)
					single_vec = tensor.mean(dim=0).tolist()
					single_text_vectors.append(single_vec)
				else:
					# Already single vector
					single_text_vectors.append(multi_vec)
		
		single_image_vectors = []
		if result.image_vectors:
			import torch
			for multi_vec in result.image_vectors:
				if isinstance(multi_vec, list) and len(multi_vec) > 0 and isinstance(multi_vec[0], list):
					# Multi-vector: mean pool across sequence dimension  
					tensor = torch.tensor(multi_vec)
					single_vec = tensor.mean(dim=0).tolist()
					single_image_vectors.append(single_vec)
				else:
					# Already single vector
					single_image_vectors.append(multi_vec)
		
		return {
			"textVectors": single_text_vectors,
			"imageVectors": single_image_vectors
		}
		
	except Exception as e:
		logger.exception(
            'Something went wrong while processing legacy ColQwen2 vectorization.'
        )
		response.status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
		return {"error": str(e)}

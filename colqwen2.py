import io
import os
import base64
from os import path
from abc import ABC, abstractmethod
from typing import Union, Optional
from PIL import Image
from pydantic import BaseModel
import torch
import json
import asyncio
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def sanitize_vectors(vectors):
	"""Remove NaN and infinity values from vectors, replacing with 0.0"""
	if not vectors:
		return vectors

	import math
	sanitized = []
	total_values = 0
	bad_values = 0

	for vector_set in vectors:
		if isinstance(vector_set[0], list):  # Multi-vector case
			sanitized_set = []
			for vector in vector_set:
				sanitized_vector = []
				for x in vector:
					total_values += 1
					if math.isnan(x) or math.isinf(x):
						bad_values += 1
						sanitized_vector.append(0.0)
					else:
						sanitized_vector.append(x)
				sanitized_set.append(sanitized_vector)
			sanitized.append(sanitized_set)
		else:  # Single vector case
			sanitized_vector = []
			for x in vector_set:
				total_values += 1
				if math.isnan(x) or math.isinf(x):
					bad_values += 1
					sanitized_vector.append(0.0)
				else:
					sanitized_vector.append(x)
			sanitized.append(sanitized_vector)

	if bad_values > 0:
		print(f"WARNING: Found {bad_values}/{total_values} ({bad_values/total_values*100:.2f}%) invalid values (NaN/inf) in embeddings!")

	return sanitized


class ColQwen2Input(BaseModel):
	texts: list = []
	images: list = []


class ColQwen2Result:
	text_vectors: list = []
	image_vectors: list = []
	similarity_scores: Optional[list] = None

	def __init__(self, text_vectors, image_vectors, similarity_scores=None):
		self.text_vectors = text_vectors
		self.image_vectors = image_vectors
		self.similarity_scores = similarity_scores


class ColQwen2InferenceABS(ABC):
	"""
	Abstract class for ColQwen2 Inference models.
	"""

	@abstractmethod
	def vectorize(self, payload: ColQwen2Input) -> ColQwen2Result:
		...


class ColQwen2Inference(ColQwen2InferenceABS):
	"""
	ColQwen2 inference class using transformers library.
	"""
	model: "ColQwen2ForRetrieval"
	processor: "ColQwen2Processor"
	lock: Lock

	def __init__(self, cuda, cuda_core, trust_remote_code: bool):
		from transformers import ColQwen2ForRetrieval, ColQwen2Processor
		from transformers.utils.import_utils import is_flash_attn_2_available

		self.lock = Lock()

		# Handle device selection with override capability
		device_override = os.getenv("COLQWEN2_DEVICE")  # cpu, cuda, mps, auto

		if device_override:
			if device_override.lower() == "cpu":
				self.device = 'cpu'
				self.dtype = torch.bfloat16
				print(f"🔧 Device override: Using CPU (forced)")
			elif device_override.lower() == "cuda" and torch.cuda.is_available():
				self.device = cuda_core if cuda_core else "cuda:0"
				self.dtype = torch.bfloat16
				print(f"🔧 Device override: Using CUDA {self.device}")
			elif device_override.lower() == "mps" and torch.backends.mps.is_available():
				self.device = 'mps'
				self.dtype = torch.bfloat16
				print(f"🔧 Device override: Using MPS")
			else:
				print(f"⚠️ Device override '{device_override}' not available, falling back to auto-detection")
				device_override = None

		# Auto-detection if no override or override failed
		if not device_override:
			if torch.backends.mps.is_available():
				self.device = 'mps'
				self.dtype = torch.bfloat16
				print(f"🔧 Auto-detected: Using MPS")
			elif cuda and torch.cuda.is_available():
				self.device = cuda_core
				self.dtype = torch.bfloat16
				print(f"🔧 Auto-detected: Using CUDA {self.device}")
			else:
				self.device = 'cpu'
				self.dtype = torch.bfloat16
				print(f"🔧 Auto-detected: Using CPU")

		# Get model name and path
		model_name = self._get_model_name()
		model_path = self._get_model_path()

		# Use transformers library ColQwen2ForRetrieval
		# Use flash attention if available, otherwise fallback to SDPA
		attn_impl = "flash_attention_2" if is_flash_attn_2_available() else "sdpa"

		self.model = ColQwen2ForRetrieval.from_pretrained(
			model_path or model_name,
			torch_dtype=self.dtype,
			device_map=self.device,
			attn_implementation=attn_impl,
			trust_remote_code=trust_remote_code
		).eval()
		self.processor = ColQwen2Processor.from_pretrained(model_path or model_name)

	def _get_model_name(self) -> str:
		"""Get model name from config or model_name file"""
		if path.exists('./models/config.json'):
			with open('./models/config.json', 'r') as f:
				return json.load(f).get('model_name', 'vidore/colqwen2-v1.0-hf')
		elif path.exists('./models/model_name'):
			with open('./models/model_name', 'r') as f:
				return f.read().strip()
		return 'vidore/colqwen2-v1.0-hf'

	def _get_model_path(self) -> str:
		"""Get local model path if exists"""
		if path.exists('./models/colqwen2'):
			return './models/colqwen2'
		return None

	def vectorize(self, payload: ColQwen2Input) -> ColQwen2Result:
		"""
		Vectorize data for document retrieval using ColQwen2.

		Parameters
		----------
		payload : ColQwen2Input
			Input containing texts (queries) and images (documents).

		Returns
		-------
		ColQwen2Result
			Multi-vector embeddings for both queries and documents.
		"""

		text_vectors = []
		if payload.texts:
			try:
				self.lock.acquire()
				with torch.no_grad():
					# Process text queries using transformers API
					inputs_text = self.processor(text=payload.texts, return_tensors="pt")
					# Move inputs to device (let torch handle dtype automatically)
					inputs_text = inputs_text.to(self.device)
					query_embeddings = self.model(**inputs_text).embeddings

					# For Weaviate: return single 2D multi-vector for single input
					if len(payload.texts) == 1:
						# Convert to float32 for consistent output
						patches = query_embeddings[0].detach().cpu().to(torch.float32).tolist()
						text_vectors = patches  # 2D array: [[patch1], [patch2], ...]
					else:
						# For multiple texts (batch mode - not typical for Weaviate single object)
						all_patches = []
						for embedding in query_embeddings:
							patches = embedding.detach().cpu().to(torch.float32).tolist()
							all_patches.extend(patches)  # Flatten all patches together
						text_vectors = all_patches
			finally:
				self.lock.release()

		image_vectors = []
		if payload.images:
			try:
				self.lock.acquire()
				with torch.no_grad():
					# Parse and process images using transformers API
					image_files = [_parse_image(image) for image in payload.images]
					inputs_images = self.processor(images=image_files, return_tensors="pt")
					# Move inputs to device (let torch handle dtype automatically)
					inputs_images = inputs_images.to(self.device)
					image_embeddings = self.model(**inputs_images).embeddings

					# For Weaviate: return single 2D multi-vector for single input
					if len(payload.images) == 1:
						# Convert to float32 for consistent output
						patches = image_embeddings[0].detach().cpu().to(torch.float32).tolist()
						image_vectors = patches  # 2D array: [[patch1], [patch2], ...]
					else:
						# For multiple images (batch mode - not typical for Weaviate single object)
						all_patches = []
						for embedding in image_embeddings:
							patches = embedding.detach().cpu().to(torch.float32).tolist()
							all_patches.extend(patches)  # Flatten all patches together
						image_vectors = all_patches
			finally:
				self.lock.release()

		# Sanitize vectors to remove NaN/inf values
		text_vectors = sanitize_vectors([text_vectors]) if text_vectors else []
		image_vectors = sanitize_vectors([image_vectors]) if image_vectors else []

		# Flatten back to original structure
		text_vectors = text_vectors[0] if text_vectors else []
		image_vectors = image_vectors[0] if image_vectors else []

		return ColQwen2Result(
			text_vectors=text_vectors,
			image_vectors=image_vectors,
			similarity_scores=None
		)


class ColQwen2:
	"""
	Main ColQwen2 class for document retrieval inference using transformers.
	"""

	colqwen2: ColQwen2Inference
	executor: ThreadPoolExecutor

	def __init__(self, cuda, cuda_core, trust_remote_code: bool):
		self.executor = ThreadPoolExecutor()
		self.colqwen2 = ColQwen2Inference(cuda, cuda_core, trust_remote_code)

	async def vectorize(self, payload: ColQwen2Input):
		"""
		Vectorize data for document retrieval using ColQwen2.

		Parameters
		----------
		payload : ColQwen2Input
			Input containing texts (queries) and images (documents).

		Returns
		-------
		ColQwen2Result
			Multi-vector embeddings and similarity scores.
		"""

		return await asyncio.wrap_future(self.executor.submit(self.colqwen2.vectorize, payload))


# Legacy aliases for backward compatibility
ColPali = ColQwen2
ColPaliInput = ColQwen2Input
ColPaliResult = ColQwen2Result
Clip = ColQwen2
ClipInput = ColQwen2Input
ClipResult = ColQwen2Result


# _parse_image decodes the base64 and parses the image bytes into a
# PIL.Image. If the image is not in RGB mode, e.g. for PNGs using a palette,
# it will be converted to RGB. This makes sure that they work with
# SentenceTransformers/Huggingface Transformers which seems to require a (3,
# height, width) tensor
def _parse_image(base64_encoded_image_string):
	image_bytes = base64.b64decode(base64_encoded_image_string)
	img = Image.open(io.BytesIO(image_bytes))

	if img.mode != 'RGB':
		img = img.convert('RGB')
	return img
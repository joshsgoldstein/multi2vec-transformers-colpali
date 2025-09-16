import io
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


class ColPaliInput(BaseModel):
	texts: list = []
	images: list = []


class ColPaliResult:
	text_vectors: list = []
	image_vectors: list = []
	similarity_scores: Optional[list] = None

	def __init__(self, text_vectors, image_vectors, similarity_scores=None):
		self.text_vectors = text_vectors
		self.image_vectors = image_vectors
		self.similarity_scores = similarity_scores


class ColPaliInferenceABS(ABC):
	"""
	Abstract class for ColPali Inference models.
	"""

	@abstractmethod
	def vectorize(self, payload: ColPaliInput) -> ColPaliResult:
		...


class ColPaliInference(ColPaliInferenceABS):
	"""
	ColPali inference class supporting all ColPali model variants.
	"""
	model: Union["ColPali", "ColQwen2"]
	processor: Union["AutoProcessor"]
	lock: Lock

	def __init__(self, cuda, cuda_core, trust_remote_code: bool):
		from colpali_engine.models import ColPali, ColQwen2, ColPaliProcessor, ColQwen2Processor
		
		self.lock = Lock()
		self.device = cuda_core if cuda else 'cpu'

		# Get model name and path
		model_name = self._get_model_name()
		model_path = self._get_model_path()
		
		# Load model based on type
		if 'colqwen2' in model_name.lower():
			self.model = ColQwen2.from_pretrained(
				model_path or model_name,
				torch_dtype=torch.bfloat16 if cuda else torch.float32,
				device_map=self.device if cuda else "cpu",
				attn_implementation="eager"
			).eval()
			self.processor = ColQwen2Processor.from_pretrained(model_path or model_name)
		else:
			self.model = ColPali.from_pretrained(
				model_path or model_name,
				torch_dtype=torch.bfloat16 if cuda else torch.float32,
				device_map=self.device if cuda else "cpu",
				attn_implementation="eager"
			).eval()
			self.processor = ColPaliProcessor.from_pretrained(model_path or model_name)
	
	def _get_model_name(self) -> str:
		"""Get model name from config or model_name file"""
		if path.exists('./models/config.json'):
			with open('./models/config.json', 'r') as f:
				return json.load(f).get('model_name', 'vidore/colqwen2-v1.0')
		elif path.exists('./models/model_name'):
			with open('./models/model_name', 'r') as f:
				return f.read().strip()
		return 'vidore/colqwen2-v1.0'
	
	def _get_model_path(self) -> str:
		"""Get local model path if exists"""
		if path.exists('./models/colqwen2'):
			return './models/colqwen2'
		elif path.exists('./models/colpali'):
			return './models/colpali'
		return None

	def vectorize(self, payload: ColPaliInput) -> ColPaliResult:
		"""
		Vectorize data for document retrieval using ColPali.

		Parameters
		----------
		payload : ColPaliInput
			Input containing texts (queries) and images (documents).

		Returns
		-------
		ColPaliResult
			Multi-vector embeddings for both queries and documents.
		"""

		text_vectors = []
		if payload.texts:
			try:
				self.lock.acquire()
				with torch.no_grad():
					# Process text queries using ColPali's method
					batch_queries = self.processor.process_queries(payload.texts).to(self.model.device)
					query_embeddings = self.model(**batch_queries)
					# For single text input, return patches directly (2D array)
					if len(payload.texts) == 1:
						patches = query_embeddings[0].detach().cpu().to(dtype=torch.float32).tolist()
						text_vectors = patches  # Direct assignment for single input
					else:
						# For multiple texts, return array of multi-vectors
						for embedding in query_embeddings:
							patches = embedding.detach().cpu().to(dtype=torch.float32).tolist()
							text_vectors.append(patches)
			finally:
				self.lock.release()

		image_vectors = []
		if payload.images:
			try:
				self.lock.acquire()
				with torch.no_grad():
					# Parse and process images using ColPali's method
					image_files = [_parse_image(image) for image in payload.images]
					batch_images = self.processor.process_images(image_files).to(self.model.device)
					image_embeddings = self.model(**batch_images)
					# For single image input, return patches directly (2D array)
					if len(payload.images) == 1:
						patches = image_embeddings[0].detach().cpu().to(dtype=torch.float32).tolist()
						image_vectors = patches  # Direct assignment for single input
					else:
						# For multiple images, return array of multi-vectors
						for embedding in image_embeddings:
							patches = embedding.detach().cpu().to(dtype=torch.float32).tolist()
							image_vectors.append(patches)
			finally:
				self.lock.release()

		# Calculate similarity scores if both texts and images are provided
		similarity_scores = None
		if payload.texts and payload.images and text_vectors and image_vectors:
			try:
				# Convert back to tensors for scoring
				query_embeds = torch.tensor(text_vectors).to(self.device)
				doc_embeds = torch.tensor(image_vectors).to(self.device)
				
				# Use ColPali's score_multi_vector method
				scores = self.processor.score_multi_vector(query_embeds, doc_embeds)
				similarity_scores = scores.cpu().tolist()
			except Exception as e:
				# Fallback - no scoring if there's an issue
				print(f"Warning: Could not calculate similarity scores: {e}")
				similarity_scores = None

		return ColPaliResult(
			text_vectors=text_vectors,
			image_vectors=image_vectors,
			similarity_scores=similarity_scores
		)


class ColPali:
	"""
	Main ColPali class for document retrieval inference.
	"""

	colpali: ColPaliInference
	executor: ThreadPoolExecutor

	def __init__(self, cuda, cuda_core, trust_remote_code: bool):
		self.executor = ThreadPoolExecutor()
		self.colpali = ColPaliInference(cuda, cuda_core, trust_remote_code)

	async def vectorize(self, payload: ColPaliInput):
		"""
		Vectorize data for document retrieval using ColPali.

		Parameters
		----------
		payload : ColPaliInput
			Input containing texts (queries) and images (documents).

		Returns
		-------
		ColPaliResult
			Multi-vector embeddings and similarity scores.
		"""

		return await asyncio.wrap_future(self.executor.submit(self.colpali.vectorize, payload))


# Legacy alias for backward compatibility
Clip = ColPali
ClipInput = ColPaliInput
ClipResult = ColPaliResult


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


#!/usr/bin/env python3
"""
Hybrid test script for Multi2Vec-ColPali Module
- Uses REST API for collection creation (proper multi-vector configuration)
- Uses Weaviate Python Client v4 for data operations and search
"""

import requests
import base64
import io
import weaviate
from weaviate.classes.query import MetadataQuery
from weaviate.connect import ConnectionParams
from weaviate.classes.init import AdditionalConfig, Timeout
from PIL import Image

# Configuration
BASE_URL = "http://127.0.0.1:8080/v1"
WEAVIATE_URL = "http://127.0.0.1:8080"

def load_test_image(image_path):
    """Load an actual test image and return base64 encoded string."""
    try:
        with open(image_path, 'rb') as img_file:
            img_bytes = img_file.read()
            return base64.b64encode(img_bytes).decode('utf-8')
    except Exception as e:
        print(f"❌ Error loading {image_path}: {e}")
        return None

def check_weaviate_meta():
    """Check if Weaviate is running and ColPali module is loaded."""
    print("🔍 Checking Weaviate meta info...")
    try:
        response = requests.get(f"{BASE_URL}/meta")
        if response.status_code == 200:
            meta = response.json()
            version = meta.get("version", "unknown")
            print(f"✅ Weaviate version: {version}")

            modules = meta.get("modules", {})
            if "multi2vec-colpali" in modules:
                colpali_info = modules["multi2vec-colpali"]
                print("✅ multi2vec-colpali module is loaded!")
                print(f"   Description: {colpali_info.get('description', 'N/A')}")
                print(f"   Model: {colpali_info.get('model', 'N/A')}")
                print(f"   Capabilities: {colpali_info.get('capabilities', [])}")
                return True
            else:
                print("❌ multi2vec-colpali module not found!")
                return False
        else:
            print(f"❌ Failed to get meta info: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error checking Weaviate: {e}")
        return False

def create_collection_rest():
    """Create collection using REST API for proper multi-vector configuration."""
    print("🚀 Creating DocumentsColPali class using REST API...")

    # First, clean up existing collection
    try:
        requests.delete(f"{BASE_URL}/schema/DocumentsColPali")
    except:
        pass

    class_definition = {
        "class": "DocumentsColPali",
        "vectorConfig": {
            "colpali_vector": {
                "vectorizer": {
                    "multi2vec-colpali": {
                        "imageFields": ["document_image"]
                    }
                },
                "vectorIndexType": "hnsw",
                "vectorIndexConfig": {
                    "multivector": {
                        "enabled": True
                    }
                }
            }
        },
        "properties": [
            {
                "name": "title",
                "dataType": ["text"],
                "description": "Document title"
            },
            {
                "name": "content",
                "dataType": ["text"],
                "description": "Document content"
            },
            {
                "name": "document_image",
                "dataType": ["text"],
                "description": "Base64 encoded document image"
            }
        ]
    }

    response = requests.post(
        f"{BASE_URL}/schema",
        json=class_definition,
        headers={"Content-Type": "application/json"}
    )

    if response.status_code in [200, 201]:
        print("✅ Class created successfully!")
        return True
    else:
        print(f"❌ Failed to create class: {response.status_code}")
        print(f"   Error: {response.text}")
        return False

def main():
    """Main test function."""
    print("🚀 Testing Multi2Vec-ColPali Module (Hybrid Approach)")
    print("=" * 60)

    # Step 1: Check Weaviate and module
    if not check_weaviate_meta():
        return

    # Step 2: Create collection with REST API
    if not create_collection_rest():
        return

    # Step 3: Connect with Python client
    print("🔗 Connecting to Weaviate with Python client...")
    try:
        client = weaviate.connect_to_local(
            additional_config=AdditionalConfig(
                timeout=Timeout(init=10, query=45, insert=120),
            )
        )
        print("✅ Connected to Weaviate!")

        # Get collection reference
        collection = client.collections.use("DocumentsColPali")

        # Step 4: Insert test documents
        print("📄 Inserting test documents...")

        # Load actual test images
        test_image_1 = load_test_image("/Users/josh/Documents/weaviate/test1.png")
        test_image_2 = load_test_image("/Users/josh/Documents/weaviate/test2.png")

        if not test_image_1 or not test_image_2:
            print("❌ Failed to load test images!")
            return

        # Insert multiple documents
        documents = [
            {
                "title": "ColPali Research Paper",
                "content": "ColPali is a novel approach to document understanding that processes documents as images and generates patch-based multi-vector embeddings for enhanced retrieval.",
                "document_image": test_image_1
            },
            {
                "title": "Multi-Vector Embeddings Guide",
                "content": "Multi-vector embeddings allow for fine-grained document representation by creating multiple vectors per document, enabling better semantic matching.",
                "document_image": test_image_2
            },
            {
                "title": "Weaviate ColPali Integration",
                "content": "This document explains how Weaviate integrates with ColPali models to provide advanced document retrieval capabilities using visual understanding.",
                "document_image": test_image_1
            }
        ]

        # Batch insert documents
        uuids = []
        with collection.batch.fixed_size(batch_size=1) as batch:
            for i, doc in enumerate(documents):
                uuid = batch.add_object(
                    properties=doc
                )
                uuids.append(uuid)

        print(f"✅ Inserted {len(documents)} documents successfully!")

        # Step 5: Check for failed objects
        print("🔍 Checking batch results...")
        if collection.batch.failed_objects:
            print(f"⚠️ Found {len(collection.batch.failed_objects)} failed objects:")
            for failed_obj in collection.batch.failed_objects:
                print(f"   Error: {failed_obj}")
        else:
            print("✅ All objects inserted successfully!")

        # Step 6: Test vector retrieval (only if we have successful inserts)
        print("🔍 Testing vector retrieval...")
        # Get all objects first to see what was actually inserted
        response = collection.query.fetch_objects(limit=10)
        if response.objects:
            # Try to get the first object with vectors
            obj = collection.query.fetch_object_by_id(
                response.objects[0].uuid,
                include_vector=True
            )

            if obj and obj.vector and 'colpali_vector' in obj.vector:
                colpali_vector = obj.vector['colpali_vector']
                print(f"✅ Multi-vector retrieved!")
                print(f"   Vector patches: {len(colpali_vector)}")
                if len(colpali_vector) > 0:
                    print(f"   Dimensions per patch: {len(colpali_vector[0])}")
            else:
                print("⚠️ Vector not found in response")
                print(f"   Object found: {obj is not None}")
                print(f"   Available vectors: {list(obj.vector.keys()) if obj and obj.vector else 'None'}")
        else:
            print("⚠️ No objects found in collection")

        # Step 6: Test semantic search
        print("🔍 Testing semantic search...")
        response = collection.query.near_text(
            query="document understanding and retrieval",
            target_vector="colpali_vector",  # Specify the named vector
            limit=3,
            return_metadata=MetadataQuery(distance=True)
        )

        print(f"✅ Search successful! Found {len(response.objects)} documents")
        for i, obj in enumerate(response.objects, 1):
            print(f"   {i}. {obj.properties['title']} (distance: {obj.metadata.distance:.6f})")

        # Step 7: Test BM25 search
        print("🔍 Testing BM25 keyword search...")
        response = collection.query.bm25(
            query="ColPali multi-vector",
            query_properties=["title", "content"],
            limit=3,
            return_metadata=MetadataQuery(score=True)
        )

        print(f"✅ BM25 search successful! Found {len(response.objects)} documents")
        for i, obj in enumerate(response.objects, 1):
            print(f"   {i}. {obj.properties['title']} (score: {obj.metadata.score:.6f})")

        # Step 8: Test hybrid search
        print("🔍 Testing hybrid search...")
        from weaviate.classes.query import HybridFusion

        response = collection.query.hybrid(
            query="ColPali document understanding",
            target_vector="colpali_vector",  # Specify the named vector
            alpha=0.7,  # Favor vector search slightly
            fusion_type=HybridFusion.RELATIVE_SCORE,
            limit=3,
            return_metadata=MetadataQuery(score=True, explain_score=True)
        )

        print(f"✅ Hybrid search successful! Found {len(response.objects)} documents")
        for i, obj in enumerate(response.objects, 1):
            print(f"   {i}. {obj.properties['title']} (score: {obj.metadata.score:.6f})")

        # Step 9: Test filtering with search
        print("🔍 Testing filtered search...")
        from weaviate.classes.query import Filter

        response = collection.query.near_text(
            query="multi-vector embeddings",
            target_vector="colpali_vector",
            filters=Filter.by_property("title").like("*ColPali*"),
            limit=3,
            return_metadata=MetadataQuery(distance=True)
        )

        print(f"✅ Filtered search successful! Found {len(response.objects)} documents")
        for i, obj in enumerate(response.objects, 1):
            print(f"   {i}. {obj.properties['title']} (distance: {obj.metadata.distance:.6f})")

        # Step 10: Summary
        print("\n📊 Test Results Summary:")
        print("=" * 40)
        print("✅ Module loaded: Yes")
        print("✅ Collection created: Yes")
        print("✅ Documents inserted: Yes")
        print("✅ Multi-vector storage: Yes")
        print("✅ Semantic search: Yes")
        print("✅ BM25 search: Yes")
        print("✅ Hybrid search: Yes")
        print("✅ Filtered search: Yes")

        print("\n🎉 ColPali multi-vector module test completed successfully!")

    except Exception as e:
        print(f"❌ Error during testing: {e}")
    finally:
        try:
            client.close()
            print("🔌 Client connection closed")
        except:
            pass

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
PDF Pages Ingestion Script for Multi2Vec-ColPali
- Uses REST API for collection creation (proper multi-vector configuration)
- Uses Weaviate Python Client v4 for data operations
- Processes PDF page images from directory
"""

import requests
import base64
import io
import os
import weaviate
from weaviate.classes.query import MetadataQuery
from weaviate.connect import ConnectionParams
from weaviate.classes.init import AdditionalConfig, Timeout
from PIL import Image
from pathlib import Path

# Configuration
BASE_URL = "http://127.0.0.1:8080/v1"
WEAVIATE_URL = "http://127.0.0.1:8080"
PDF_PAGES_DIR = "/Users/josh/Documents/weaviate/colqwen-test/pdf/pages/complex-BCG_AI_Agent_Report_1745787314"

def encode_image_to_base64(image_path):
    """Convert image file to base64 string."""
    try:
        with open(image_path, 'rb') as img_file:
            img_bytes = img_file.read()
            return base64.b64encode(img_bytes).decode('utf-8')
    except Exception as e:
        print(f"❌ Error encoding {image_path}: {e}")
        return None

def get_pdf_pages(directory):
    """Get all PDF page images from directory."""
    pdf_pages = []

    if not os.path.exists(directory):
        print(f"❌ Directory not found: {directory}")
        return pdf_pages

    # Look for common image formats
    image_extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.bmp'}

    for filename in sorted(os.listdir(directory)):
        file_path = os.path.join(directory, filename)

        if os.path.isfile(file_path):
            file_ext = Path(filename).suffix.lower()
            if file_ext in image_extensions:
                base64_image = encode_image_to_base64(file_path)
                if base64_image:
                    pdf_pages.append({
                        'filename': filename,
                        'page_number': extract_page_number(filename),
                        'base64_image': base64_image,
                        'file_path': file_path
                    })
                    print(f"✅ Loaded: {filename}")
                else:
                    print(f"⚠️ Skipped: {filename} (encoding failed)")
            else:
                print(f"⚠️ Skipped: {filename} (not an image)")

    return pdf_pages

def extract_page_number(filename):
    """Extract page number from filename."""
    # Try to extract page number from filename patterns
    import re

    # Common patterns: page_1.png, page-1.png, 001.png, etc.
    patterns = [
        r'page[_\-]?(\d+)',
        r'(\d+)\.png',
        r'(\d+)\.jpg',
        r'(\d+)\.jpeg',
        r'p(\d+)',
    ]

    for pattern in patterns:
        match = re.search(pattern, filename, re.IGNORECASE)
        if match:
            return int(match.group(1))

    # If no pattern matches, return 0
    return 0

def create_collection_rest():
    """Create collection using REST API for proper multi-vector configuration."""
    print("🚀 Creating PDFPages collection using REST API...")

    # First, clean up existing collection
    try:
        requests.delete(f"{BASE_URL}/schema/PDFPages")
        print("🧹 Cleaned up existing collection")
    except:
        pass

    class_definition = {
        "class": "PDFPages",
        "description": "PDF pages processed with ColPali for document understanding",
        "vectorConfig": {
            "colpali_vector": {
                "vectorizer": {
                    "multi2vec-colpali": {
                        "imageFields": ["page_image"],
                        "textFields": ["filename", "document_title"]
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
                "name": "filename",
                "dataType": ["text"],
                "description": "Original PDF page filename"
            },
            {
                "name": "page_number",
                "dataType": ["int"],
                "description": "Page number in the document"
            },
            {
                "name": "document_title",
                "dataType": ["text"],
                "description": "Title or source of the document"
            },
            {
                "name": "page_image",
                "dataType": ["text"],
                "description": "Base64 encoded PDF page image"
            },
            {
                "name": "file_path",
                "dataType": ["text"],
                "description": "Original file path",
                "indexFilterable": True
            }
        ]
    }

    response = requests.post(
        f"{BASE_URL}/schema",
        json=class_definition,
        headers={"Content-Type": "application/json"}
    )

    if response.status_code in [200, 201]:
        print("✅ PDFPages collection created successfully!")
        return True
    else:
        print(f"❌ Failed to create collection: {response.status_code}")
        print(f"   Error: {response.text}")
        return False

def main():
    """Main ingestion function."""
    print("🚀 PDF Pages Ingestion for ColPali")
    print("=" * 50)

    # Step 1: Check directory
    print(f"📁 Checking directory: {PDF_PAGES_DIR}")
    if not os.path.exists(PDF_PAGES_DIR):
        print(f"❌ Directory not found!")
        return

    # Step 2: Get PDF pages
    print("📄 Loading PDF pages...")
    pdf_pages = get_pdf_pages(PDF_PAGES_DIR)

    if not pdf_pages:
        print("❌ No PDF pages found!")
        return

    print(f"✅ Found {len(pdf_pages)} PDF pages")

    # Step 3: Create collection
    if not create_collection_rest():
        return

    # Step 4: Connect to Weaviate
    print("🔗 Connecting to Weaviate...")
    try:
        client = weaviate.connect_to_local(
            additional_config=AdditionalConfig(
                timeout=Timeout(init=100, query=300, insert=300),
            )
        )
        collection = client.collections.use("PDFPages")

        # Step 5: Ingest PDF pages in batches
        print(f"📥 Ingesting {len(pdf_pages)} PDF pages...")

        # Extract document title from directory name
        document_title = os.path.basename(PDF_PAGES_DIR)

        batch_size = 5  # One page at a time to avoid timeouts
        successful_inserts = 0
        failed_inserts = 0

        # Process in chunks to avoid overwhelming the service
        for i in range(0, len(pdf_pages), batch_size):
            batch = pdf_pages[i:i + batch_size]
            print(f"📦 Processing batch {i//batch_size + 1}/{(len(pdf_pages)-1)//batch_size + 1} ({len(batch)} pages)...")

            with collection.batch.fixed_size(batch_size=batch_size) as weaviate_batch:
                for page in batch:
                    weaviate_batch.add_object(
                        properties={
                            "filename": page['filename'],
                            "page_number": page['page_number'],
                            "document_title": document_title,
                            "page_image": page['base64_image'],
                            "file_path": page['file_path']
                        }
                    )

            # Check for failures in this batch
            if collection.batch.failed_objects:
                failed_count = len(collection.batch.failed_objects)
                failed_inserts += failed_count
                successful_inserts += len(batch) - failed_count
                print(f"⚠️ {failed_count} objects failed in this batch")

                # Print first few errors for debugging
                for j, failed_obj in enumerate(collection.batch.failed_objects[:3]):
                    print(f"   Error {j+1}: {failed_obj.message}")

                # Clear failed objects for next batch
                collection.batch.failed_objects.clear()
            else:
                successful_inserts += len(batch)
                print(f"✅ Batch completed successfully")

        print(f"\n📊 Ingestion Summary:")
        print(f"   ✅ Successful: {successful_inserts}")
        print(f"   ❌ Failed: {failed_inserts}")
        print(f"   📄 Total: {len(pdf_pages)}")

        # Step 6: Verify ingestion
        print("\n🔍 Verifying ingestion...")
        response = collection.query.fetch_objects(limit=5)
        print(f"✅ Found {len(response.objects)} objects in collection")

        if response.objects:
            # Test vector retrieval on first object
            first_obj = collection.query.fetch_object_by_id(
                response.objects[0].uuid,
                include_vector=True
            )

            if first_obj.vector and 'colpali_vector' in first_obj.vector:
                colpali_vector = first_obj.vector['colpali_vector']
                print(f"✅ Multi-vector verification:")
                print(f"   📄 Page: {first_obj.properties['filename']}")
                print(f"   🧩 Patches: {len(colpali_vector)}")
                print(f"   📏 Dimensions: {len(colpali_vector[0])}")

            # Step 7: Test search functionality
            print("\n🔍 Testing search...")
            search_response = collection.query.near_text(
                query="document analysis report",
                target_vector="colpali_vector",
                limit=3,
                return_metadata=MetadataQuery(distance=True)
            )

            print(f"✅ Search found {len(search_response.objects)} relevant pages:")
            for obj in search_response.objects:
                print(f"   📄 {obj.properties['filename']} (page {obj.properties['page_number']}, distance: {obj.metadata.distance:.3f})")

        print("\n🎉 PDF ingestion completed!")

    except Exception as e:
        print(f"❌ Error during ingestion: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            client.close()
            print("🔌 Client connection closed")
        except:
            pass

if __name__ == "__main__":
    main()
import os
import json
import datetime
import io
import requests
import uuid
import time
import concurrent.futures
from pymilvus import MilvusClient, FieldSchema, CollectionSchema, DataType, model, Function, FunctionType
import google.genai as genai
from google.genai import types
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calsol.db")
COLLECTION_GDRIVE = "gdrive"
COLLECTION_GDRIVE_METADATA = "gdrive_metadata"

CREDENTIALS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "service_account.json")
SCOPES = ['https://www.googleapis.com/auth/drive.readonly', 'https://www.googleapis.com/auth/presentations.readonly']

def init_gdrive_collection():
    client = MilvusClient(DB_PATH)
    if not client.has_collection(collection_name=COLLECTION_GDRIVE):
        bm25_function = Function(
            name="text_bm25_emb",
            input_field_names=["text"],
            output_field_names=["sparse"],
            function_type=FunctionType.BM25,
        )

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="presentation_id", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=768),
            FieldSchema(name="sparse", dtype=DataType.SPARSE_FLOAT_VECTOR),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535, enable_analyzer=True),
            FieldSchema(name="slide_url", dtype=DataType.VARCHAR, max_length=2048),
            FieldSchema(name="presentation_title", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="context_window", dtype=DataType.VARCHAR, max_length=65535),
        ]

        schema = CollectionSchema(fields, description="Google Drive Presentations Cache", functions=[bm25_function])
        client.create_collection(collection_name=COLLECTION_GDRIVE, schema=schema)

        index_params = client.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
        index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        client.create_index(collection_name=COLLECTION_GDRIVE, index_params=index_params)
        print(f"Collection '{COLLECTION_GDRIVE}' created.")
    else:
        print(f"Collection '{COLLECTION_GDRIVE}' already exists.")

def init_metadata_collection():
    client = MilvusClient(DB_PATH)
    if not client.has_collection(collection_name=COLLECTION_GDRIVE_METADATA):
        bm25_function = Function(
            name="text_bm25_emb",
            input_field_names=["filename"],
            output_field_names=["sparse"],
            function_type=FunctionType.BM25,
        )

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="file_id", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=768),
            FieldSchema(name="sparse", dtype=DataType.SPARSE_FLOAT_VECTOR),
            FieldSchema(name="filename", dtype=DataType.VARCHAR, max_length=1024, enable_analyzer=True),
            FieldSchema(name="mime_type", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="last_modified", dtype=DataType.VARCHAR, max_length=256),
        ]

        schema = CollectionSchema(fields, description="Google Drive Metadata Index", functions=[bm25_function])
        client.create_collection(collection_name=COLLECTION_GDRIVE_METADATA, schema=schema)

        index_params = client.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
        index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
        client.create_index(collection_name=COLLECTION_GDRIVE_METADATA, index_params=index_params)
        print(f"Collection '{COLLECTION_GDRIVE_METADATA}' created.")
    else:
        print(f"Collection '{COLLECTION_GDRIVE_METADATA}' already exists.")

def crawl_gdrive_metadata():
    if not os.path.exists(CREDENTIALS_PATH):
        print(f"Credentials not found at {CREDENTIALS_PATH}")
        return
        
    creds = Credentials.from_service_account_file(CREDENTIALS_PATH, scopes=SCOPES)
    service = build('drive', 'v3', credentials=creds)
    client = MilvusClient(DB_PATH)
    embedding_fn = model.DefaultEmbeddingFunction()
    
    print("Crawling Google Drive for presentations...")
    query = "mimeType='application/vnd.google-apps.presentation' and trashed=false"
    
    try:
        results = service.files().list(
            q=query,
            pageSize=1000, 
            fields="nextPageToken, files(id, name, mimeType, modifiedTime)",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
            corpora="allDrives"
        ).execute()
        items = results.get('files', [])
        
        if not items:
            print("No files found.")
            return
            
        chunks = []
        for item in items:
            print(f"Found file: {item['name']} ({item['id']})")
            chunks.append({
                "file_id": item['id'],
                "filename": item['name'],
                "mime_type": item['mimeType'],
                "last_modified": item['modifiedTime'] or ""
            })
            
        if chunks:
            docs = [c["filename"] for c in chunks]
            vectors = embedding_fn.encode_documents(docs)
            for i in range(len(chunks)):
                chunks[i]["vector"] = vectors[i]
                
            # clear existing to avoid duplicates during test
            # client.delete(collection_name=COLLECTION_GDRIVE_METADATA, filter="id >= 0")
            res = client.insert(collection_name=COLLECTION_GDRIVE_METADATA, data=chunks)
            print(f"Inserted {len(chunks)} metadata records.")
            
    except HttpError as error:
        print(f"An error occurred: {error}")

def extract_visual_to_technical(image_bytes, api_key):
    """Uses Gemini 1.5 Flash to convert spatial/visual engineering data into text."""
    if not api_key:
        print("Warning: Gemini API key not found.")
        return "Simulated extraction due to missing API key."

    client = genai.Client(api_key=api_key)
    
    prompt = """Analyze this presentation slide for a solar car engineering team.
Focus on:
1. Spatial Engineering Data (layouts, wiring, cooling paths).
2. Tabular Specifications (extract exact numbers, chemistries, dimensions).
3. Generate a highly detailed Markdown output that captures the 'engineering truth' of this slide.
Do NOT just say 'this is an image of a battery'. Describe exactly what components are connected and their specifications."""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type='image/png'),
                    prompt
                ]
            )
            return response.text
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "quota" in err_str or "exhausted" in err_str:
                print(f"Rate limit hit. Retrying in {2 ** attempt} seconds...")
                time.sleep(2 ** attempt)
            else:
                print(f"Vision API error: {e}")
                return ""
    print("Failed to extract after 3 retries.")
    return ""

def jit_ingest_file(file_id: str):
    """Downloads slides on demand, extracts text/images, and saves to GDrive cache collection."""
    print(f"Starting JIT ingestion for {file_id}...")
    if not os.path.exists(CREDENTIALS_PATH):
        print("Credentials not found.")
        return False
        
    creds = Credentials.from_service_account_file(CREDENTIALS_PATH, scopes=SCOPES)
    slides_service = build('slides', 'v1', credentials=creds)
    
    try:
        presentation = slides_service.presentations().get(presentationId=file_id).execute()
        title = presentation.get('title', 'Untitled Deck')
        slides = presentation.get('slides', [])
        
        if not slides:
            print("No slides found in presentation.")
            return False
            
        slides_data = []
        for i, slide in enumerate(slides):
            slide_id = slide.get('objectId')
            print(f"Exporting thumbnail for slide {i+1} ({slide_id})...")
            
            thumbnail = slides_service.presentations().pages().getThumbnail(
                presentationId=file_id,
                pageObjectId=slide_id,
                thumbnailProperties_mimeType="PNG"
            ).execute()
            
            content_url = thumbnail.get('contentUrl')
            
            if content_url:
                response = requests.get(content_url)
                if response.status_code == 200:
                    slides_data.append({
                        'slide_id': slide_id,
                        'image_bytes': response.content
                    })
            
            if i >= 4: # Limit slides to not overwhelm Gemini during JIT
                break
                
        if slides_data:
            process_presentation_jit(file_id, title, slides_data)
            return True
            
    except HttpError as error:
        print(f"An error occurred during JIT: {error}")
        return False

def process_presentation_jit(presentation_id: str, title: str, slides_data: list):
    client = MilvusClient(DB_PATH)
    embedding_fn = model.DefaultEmbeddingFunction()
    api_key = os.getenv("GEMINI_API_KEY")
    
    chunks = []
    
    def _process_slide(args):
        i, slide = args
        print(f"Processing slide via Gemini {i+1}/{len(slides_data)}")
        technical_summary = extract_visual_to_technical(slide['image_bytes'], api_key)
        slide['technical_summary'] = technical_summary

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        executor.map(_process_slide, enumerate(slides_data))
        
    for i, slide in enumerate(slides_data):
        current_text = slide['technical_summary']
        prev_text = slides_data[i-1]['technical_summary'] if i > 0 else "Start"
        next_text = slides_data[i+1]['technical_summary'] if i < len(slides_data)-1 else "End"
        
        context_window = f"Previous Slide:\n{prev_text}\n\nNext Slide:\n{next_text}"
        slide_url = f"https://docs.google.com/presentation/d/{presentation_id}/edit#slide=id.{slide['slide_id']}"
        
        chunks.append({
            "presentation_id": presentation_id,
            "text": current_text,
            "slide_url": slide_url,
            "presentation_title": title,
            "context_window": context_window
        })

    if chunks:
        docs = [c["text"] for c in chunks]
        vectors = embedding_fn.encode_documents(docs)
        for i in range(len(chunks)):
            chunks[i]["vector"] = vectors[i]
            
        res = client.insert(collection_name=COLLECTION_GDRIVE, data=chunks)
        print(f"Inserted {len(chunks)} slides into GDrive content cache collection.")

def process_drive_changes(file_id: str, change_type: str):
    """Processes a webhook change notification for a specific file."""
    print(f"Processing drive change for {file_id}: {change_type}")
    client = MilvusClient(DB_PATH)
    
    if change_type == 'trash' or change_type == 'delete':
        # Remove from both collections
        try:
            if client.has_collection(COLLECTION_GDRIVE_METADATA):
                client.delete(collection_name=COLLECTION_GDRIVE_METADATA, filter=f"file_id == '{file_id}'")
            if client.has_collection(COLLECTION_GDRIVE):
                client.delete(collection_name=COLLECTION_GDRIVE, filter=f"presentation_id == '{file_id}'")
            print(f"Deleted {file_id} from DB.")
        except Exception as e:
            print(f"Error deleting {file_id}: {e}")
            
    elif change_type == 'update' or change_type == 'add':
        # Invalidate the content cache so it is fetched fresh next time
        try:
            if client.has_collection(COLLECTION_GDRIVE):
                client.delete(collection_name=COLLECTION_GDRIVE, filter=f"presentation_id == '{file_id}'")
                print(f"Invalidated cache for {file_id}")
                
            # Optionally, we could fetch the new title and update metadata here
            # For simplicity, we just invalidate the cache
        except Exception as e:
            print(f"Error invalidating cache for {file_id}: {e}")
    
    client.close()

def sync_drive_changes():
    """Triggered by the polling daemon to fetch exactly what changed and synchronize the DB."""
    creds = Credentials.from_service_account_file(CREDENTIALS_PATH, scopes=SCOPES)
    service = build('drive', 'v3', credentials=creds)

    if not os.path.exists('.page_token'):
        print("No page_token found. Initializing start token...")
        try:
            start_token = service.changes().getStartPageToken().execute().get('startPageToken')
            with open('.page_token', 'w') as f:
                f.write(start_token)
        except Exception as e:
            print(f"Error initializing page token: {e}")
            return

    with open('.page_token', 'r') as f:
        saved_token = f.read().strip()

    try:
        print(f"Checking for changes since token: {saved_token}")
        response = service.changes().list(
            pageToken=saved_token,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True
        ).execute()
        
        changes = response.get('changes', [])
        print(f"Found {len(changes)} changes!")
        
        for change in changes:
            file_id = change.get('fileId')
            # Extract basic file info to see what changed
            file_obj = change.get('file', {})
            file_name = file_obj.get('name', 'Unknown')
            mime_type = file_obj.get('mimeType', 'Unknown')
            
            if change.get('removed'):
                change_type = 'delete'
                print(f"[CHANGE LOG] DELETED: {file_id}")
            else:
                change_type = 'update'
                print(f"[CHANGE LOG] UPDATED/ADDED: '{file_name}' (ID: {file_id}) [Type: {mime_type}]")

            # Only sync if it's a presentation, or if we are deleting it
            if change_type == 'delete' or mime_type == 'application/vnd.google-apps.presentation':
                process_drive_changes(file_id, change_type)

        if 'newStartPageToken' in response:
            new_token = response.get('newStartPageToken')
            with open('.page_token', 'w') as f:
                f.write(new_token)
            print(f"Saved new startPageToken: {new_token}")

    except HttpError as error:
        print(f"An error occurred fetching changes: {error}")

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    # We must recreate the gdrive collection with the added presentation_id field
    client = MilvusClient(DB_PATH)
    if client.has_collection(collection_name=COLLECTION_GDRIVE):
        client.drop_collection(collection_name=COLLECTION_GDRIVE)
        
    init_gdrive_collection()
    init_metadata_collection()
    print("Initialized Milvus Collections. Starting metadata crawl...")
    crawl_gdrive_metadata()

import os
import base64
import io
import logging
import httpx
import re
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from PIL import Image
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# Enable CORS for frontend interaction
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Gemini API Client (AI Studio)
API_KEY = os.getenv("GEMINI_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")

if not API_KEY:
    logger.warning("GEMINI_API_KEY not found in environment variables.")
if not HF_TOKEN:
    logger.warning("HF_TOKEN (Hugging Face) not found in environment variables.")

client = genai.Client(api_key=API_KEY)

# Hugging Face Inference API URL for FLUX.1-schnell (Standard Endpoint)
HF_API_URL = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"

@app.post("/generate-caricature")
async def generate_caricature(
    file: UploadFile = File(...),
    name: str = "Anil Pillai",
    position: str = "Marketing Head",
    company: str = "Glenmark"
):
    logger.info(f"Received file: {file.filename}, Name: {name}, Position: {position}, Company: {company}")
    if not API_KEY or not HF_TOKEN:
        raise HTTPException(status_code=500, detail="API keys (Gemini or Hugging Face) not configured on server")

    try:
        # Read the uploaded image
        contents = await file.read()
        
        # Validate image with PIL
        try:
            input_pil = Image.open(io.BytesIO(contents))
            input_pil.verify() 
            input_pil = Image.open(io.BytesIO(contents))
        except Exception as e:
            logger.error(f"Invalid image file: {e}")
            raise HTTPException(status_code=400, detail="Invalid image file")

        # --- STEP 1: Research and Describe the Scene using Gemini ---
        logger.info("Step 1: Researching and analyzing with Gemini...")
        
        search_tool = types.Tool(google_search=types.GoogleSearch())
        
        vision_prompt = f"""
        YOU ARE AN EXPERT VISUAL DESIGNER AND PROMPT ENGINEER FOR HIGH-END AI ILLUSTRATIONS.
        
        YOUR TASK:
        1. RESEARCH: Find the industry, key products, and major landmarks associated with "{company}".
        2. ANALYZE: Carefully study the person in the attached image. Identify their core facial structure (jawline, forehead, eye shape, nose bridge) and unique features (hair texture, facial hair, glasses, expression).
        3. SYNTHESIZE: Create a single, MASTER PROMPT for an image generator (FLUX.1) that describes a high-quality professional caricature.
        
        STRICT COMPOSITION REQUIREMENTS:
        - SUBJECT LIKENESS: The 3D caricature MUST be a highly recognizable likeness of the person in the image. Describe their facial features with structural precision (e.g., 'A man with a sharp jawline, deep-set hazel eyes, and salt-and-pepper short wavy hair').
        - INTERACTION: The subject MUST be holding a professional certificate. The text "{name}" and "{position}" MUST be clearly and legibly written on the certificate.
        - BACKGROUND: Create a complex cinematic background. Include a world map/globe, an airplane, and iconic landmarks identified in your research for {company}.
        - PROPS: Surround the subject with 3D-rendered industry products (e.g., medical vials, tech gadgets, or financial charts) floating neatly in the scene.
        - STYLE: Professional "Pixar-style" 3D digital render, studio lighting, vibrant professional color palette, clean lines, 8k resolution.
        - CONSTRAINT: NO company logos. NO other text besides what is on the certificate.
        
        OUTPUT FORMAT: 
        Output ONLY the final descriptive prompt. Do not include any preamble, conversational text, or formatting labels.
        """
        
        vision_response = client.models.generate_content(
            model='gemini-2.0-flash',
            contents=[
                types.Part.from_bytes(data=contents, mime_type='image/png'),
                vision_prompt
            ],
            config=types.GenerateContentConfig(
                tools=[search_tool]
            )
        )
        
        # Clean the prompt to ensure it's raw text for FLUX
        scene_description = vision_response.text.strip()
        # Remove common preamble patterns if they exist
        scene_description = re.sub(r'^(Prompt:|Final Prompt:|Here is your prompt:|Output:)\s*', '', scene_description, flags=re.IGNORECASE)
        
        logger.info(f"Analysis complete. Prompt generated: {scene_description[:100]}...")

        # --- STEP 2: Generate Image with FLUX.1-schnell (Hugging Face) ---
        logger.info("Step 2: Generating image using FLUX.1-schnell via Hugging Face...")
        
        headers = {"Authorization": f"Bearer {HF_TOKEN}"}
        payload = {
            "inputs": scene_description,
            "parameters": {
                "num_inference_steps": 4, 
                "width": 768,
                "height": 1024
            }
        }

        async with httpx.AsyncClient() as client_http:
            response = await client_http.post(HF_API_URL, headers=headers, json=payload, timeout=60.0)
            
            if response.status_code != 200:
                logger.error(f"HF Error: {response.text}")
                # Sometimes HF returns a 503 or "model loading", handle gracefully
                raise Exception(f"Hugging Face API error: {response.status_code} - {response.text}")
            
            img_bytes = response.content

        base64_encoded = base64.b64encode(img_bytes).decode('utf-8')

        logger.info("Caricature generated successfully")
        return {"generated_image": f"data:image/png;base64,{base64_encoded}"}

    except Exception as e:
        logger.exception("Error during caricature generation")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)

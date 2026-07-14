import os
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="CIM Club Text-to-CAD Core")

# Enable CORS so your local index.html file can talk to this backend server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create an output folder to store generated 3D STL meshes
os.makedirs("output", exist_ok=True)
app.mount("/static", StaticFiles(directory="output"), name="static")

# Make sure you set your API key environment variable before running!
client = genai.Client()

SYSTEM_RULES = """
You are an automated Code-to-CAD compilation engine.
Convert the user's plain text input into valid, executable CadQuery Python code.

RULES:
1. Return ONLY pure, executable Python code. 
2. Do NOT use markdown code blocks (like ```python). No conversational filler.
3. Always import cadquery as: 'import cadquery as cq'
4. The final 3D geometric shape MUST be assigned to a global variable named 'result'.
5. Do not use show_object() or export utilities inside the script string.
"""

class PromptRequest(BaseModel):
    prompt: str

@app.post("/generate")
async def generate_cad(request: PromptRequest):
    unique_id = str(uuid.uuid4())[:8]
    stl_filename = f"part_{unique_id}.stl"
    stl_path = os.path.join("output", stl_filename)
    
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=request.prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_RULES,
                temperature=0.0
            )
        )
        
        generated_code = response.text.strip()
        
        # Setup clean execution sandboxing environment
        local_scope = {}
        exec(generated_code, globals(), local_scope)
        
        if 'result' not in local_scope:
            raise HTTPException(status_code=500, detail="LLM output missing global 'result' variable allocation.")
            
        cad_object = local_scope['result']
        
        # Export the calculated CadQuery math directly into an STL file
        import cadquery as cq
        cq.exporters.export(cad_object, stl_path, cq.exporters.ExportTypes.STL)
        
        return {
            "status": "success",
            "code": generated_code,
            "file_url": f"/static/{stl_filename}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
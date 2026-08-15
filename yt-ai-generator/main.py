import os
import time
import shutil
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from engine import VideoGenerator

app = FastAPI(title="YT Create AI Engine")

# Enable CORS for Web / React Frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

generator = VideoGenerator()

# In-memory database for job statuses
jobs = {}

def process_video_job(job_id: str, video_prompt: str, script_text: str, image_path: Optional[str] = None):
    """Background execution job to prevent HTTP timeouts during AI rendering."""
    try:
        jobs[job_id] = {
            "status": "processing",
            "message": "Generating character video and Gujarati voiceover..."
        }
        
        # Step 1: Generate AI Video via Replicate (passing character image_path)
        raw_video_path = generator.generate_video_from_prompt(
            visual_prompt=video_prompt, 
            image_path=image_path
        )
        
        # Step 2: Generate Native Gujarati AI Speech
        raw_audio_path = generator.generate_speech(script_text)
        
        # Step 3: Merge both using FFmpeg
        final_video_file = generator.merge_audio_video(raw_video_path, raw_audio_path)
        
        jobs[job_id] = {
            "status": "completed",
            "message": "Video generated successfully with Gujarati voiceover!",
            "output_file": os.path.abspath(final_video_file)
        }
    except Exception as e:
        jobs[job_id] = {
            "status": "failed",
            "error": str(e)
        }
    finally:
        # Clean up temporary uploaded image file if present
        if image_path and os.path.exists(image_path):
            try:
                os.remove(image_path)
            except Exception:
                pass


@app.get("/")
def read_root():
    return {"status": "online", "message": "YT Create AI Generator is running."}


@app.post("/api/generate-async")
async def generate_async(
    background_tasks: BackgroundTasks,
    video_prompt: str = Form(...),
    script_text: str = Form(...),
    character_image: Optional[UploadFile] = File(None)
):
    """
    Asynchronous Endpoint: Accepts form-data with optional character image file,
    starts video render job, and responds immediately.
    """
    if not video_prompt.strip():
        raise HTTPException(status_code=400, detail="Video prompt cannot be empty.")
    if not script_text.strip():
        raise HTTPException(status_code=400, detail="Script text cannot be empty.")

    job_id = f"job_{int(time.time())}"
    jobs[job_id] = {"status": "queued"}
    
    saved_image_path = None

    # Handle character image file upload if provided
    if character_image:
        temp_dir = "temp"
        os.makedirs(temp_dir, exist_ok=True)
        
        # Preserve original extension
        ext = os.path.splitext(character_image.filename)[1] or ".png"
        saved_image_path = os.path.join(temp_dir, f"upload_{job_id}{ext}")
        
        # Save uploaded file locally
        with open(saved_image_path, "wb") as buffer:
            shutil.copyfileobj(character_image.file, buffer)

    # Offload execution to FastAPI BackgroundTasks
    background_tasks.add_task(
        process_video_job, 
        job_id=job_id, 
        video_prompt=video_prompt, 
        script_text=script_text, 
        image_path=saved_image_path
    )
    
    return {
        "status": "started",
        "job_id": job_id,
        "message": "AI character video generation started in background. Check status at /api/status/{job_id}"
    }


@app.get("/api/status/{job_id}")
async def get_job_status(job_id: str):
    """
    Polling Endpoint: Check generation progress using job_id.
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job ID not found.")
    return jobs[job_id]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
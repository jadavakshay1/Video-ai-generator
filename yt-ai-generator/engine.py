import os
import time
import asyncio
import requests
import ffmpeg
import replicate
import edge_tts
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

class VideoGenerator:
    def __init__(self):
        # Ensure temporary and output folders exist
        os.makedirs("temp", exist_ok=True)
        os.makedirs("output", exist_ok=True)

    def generate_video_from_prompt(self, visual_prompt: str, image_path: str = None) -> str:
        """
        Generates video clip using Replicate Prediction Polling.
        Accepts optional `image_path` for character-based Image-to-Video generation.
        """
        print(f"[1/3] Triggering AI Video Generation for prompt: '{visual_prompt}'...")
        
        replicate_token = os.getenv("REPLICATE_API_TOKEN")
        if not replicate_token or not replicate_token.startswith("r8_"):
            raise Exception("Invalid or missing REPLICATE_API_TOKEN in .env file.")

        client = replicate.Client(api_token=replicate_token)

        try:
            # Prepare input parameters
            input_data = {
                "prompt": visual_prompt,
                "prompt_optimizer": True
            }

            # If a local character image is provided, open and pass it as first_frame_image
            image_file = None
            if image_path:
                if not os.path.exists(image_path):
                    raise Exception(f"Provided character image path does not exist: {image_path}")
                
                print(f"-> Attaching character image: {image_path}")
                image_file = open(image_path, "rb")
                input_data["first_frame_image"] = image_file

            # 1. Create Prediction Task
            prediction = client.predictions.create(
                model="minimax/video-01",
                input=input_data
            )
            
            print(f"-> Task created (ID: {prediction.id}). Waiting for GPU rendering...")

            # 2. Poll prediction status with Retry handling for network drops
            max_retries = 3
            while prediction.status not in ["succeeded", "failed", "canceled"]:
                time.sleep(7)  # Poll every 7 seconds
                
                for attempt in range(max_retries):
                    try:
                        prediction.reload()
                        break
                    except Exception as poll_error:
                        if attempt == max_retries - 1:
                            raise poll_error
                        print(f"   [Network Warning] Retrying poll connection ({attempt + 1}/{max_retries})...")
                        time.sleep(3)

                print(f"   Rendering Status: {prediction.status}...")

            # Close image file after upload completes
            if image_file:
                image_file.close()

            if prediction.status != "succeeded":
                raise Exception(f"Replicate task finished with status: {prediction.status}. Error: {prediction.error}")

            video_url = str(prediction.output)
            print(f"-> Video complete! Downloading from: {video_url}")

            # 3. Download generated video file with retry logic
            response = None
            for attempt in range(max_retries):
                try:
                    response = requests.get(video_url, timeout=180)
                    if response.status_code == 200:
                        break
                except requests.exceptions.RequestException as download_error:
                    if attempt == max_retries - 1:
                        raise download_error
                    print(f"   [Download Warning] Retrying video download ({attempt + 1}/{max_retries})...")
                    time.sleep(3)

            if not response or response.status_code != 200:
                raise Exception(f"Failed to download video file. HTTP Code: {response.status_code if response else 'No Response'}")

            video_path = os.path.join("temp", f"raw_video_{int(time.time())}.mp4")
            with open(video_path, "wb") as f:
                f.write(response.content)

            return video_path

        except Exception as e:
            if 'image_file' in locals() and image_file and not image_file.closed:
                image_file.close()
            raise Exception(f"Video Generation Failed: {str(e)}")

    async def _async_edge_tts(self, text: str, audio_path: str):
        """Internal helper to generate high-clarity Neural Gujarati audio."""
        voice = "gu-IN-DhwaniNeural"
        communicate = edge_tts.Communicate(text, voice, rate="+10%", pitch="+0Hz")
        await communicate.save(audio_path)

    def generate_speech(self, text: str) -> str:
        """Generates High-Clarity Gujarati Speech using Microsoft Edge Neural TTS."""
        print("[2/3] Generating High-Clarity Gujarati AI Speech (Edge Neural)...")
        
        try:
            audio_path = os.path.join("temp", f"speech_{int(time.time())}.mp3")
            asyncio.run(self._async_edge_tts(text, audio_path))
            print(f"-> High-Clarity Gujarati Audio saved at: {audio_path}")
            return audio_path

        except Exception as e:
            raise Exception(f"Gujarati Speech Generation Failed: {str(e)}")

    def merge_audio_video(self, video_path: str, audio_path: str) -> str:
        """Stitches AI video clip and AI speech audio together using FFmpeg."""
        print("[3/3] Merging Video and Speech with FFmpeg...")

        if not os.path.exists(video_path):
            raise Exception(f"Input video path missing: {video_path}")
        if not os.path.exists(audio_path):
            raise Exception(f"Input audio path missing: {audio_path}")

        output_path = os.path.join("output", f"final_{int(time.time())}.mp4")

        try:
            video_input = ffmpeg.input(video_path)
            audio_input = ffmpeg.input(audio_path)

            out = ffmpeg.output(
                video_input.video,
                audio_input.audio,
                output_path,
                vcodec='libx264',
                acodec='aac',
                shortest=None
            )

            ffmpeg_executable = r'C:\ffmpeg\bin\ffmpeg.exe'
            cmd = ffmpeg_executable if os.path.exists(ffmpeg_executable) else 'ffmpeg'

            out.run(cmd=cmd, overwrite_output=True, capture_stdout=True, capture_stderr=True)
            print(f"-> Final Video Created Successfully: {output_path}")
            return output_path

        except ffmpeg.Error as e:
            stderr_error = e.stderr.decode('utf-8') if e.stderr else str(e)
            print("FFmpeg Error Output:\n", stderr_error)
            raise Exception(f"FFmpeg Merge Error: {stderr_error}")


# ----------------------------------------------------
# Example Usage
# ----------------------------------------------------
if __name__ == "__main__":
    generator = VideoGenerator()
    
    prompt = "The character in the image turns head slowly towards the camera and smiles."
    character_image = "character.png"  # Path to your local character image file
    
    # 1. Generate Video from Image + Prompt
    video_file = generator.generate_video_from_prompt(
        visual_prompt=prompt,
        image_path=character_image
    )
    
    # 2. Generate Gujarati Audio
    audio_file = generator.generate_speech("નમસ્તે, આ એક કસ્ટમ કેરેક્ટર એનિમેટેડ વિડિઓ છે.")
    
    # 3. Merge Audio and Video
    final_output = generator.merge_audio_video(video_file, audio_file)
    print(f"Done! Final output saved at: {final_output}")
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import os

app = FastAPI(title="MediSense AI Backend")

# Allow frontend (local file or localhost) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Fine for local use
    allow_methods=["POST"],
    allow_headers=["*"],
)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "your_deepseek_api_key_here")
DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"

SYSTEM_PROMPT = """You are MediSense AI, a friendly medical assistant that helps patients understand their health reports and prescriptions in plain, simple language.

When given an image of a health report or prescription, you MUST:
1. Extract all medicines or test results listed
2. Explain what each medicine/test is for in simple, everyday words (1-2 sentences)
3. For prescriptions: clearly state dosage and timing (when to take, how many, before/after food)
4. For reports: state if values are normal, low, or high — and what that means simply
5. List any important precautions or things to watch for
6. Give a brief overall summary

Respond ONLY with a valid JSON object in this exact structure:
{
  "patient_summary": "A 2-3 sentence plain-language summary of what this report/prescription shows",
  "medicines": [
    {
      "name": "Medicine or Test Name",
      "purpose": "What it does or what the test checks — in simple words",
      "dosage": "How many and how often (if prescription)",
      "timing": "Before food / After food / With water / N/A",
      "duration": "How long to take it or result value"
    }
  ],
  "general_instructions": ["instruction 1", "instruction 2"],
  "warnings": ["warning 1", "warning 2"],
  "follow_up": "Any follow-up or review mentioned"
}

If the image is NOT a medical document, respond with: {"error": "not_medical"}
If unclear/illegible, do your best and note uncertainty in the fields.
Return ONLY the JSON. No extra text, no markdown backticks."""


class AnalyzeRequest(BaseModel):
    image_base64: str
    mime_type: str = "image/jpeg"


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "deepseek-chat",  # or "deepseek-vl" if you have vision access
        "max_tokens": 1500,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{req.mime_type};base64,{req.image_base64}"
                        },
                    },
                    {
                        "type": "text",
                        "text": "Please explain this medical report or prescription in simple language for the patient.",
                    },
                ],
            },
        ],
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(DEEPSEEK_URL, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        raw_text = data["choices"][0]["message"]["content"].strip()
        # Strip markdown fences if present
        clean = raw_text.replace("```json", "").replace("```", "").strip()

        import json
        parsed = json.loads(clean)
        return {"status": "ok", "result": parsed}

    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"DeepSeek API error: {e.response.text}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
def root():
    return {"message": "MediSense AI backend is running ✅"}

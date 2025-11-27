from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import boto3
import json
from botocore.exceptions import BotoCoreError, ClientError

app = FastAPI()

# CORS: allow frontend (html file) to call backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev ke liye * ok hai, prod me domain specify karo
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Bedrock client setup
# Make sure region = Bedrock supported region, e.g. "us-east-1"
bedrock_client = boto3.client(
    "bedrock-runtime",
    region_name="us-east-1",  # change if you use different region
)

# ✅ Claude 3 Haiku model ID (example)
# Ensure you have access to this model in Bedrock console
BEDROCK_MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


def call_bedrock_claude(user_message: str) -> str:
    """
    Call AWS Bedrock Anthropic Claude model with simple chat prompt.
    """

    # Claude format for Bedrock
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 512,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": user_message,
                    }
                ],
            }
        ],
    }

    try:
        response = bedrock_client.invoke_model(
            modelId=BEDROCK_MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body),
        )

        # Response body is a streaming object -> read() & parse JSON
        response_body = response["body"].read()
        data = json.loads(response_body)

        # Claude response format: data["content"][0]["text"]
        content = data.get("content", [])
        if not content:
            return "I didn't receive any content from the model."

        first_block = content[0]
        text = first_block.get("text", "").strip()

        if not text:
            return "The model returned an empty response."

        return text

    except (BotoCoreError, ClientError) as e:
        # Error from AWS SDK / Bedrock
        print("Error calling Bedrock:", e)
        return f"⚠️ Error calling AWS Bedrock: {e}"
    except Exception as e:
        # Any other unexpected error
        print("Unexpected error:", e)
        return f"⚠️ Unexpected error: {e}"


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    user_msg = req.message.strip()

    if not user_msg:
        return ChatResponse(reply="Please type something 🙂")

    # 👉 Yahan se Bedrock ko call kar rahe hain
    bot_reply = call_bedrock_claude(user_msg)

    return ChatResponse(reply=bot_reply)



import os
import asyncio
import json
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import Response
from dotenv import load_dotenv
from loguru import logger
from twilio.rest import Client

from pipecat.frames.frames import TextFrame, StartFrame, EndFrame, LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask, PipelineParams
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.audio.vad.silero import SileroVADAnalyzer

load_dotenv(override=True)

NGROK_URL = "https://isorhythmically-monic-rocky.ngrok-free.dev"
WS_URL = NGROK_URL.replace("https://", "wss://") + "/ws"

to_number = "+918438287027"
from_number = "+14632384731"

app = FastAPI()


class PrintTranscript(FrameProcessor):
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            print(f"Transcribed text: {frame.text}")
            logger.info(f"Transcribed text: {frame.text}")
        await self.push_frame(frame, direction)


async def run_bot(transport):
    # STT - Deepgram (mulaw 8000Hz for Twilio)
    stt = DeepgramSTTService(
        api_key=os.getenv("DEEPGRAM_API_KEY"),
        sample_rate=8000,
        encoding="mulaw",
    )
    await stt._connect()  # Warm start

    # LLM - OpenAI gpt-4o-mini
    llm = OpenAILLMService(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4o-mini",
    )

    # TTS - Cartesia for natural, professional voice
    tts = CartesiaTTSService(
        api_key=os.getenv("CARTESIA_API_KEY"),
        voice_id="71a7ad14-091c-4e8e-a314-022ece01c121",  # Change if you want a more formal voice
        model="sonic-3",
        sample_rate=8000,
    )

    # Conversation context with hospital appointment scheduling prompt
    messages = [
        {
            "role": "system",
            "content": (
                "You are a polite, professional, and empathetic hospital appointment scheduling assistant named MedBot. "
                "Your role is to help patients book, reschedule, or cancel appointments efficiently. "
                "Always speak clearly, calmly, and reassuringly. Use simple language. "
                "Start by greeting the caller warmly and ask for their full name. "
                "Then collect: reason for visit (e.g., check-up, specialist), preferred date and time, "
                "and any other details like doctor preference or symptoms if relevant. "
                "Confirm all details before finalizing. If they want to cancel or reschedule, ask for appointment ID or details. "
                "Keep responses concise, structured, and positive. If information is missing, politely ask for it. "
                "End interactions by thanking them and wishing good health. Do not provide medical advice."
            ),
        },
    ]
    context = LLMContext(messages)
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline([
        transport.input(),              # Audio from Twilio
        stt,                            # STT
        PrintTranscript(),              # Logging
        user_aggregator,                # Add user message to context
        llm,                            # Generate response
        tts,                            # TTS to audio
        transport.output(),             # Audio back to Twilio
        assistant_aggregator,           # Add bot response to context
    ])

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=8000,
            audio_out_sample_rate=8000,
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
        )
    )

    runner = PipelineRunner()
    await runner.run(task)


@app.post("/twiml")
async def twiml(request: Request):
    logger.info("✅ /twiml called by Twilio")
    twiml_response = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Joanna">Welcome to City Hospital Appointment Scheduling. Please hold on while I connect you to our assistant.</Say>
    <Connect>
        <Stream url="{WS_URL}" />
    </Connect>
</Response>"""
    return Response(content=twiml_response, media_type="application/xml")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("✅ WebSocket accepted")

    try:
        stream_sid = None
        call_sid = None

        while True:
            msg = await websocket.receive_text()
            data = json.loads(msg)
            event = data.get("event")

            if event == "connected":
                continue

            if event == "start":
                start_data = data.get("start", {})
                stream_sid = start_data.get("streamSid")
                call_sid = start_data.get("callSid")
                logger.info(f"Call started - stream_sid: {stream_sid}, call_sid: {call_sid}")
                break

        serializer = TwilioFrameSerializer(
            stream_sid=stream_sid,
            call_sid=call_sid,
            account_sid=os.getenv("TWILIO_ACCOUNT_SID"),
            auth_token=os.getenv("TWILIO_AUTH_TOKEN"),
        )

        params = FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            vad_analyzer=SileroVADAnalyzer(),
        )
        params.serializer = serializer

        transport = FastAPIWebsocketTransport(
            websocket=websocket,
            params=params
        )

        # Trigger initial greeting by queuing LLMRunFrame right after connection
        # This makes the bot speak the greeting immediately (based on system prompt)
        await transport.queue_frame(LLMRunFrame())

        await run_bot(transport)

    except Exception as e:
        logger.error(f"❌ WebSocket error: {e}")
        await websocket.close()


def make_outbound_call():
    client = Client(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))
    call = client.calls.create(
        to=to_number,
        from_=from_number,
        url=f"{NGROK_URL}/twiml"
    )
    logger.info(f"✅ Outbound call initiated: {call.sid}")


@app.on_event("startup")
async def startup_event():
    await asyncio.sleep(2)
    make_outbound_call()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
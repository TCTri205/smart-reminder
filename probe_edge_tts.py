# probe_edge_tts.py
import asyncio, edge_tts, os, sys, traceback

VOICE = "vi-VN-HoaiMyNeural"
TEXT  = "Xin chào, đây là thử nghiệm giọng nói tiếng Việt tự nhiên."
OUT   = "edge_probe.mp3"

async def main():
    try:
        tts = edge_tts.Communicate(TEXT, voice=VOICE)
        await tts.save(OUT)
        print("OK:", os.path.abspath(OUT), os.path.getsize(OUT), "bytes")
    except Exception as e:
        print("ERR:", type(e).__name__, str(e))
        traceback.print_exc()

asyncio.run(main())

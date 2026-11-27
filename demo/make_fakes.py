# Makes the fake half of the demo set.
# Needs the separate TTS environment: .venv-tts\Scripts\python demo/make_fakes.py
import asyncio
import glob
import os
import edge_tts
import torchaudio
from chatterbox.tts import ChatterboxTTS

TEXTS = [
    "The library opens at nine in the morning on weekdays. If you want a quiet seat near the window, it is better to arrive early, because by eleven most of the tables are taken by students preparing for their exams.",
    "Yesterday it rained for most of the afternoon, so we stayed inside and played cards. In the evening the clouds cleared and we walked down to the river to watch the sun go down behind the hills.",
    "To make a good cup of tea, boil fresh water and let it cool for a minute. Add the leaves, wait three or four minutes, and then pour it through a strainer. Some people like milk and sugar, others prefer it plain.",
    "The train was running about twenty minutes late, which gave me time to buy a newspaper and a sandwich. When it finally arrived, the carriage was nearly empty, so I found a seat and read for the rest of the journey.",
    "Our neighbour has started growing tomatoes and chillies on her balcony. She waters them every morning and says the plants grow faster when the pots get at least six hours of sunlight a day.",
    "Please remember to bring your notebook and a pen to the meeting on Thursday. We will go through the plan for next month and decide who will take care of each part of the work.",
    "The old bridge across the valley was built more than a hundred years ago. It is still used every day by farmers, school children and the occasional tourist who stops to take a photograph.",
    "When I was younger I spent every summer at my grandparents' house in the countryside. There was no television, so we read books, climbed trees and listened to the radio in the evenings.",
]
TTS = {
    "en-IN-NeerjaNeural": "Hi, it's me. I lost my phone and I'm calling from a friend's number. Can you send some money to this account? I'll explain everything when I get home.",
    "en-IN-PrabhatNeural": "Good morning, this is a reminder that your appointment is scheduled for tomorrow at half past ten. If you need to change the time, please call us back before five o'clock today.",
    "en-GB-RyanNeural": "The weather today will be mostly sunny with a light breeze from the west. Temperatures will reach around thirty-two degrees in the afternoon and drop to twenty-four at night.",
    "en-US-JennyNeural": "Thank you for calling customer support. All of our agents are busy right now. Please stay on the line and your call will be answered in the order it was received.",
}

os.makedirs("demo/fake", exist_ok=True)

# 1. clones of the 8 demo readers (Chatterbox, runs on the GPU)
model = ChatterboxTTS.from_pretrained(device="cuda")
for ref, text in zip(sorted(glob.glob("demo/ref/*.wav")), TEXTS):
    reader = os.path.basename(ref).replace("ref_", "").replace(".wav", "")
    wav = model.generate(text, audio_prompt_path=ref)
    torchaudio.save(f"demo/fake/clone_chatterbox_{reader}.wav", wav, model.sr)
    print("cloned", reader)

# 2. normal TTS voices (Microsoft Edge TTS, needs internet)
for voice, text in TTS.items():
    # edge_tts only has an async API, so it has to go through asyncio
    asyncio.run(edge_tts.Communicate(text, voice).save(f"demo/fake/tts_edge_{voice}.mp3"))
    print("tts", voice)

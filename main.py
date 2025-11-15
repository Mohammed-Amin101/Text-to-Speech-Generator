import torch
from TTS.api import TTS
import gradio as gr

device = "cuda" if torch.cuda.is_available() else "cpu"

def generate_audio(text="Hello sir i am your virtual assistant JARVIS. How can I help you today?"):
    tts=TTS(model_name='tts_models/en/ljspeech/fast_pitch').to(device)
    tts.tts_to_file(text=text, file_path="outputs/output.wav")
    return "outputs/output.wav"

print(generate_audio())

demo = gr.Interface(
    fn=generate_audio,
    inputs=[gr.Text(label="Enter Text"), ],
    outputs=[gr.Audio(label="Generated Audio"),],
)
demo.launch()
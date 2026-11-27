import glob
import gradio as gr
from model import load_models, predict

models = load_models()


def analyse(path):
    scores = predict(path, models)
    text = f"Whole clip:      {scores['full']:.0%} fake\n"
    text += f"Voiced parts:    {scores['voiced']:.0%} fake\n"
    text += f"Unvoiced parts:  {scores['unvoiced']:.0%} fake"
    result = {"AI-generated": scores["fused"], "Genuine": 1 - scores["fused"]}
    return result, text


examples = sorted(glob.glob("demo/real/*")) + sorted(glob.glob("demo/fake/*"))

app = gr.Interface(
    fn=analyse,
    inputs=gr.Audio(type="filepath", label="Voice recording"),
    outputs=[gr.Label(label="Result"), gr.Textbox(label="Scores")],
    examples=examples,
    cache_examples=False,
    title="AI Voice Clone Detector",
    flagging_mode="never",
)
app.launch()

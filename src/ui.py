import gradio as gr

try:
    from src.config import TOP_K
    from src.rag_service import answer_question
except ModuleNotFoundError:
    from config import TOP_K
    from rag_service import answer_question

DESCRIPTION = """
# My Revision LLM
Ask questions about your M.Sc. Computer Science notes and books.  
Answers cite sources like `[filename.pdf p. N]`.
"""


def ask_fn(query, k):
    if not query.strip():
        return "Please enter a question.", ""
    try:
        result = answer_question(query.strip(), top_k=int(k))
        answer = result["answer"]
        src_lines = [f"- {s['file']} p.{s['page']}: {s['snippet']}" for s in result["sources"]]
        return answer, "\n".join(src_lines)
    except Exception as exc:
        return f"Error: {exc}", ""


with gr.Blocks() as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        query = gr.Textbox(label="Your question", placeholder="e.g., Explain Dijkstra's algorithm")
    with gr.Row():
        k = gr.Slider(1, 10, value=TOP_K, step=1, label="Top-K passages")
    ask = gr.Button("Ask")
    answer = gr.Markdown(label="Answer")
    sources = gr.Textbox(label="Retrieved passages", lines=10)

    ask.click(fn=ask_fn, inputs=[query, k], outputs=[answer, sources])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

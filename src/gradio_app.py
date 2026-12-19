from meetingai.ui.app import create_app
if __name__=='__main__':
    try:
        import gradio as gr
    except ImportError:
        raise SystemExit('Gradio is optional and is not in requirements. Install a compatible release with:  pip install "gradio>=5,<6"  (Gradio 6 needs a newer huggingface-hub than the one pinned for Transformers 4.48.3).')
    from meetingai.ui.theme import CSS
    opts={'theme':gr.themes.Soft(primary_hue='cyan',neutral_hue='slate'),'css':CSS} if int(gr.__version__.split('.')[0])>=6 else {}
    create_app().queue().launch(server_name='127.0.0.1',share=False,**opts)

"""Local typed Decision endpoint; labels and partitions are not API inputs."""
from fastapi import HTTPException
from fastapi.responses import HTMLResponse

from minimol.decision_lora import InferenceRequest


def register_decision(app, model=None):
    @app.post('/v1/decision')
    def decide(body: InferenceRequest):
        if model is None:
            raise HTTPException(status_code=503, detail='decision adapter not loaded')
        try:
            return model.predict(body)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get('/decision', response_class=HTMLResponse)
    def demo():
        return '''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Minimol Decision</title>
<style>body{font:16px system-ui;max-width:900px;margin:40px auto;padding:16px}textarea{width:100%;height:330px}pre{white-space:pre-wrap}input{width:60%}</style>
<h1>Minimol Decision</h1><p>Передайте известные данные, вопрос и допустимые ответы. Исследовательский прототип; уверенность не гарантирует биологическую правильность.</p>
<textarea id="payload">{"state":{"measured_activity":0.8,"threshold":0.5},"questions":[{"question_id":"q1","kind":"boolean","question":"Is measured_activity strictly greater than threshold?","units":"synthetic activity units","schema_version":"minimol.decision.v1","options":[{"code":"A","value":true,"description":"yes"},{"code":"B","value":false,"description":"no"}]}]}</textarea>
<p><input id="token" type="password" placeholder="API token при необходимости"></p><button id="run">Оценить</button><pre id="result"></pre>
<script>document.getElementById('run').onclick=async()=>{const out=document.getElementById('result');try{const token=document.getElementById('token').value;const h={'Content-Type':'application/json'};if(token)h.Authorization='Bearer '+token;const r=await fetch('/v1/decision',{method:'POST',headers:h,body:JSON.stringify(JSON.parse(document.getElementById('payload').value))});out.textContent=JSON.stringify(await r.json(),null,2);}catch(e){out.textContent=String(e);}};</script></html>'''

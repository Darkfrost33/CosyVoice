# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import sys
import argparse
import logging
import tempfile
from typing import Optional
logging.getLogger('matplotlib').setLevel(logging.WARNING)
from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append('{}/../../..'.format(ROOT_DIR))
sys.path.append('{}/../../../third_party/Matcha-TTS'.format(ROOT_DIR))
from cosyvoice.cli.cosyvoice import AutoModel

app = FastAPI()
# set cross region allowance
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"])


def generate_data(model_output, cleanup_paths=None):
    try:
        for i in model_output:
            tts_audio = (i['tts_speech'].cpu().numpy() * (2 ** 15)).astype(np.int16).tobytes()
            yield tts_audio
    finally:
        for path in cleanup_paths or []:
            if os.path.exists(path):
                os.remove(path)


async def _save_upload_file(upload: UploadFile) -> str:
    suffix = os.path.splitext(upload.filename or '')[1] or '.wav'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(await upload.read())
        return f.name


def _validate_spk_id(zero_shot_spk_id: str):
    if zero_shot_spk_id not in cosyvoice.frontend.spk2info:
        raise HTTPException(status_code=404, detail=f'unknown zero_shot_spk_id: {zero_shot_spk_id}')


async def _resolve_prompt_wav(prompt_wav: Optional[UploadFile], zero_shot_spk_id: str) -> tuple[str, list]:
    if zero_shot_spk_id:
        _validate_spk_id(zero_shot_spk_id)
        return '', []
    if prompt_wav is None:
        raise HTTPException(status_code=400, detail='prompt_wav is required when zero_shot_spk_id is empty')
    prompt_wav_path = await _save_upload_file(prompt_wav)
    return prompt_wav_path, [prompt_wav_path]


@app.get("/list_spks")
@app.post("/list_spks")
async def list_spks():
    return {'spks': cosyvoice.list_available_spks()}


@app.post("/register_spk")
async def register_spk(
        zero_shot_spk_id: str = Form(),
        prompt_text: str = Form(),
        prompt_wav: UploadFile = File(),
        save: bool = Form(default=True)):
    if not zero_shot_spk_id:
        raise HTTPException(status_code=400, detail='zero_shot_spk_id must not be empty')
    prompt_wav_path = await _save_upload_file(prompt_wav)
    try:
        cosyvoice.add_zero_shot_spk(prompt_text, prompt_wav_path, zero_shot_spk_id)
        if save:
            cosyvoice.save_spkinfo()
        return {'ok': True, 'zero_shot_spk_id': zero_shot_spk_id, 'saved': save}
    finally:
        if os.path.exists(prompt_wav_path):
            os.remove(prompt_wav_path)


@app.post("/unregister_spk")
async def unregister_spk(zero_shot_spk_id: str = Form(), save: bool = Form(default=True)):
    _validate_spk_id(zero_shot_spk_id)
    del cosyvoice.frontend.spk2info[zero_shot_spk_id]
    if save:
        cosyvoice.save_spkinfo()
    return {'ok': True, 'zero_shot_spk_id': zero_shot_spk_id, 'saved': save}


@app.get("/inference_sft")
@app.post("/inference_sft")
async def inference_sft(tts_text: str = Form(), spk_id: str = Form()):
    model_output = cosyvoice.inference_sft(tts_text, spk_id)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_zero_shot")
@app.post("/inference_zero_shot")
async def inference_zero_shot(
        tts_text: str = Form(),
        prompt_text: str = Form(default=''),
        zero_shot_spk_id: str = Form(default=''),
        prompt_wav: Optional[UploadFile] = File(default=None)):
    if not zero_shot_spk_id and not prompt_text:
        raise HTTPException(status_code=400, detail='prompt_text is required when zero_shot_spk_id is empty')
    prompt_wav_path, cleanup_paths = await _resolve_prompt_wav(prompt_wav, zero_shot_spk_id)
    model_output = cosyvoice.inference_zero_shot(tts_text, prompt_text, prompt_wav_path, zero_shot_spk_id)
    return StreamingResponse(generate_data(model_output, cleanup_paths))


@app.get("/inference_cross_lingual")
@app.post("/inference_cross_lingual")
async def inference_cross_lingual(
        tts_text: str = Form(),
        zero_shot_spk_id: str = Form(default=''),
        prompt_wav: Optional[UploadFile] = File(default=None)):
    prompt_wav_path, cleanup_paths = await _resolve_prompt_wav(prompt_wav, zero_shot_spk_id)
    model_output = cosyvoice.inference_cross_lingual(tts_text, prompt_wav_path, zero_shot_spk_id)
    return StreamingResponse(generate_data(model_output, cleanup_paths))


@app.get("/inference_instruct")
@app.post("/inference_instruct")
async def inference_instruct(tts_text: str = Form(), spk_id: str = Form(), instruct_text: str = Form()):
    model_output = cosyvoice.inference_instruct(tts_text, spk_id, instruct_text)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_instruct2")
@app.post("/inference_instruct2")
async def inference_instruct2(
        tts_text: str = Form(),
        instruct_text: str = Form(),
        zero_shot_spk_id: str = Form(default=''),
        prompt_wav: Optional[UploadFile] = File(default=None)):
    prompt_wav_path, cleanup_paths = await _resolve_prompt_wav(prompt_wav, zero_shot_spk_id)
    model_output = cosyvoice.inference_instruct2(tts_text, instruct_text, prompt_wav_path, zero_shot_spk_id)
    return StreamingResponse(generate_data(model_output, cleanup_paths))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port',
                        type=int,
                        default=50000)
    parser.add_argument('--model_dir',
                        type=str,
                        default='iic/CosyVoice2-0.5B',
                        help='local path or modelscope repo id')
    args = parser.parse_args()
    cosyvoice = AutoModel(model_dir=args.model_dir)
    uvicorn.run(app, host="0.0.0.0", port=args.port)

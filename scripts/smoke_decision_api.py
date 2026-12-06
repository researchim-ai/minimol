#!/usr/bin/env python3
"""Check a real adapter through both SDK and local ASGI; never send evidence externally."""
import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from minimol.decision_lora import inference_request, load_records
from minimol.decision_runtime import DecisionModel
from minimol.serving.app import create_app


async def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True)
    p.add_argument('--data',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--calibration')
    p.add_argument('--device',default='cpu')
    args=p.parse_args()
    records=[r for r in load_records(args.data) if r.split=='development']
    first=records[0].group_id
    request=inference_request([r for r in records if r.group_id==first]).model_dump()
    model=DecisionModel.load(args.run,device=args.device,calibration=args.calibration)
    started=time.monotonic()
    direct=model.predict(request)
    elapsed=time.monotonic()-started
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(decision_model=model)),base_url='http://local') as client:
        response=await client.post('/v1/decision',json=request)
        assert response.status_code==200,response.text
        assert response.json()==direct
        assert (await client.get('/decision')).status_code==200
    Path(args.out).write_text(json.dumps({'sdk_api_parity':True,'model_version':model.model_version,
        'questions':len(request['questions']),'single_request_seconds':elapsed},indent=2)+'\n')


if __name__=='__main__':
    asyncio.run(main())

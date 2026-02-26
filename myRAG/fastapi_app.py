import asyncio
from http import client
import json
from  fastapi import FastAPI
from fastapi.responses import StreamingResponse
import uvicorn
app=FastAPI()
@app.get("/index")
async def show_index():
    return {"message":"这是首页！"}

@app.get("/hello/{name}")
async def say_hello(name:str):
    return {"message": f"hello, {name}!"}

@app.post("/login")
async def login(username:str,password:str):
    return {"message":f"登录成功，用户名：{username}，密码：{password}"}
@app.get("/api/stream")
async def stream_response():
    async def generate():
        for i in range(10):
            yield f"data: {json.dumps({'message': f'这是第{i}条消息'})}\n\n"
            await asyncio.sleep(1)
    return StreamingResponse(generate(), media_type="text/event-stream")
#流式输出回答
@app.get("/api/AI_streamline")
async def streamline_response(query:str):
    stream=client.chat.completions.create(
        model="gpt-3.5-turbo",
        stream=True,
        messages=[
            {"role":"user","content":query},
            {"role":"assistant","content":"这是AI的回答"}
        ]
    )
    async def generate():
        for chunk in stream:
            if chunk.choices[0].delta.get("content"):
                yield f"data: {json.dumps({'message': chunk.choices[0].delta.content})}"
            if chunk.choices[0].finish_reason:
                yield f"data: {json.dumps({'message': 'AI回答结束'})}"
                break
            # await asyncio.sleep(1)
    return StreamingResponse(generate(), media_type="text/event-stream")
if __name__=="__main__":
    uvicorn.run(app,host="0.0.0.0",port=8086)
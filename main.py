"""
企业微信客服 Agent 主入口
启动命令: uvicorn main:app --host 0.0.0.0 --port 8000
"""
import os
import asyncio
from contextlib import asynccontextmanager

from typing import Annotated

from fastapi import FastAPI, Request, Query, Response
from dotenv import load_dotenv

from wecom.crypto import WeComCrypto
from wecom.client import WeComClient
from rag.indexer import Indexer
from agent import Agent

load_dotenv()

# ---------- 初始化全局对象 ----------

crypto = WeComCrypto(
    token=os.environ["WECOM_TOKEN"],
    encoding_aes_key=os.environ["WECOM_ENCODING_AES_KEY"],
    corp_id=os.environ["WECOM_CORP_ID"],
)

wecom = WeComClient(
    corp_id=os.environ["WECOM_CORP_ID"],
    corp_secret=os.environ["WECOM_CORP_SECRET"],
)

AGENT_ID = int(os.environ["WECOM_AGENT_ID"])
KF_OPEN_KFID = os.environ.get("WECOM_KF_OPEN_KFID", "")

agent = Agent(db_dir=".chromadb")

# 客服消息游标，按 open_kfid 分别维护
_kf_cursors: dict = {}
_kf_lock = asyncio.Lock()
_background_tasks: set = set()  # 持有 task 引用，防止被 GC 提前回收
_processed_msg_ids: set = set()  # 已处理的 msgid，防止重复回复
_MAX_PROCESSED_IDS = 10000  # 防止无限增长


# ---------- 启动时索引文档 ----------

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[Startup] 开始索引本地文档...")
    indexer = Indexer(docs_dir="docs", db_dir=".chromadb")
    added, skipped = indexer.index_all()
    print(f"[Startup] 索引完成：新增 {added} 块，跳过 {skipped} 个未变化文件")
    yield


app = FastAPI(lifespan=lifespan)


# ---------- Webhook 路由 ----------

@app.get("/webhook")
async def verify(
    msg_signature: Annotated[str, Query()],
    timestamp: Annotated[str, Query()],
    nonce: Annotated[str, Query()],
    echostr: Annotated[str, Query()],
):
    """企业微信 URL 验证（配置回调 URL 时调用一次）"""
    plain = crypto.decrypt(echostr)
    return Response(content=plain, media_type="text/plain")


@app.post("/webhook")
async def receive_event(
    request: Request,
    msg_signature: Annotated[str, Query()],
    timestamp: Annotated[str, Query()],
    nonce: Annotated[str, Query()],
):
    """接收企业微信客服事件推送"""
    body = await request.body()
    xml_body = body.decode("utf-8")
    print(f"[Webhook] 收到 POST，body: {xml_body[:200]}")

    try:
        msg = crypto.parse_message(xml_body, msg_signature, timestamp, nonce)
        print(f"[Webhook] 解析成功: msg_type={msg.get('msg_type')}, event={msg.get('event')}")
    except ValueError as e:
        print(f"[Webhook] 签名验证失败: {e}")
        return Response(content="", status_code=200)

    msg_type = msg.get("msg_type")

    # 自建应用：用户发文本消息
    if msg_type == "text":
        from_user = msg.get("from_user", "")
        content = msg.get("content", "").strip()
        print(f"[Webhook] 内部应用消息 from={from_user}: {content}")
        if from_user and content:
            task = asyncio.create_task(_handle_app_msg(from_user, content))
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)

    # 微信客服：有新消息事件推送
    elif msg_type == "event" and msg.get("event") == "kf_msg_or_event":
        open_kfid = msg.get("open_kfid", "") or KF_OPEN_KFID
        print(f"[Webhook] 触发客服消息拉取 open_kfid={open_kfid}, 完整msg={msg}")
        if open_kfid:
            task = asyncio.create_task(_pull_and_reply(open_kfid))
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)
        else:
            print("[Webhook] 警告: open_kfid 为空，跳过拉取")

    return Response(content="", status_code=200)


async def _pull_and_reply(open_kfid: str):
    """拉取客服消息队列并逐条处理"""
    async with _kf_lock:
        try:
            cursor = _kf_cursors.get(open_kfid, "")
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None, wecom.sync_kf_msg, open_kfid, cursor
            )
            _kf_cursors[open_kfid] = result.get("next_cursor", cursor)

            for kf_msg in result.get("msg_list", []):
                _dispatch_kf_msg(kf_msg, open_kfid)

        except Exception as e:
            print(f"[KF] 拉取消息失败: {e}")


def _dispatch_kf_msg(kf_msg: dict, fallback_open_kfid: str) -> None:
    """过滤、去重后将一条客服消息投入后台处理任务"""
    if kf_msg.get("origin") != 3 or kf_msg.get("msgtype") != "text":
        return

    msgid = kf_msg.get("msgid", "")
    if msgid and msgid in _processed_msg_ids:
        print(f"[KF] 跳过重复消息 msgid={msgid}")
        return

    external_userid = kf_msg.get("external_userid", "")
    open_kfid = kf_msg.get("open_kfid", fallback_open_kfid)
    content = kf_msg.get("text", {}).get("content", "").strip()

    if not content or not external_userid:
        return

    if msgid:
        _processed_msg_ids.add(msgid)
        if len(_processed_msg_ids) > _MAX_PROCESSED_IDS:
            oldest = list(_processed_msg_ids)[:_MAX_PROCESSED_IDS // 2]
            _processed_msg_ids.difference_update(oldest)

    task = asyncio.create_task(_handle_and_reply(external_userid, open_kfid, content))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def _handle_app_msg(from_user: str, question: str):
    """自建应用：调用 Agent 生成答案并通过应用消息接口回复"""
    loop = asyncio.get_event_loop()
    try:
        answer = await loop.run_in_executor(None, agent.answer, question)
        await loop.run_in_executor(
            None, wecom.send_text, from_user, AGENT_ID, answer
        )
    except Exception as e:
        print(f"[Agent] 内部应用处理失败: {e}")
        try:
            await loop.run_in_executor(
                None, wecom.send_text, from_user, AGENT_ID,
                "抱歉，处理您的问题时出现了错误，请稍后重试。",
            )
        except Exception as send_err:
            print(f"[Agent] 兜底消息发送失败: {send_err}")


async def _handle_and_reply(external_userid: str, open_kfid: str, question: str):
    """后台任务：调用 Agent 生成答案并通过客服接口回复"""
    loop = asyncio.get_event_loop()
    try:
        answer = await loop.run_in_executor(None, agent.answer, question)
        await loop.run_in_executor(
            None, wecom.send_kf_text, external_userid, open_kfid, answer
        )
    except Exception as e:
        print(f"[Agent] 处理失败: {e}")
        try:
            await loop.run_in_executor(
                None, wecom.send_kf_text, external_userid, open_kfid,
                "抱歉，处理您的问题时出现了错误，请稍后重试。",
            )
        except Exception as send_err:
            print(f"[Agent] 兜底消息发送失败: {send_err}")

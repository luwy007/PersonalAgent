"""
企业微信消息发送客户端
使用 access_token 缓存，避免频繁获取（有效期 7200s）
"""
import time
import httpx
from typing import Optional

QYAPI = "https://qyapi.weixin.qq.com/cgi-bin"


class WeComClient:
    def __init__(self, corp_id: str, corp_secret: str):
        self.corp_id = corp_id
        self.corp_secret = corp_secret
        self._token: Optional[str] = None
        self._token_expires: float = 0

    # ---------- Access Token ----------

    def _get_access_token(self) -> str:
        if self._token and time.time() < self._token_expires - 60:
            return self._token

        resp = httpx.get(
            f"{QYAPI}/gettoken",
            params={"corpid": self.corp_id, "corpsecret": self.corp_secret},
            timeout=10,
        )
        data = resp.json()
        if data.get("errcode", 0) != 0:
            raise RuntimeError(f"获取 access_token 失败: {data}")

        self._token = data["access_token"]
        self._token_expires = time.time() + data["expires_in"]
        return self._token

    # ---------- 发消息 ----------

    def send_text(self, to_user: str, agent_id: int, content: str) -> dict:
        """向指定用户发送文本消息"""
        token = self._get_access_token()
        payload = {
            "touser": to_user,
            "msgtype": "text",
            "agentid": agent_id,
            "text": {"content": content},
            "safe": 0,
        }
        resp = httpx.post(
            f"{QYAPI}/message/send",
            params={"access_token": token},
            json=payload,
            timeout=10,
        )
        data = resp.json()
        if data.get("errcode", 0) != 0:
            raise RuntimeError(f"发送消息失败: {data}")
        return data

    # ---------- 微信客服消息 ----------

    def sync_kf_msg(self, open_kfid: str, cursor: str = "") -> dict:
        """拉取微信客服消息列表（每次事件通知后调用）"""
        token = self._get_access_token()
        payload = {
            "cursor": cursor,
            "open_kfid": open_kfid,
            "limit": 1000,
            "voice_format": 0,
        }
        resp = httpx.post(
            f"{QYAPI}/kf/sync_msg",
            params={"access_token": token},
            json=payload,
            timeout=10,
        )
        data = resp.json()
        if data.get("errcode", 0) != 0:
            raise RuntimeError(f"拉取客服消息失败: {data}")
        return data

    def send_kf_text(self, to_user: str, open_kfid: str, content: str) -> dict:
        """向微信客服用户发送文本消息"""
        token = self._get_access_token()
        payload = {
            "touser": to_user,
            "open_kfid": open_kfid,
            "msgtype": "text",
            "text": {"content": content},
        }
        resp = httpx.post(
            f"{QYAPI}/kf/send_msg",
            params={"access_token": token},
            json=payload,
            timeout=10,
        )
        data = resp.json()
        if data.get("errcode", 0) != 0:
            raise RuntimeError(f"发送客服消息失败: {data}")
        return data

    def send_markdown(self, to_user: str, agent_id: int, content: str) -> dict:
        """向指定用户发送 Markdown 消息（企微应用支持）"""
        token = self._get_access_token()
        payload = {
            "touser": to_user,
            "msgtype": "markdown",
            "agentid": agent_id,
            "markdown": {"content": content},
        }
        resp = httpx.post(
            f"{QYAPI}/message/send",
            params={"access_token": token},
            json=payload,
            timeout=10,
        )
        data = resp.json()
        if data.get("errcode", 0) != 0:
            raise RuntimeError(f"发送 Markdown 消息失败: {data}")
        return data

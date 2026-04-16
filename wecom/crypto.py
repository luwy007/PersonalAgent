"""
企业微信消息加解密
官方文档: https://developer.work.weixin.qq.com/document/path/90968
"""
import base64
import hashlib
import struct
import time
import os
import xml.etree.ElementTree as ET
from Crypto.Cipher import AES


class WeComCrypto:
    def __init__(self, token: str, encoding_aes_key: str, corp_id: str):
        self.token = token
        self.corp_id = corp_id
        # EncodingAESKey 补 "=" 后 base64 decode → 32 字节 AES key
        self.aes_key = base64.b64decode(encoding_aes_key + "=")
        self.iv = self.aes_key[:16]

    # ---------- 签名验证 ----------

    def verify_signature(self, msg_signature: str, timestamp: str, nonce: str, msg_encrypt: str) -> bool:
        """验证企业微信推送签名"""
        parts = sorted([self.token, timestamp, nonce, msg_encrypt])
        sign = hashlib.sha1("".join(parts).encode("utf-8")).hexdigest()
        return sign == msg_signature

    def gen_signature(self, timestamp: str, nonce: str, msg_encrypt: str) -> str:
        """生成回包签名（URL 验证时用）"""
        parts = sorted([self.token, timestamp, nonce, msg_encrypt])
        return hashlib.sha1("".join(parts).encode("utf-8")).hexdigest()

    # ---------- 解密 ----------

    def decrypt(self, msg_encrypt: str) -> str:
        """AES-CBC 解密，返回明文 XML 字符串"""
        cipher = AES.new(self.aes_key, AES.MODE_CBC, self.iv)
        plain = cipher.decrypt(base64.b64decode(msg_encrypt))

        # 去掉 PKCS7 padding
        pad_len = plain[-1]
        plain = plain[:-pad_len]

        # 结构: 16字节随机串 | 4字节消息长度(big-endian) | 消息内容 | CorpID
        content = plain[16:]
        msg_len = struct.unpack(">I", content[:4])[0]
        msg_content = content[4: 4 + msg_len]
        return msg_content.decode("utf-8")

    # ---------- 加密（回包加密模式时用） ----------

    def encrypt(self, plain_text: str) -> str:
        """AES-CBC 加密，返回 Base64 字符串"""
        random_str = os.urandom(16)
        text_bytes = plain_text.encode("utf-8")
        msg_len = struct.pack(">I", len(text_bytes))
        corp_id_bytes = self.corp_id.encode("utf-8")

        content = random_str + msg_len + text_bytes + corp_id_bytes

        # PKCS7 padding（块大小 32）
        block_size = 32
        pad_len = block_size - len(content) % block_size
        content += bytes([pad_len] * pad_len)

        cipher = AES.new(self.aes_key, AES.MODE_CBC, self.iv)
        return base64.b64encode(cipher.encrypt(content)).decode("utf-8")

    # ---------- 解析消息 XML ----------

    def parse_message(self, xml_body: str, msg_signature: str, timestamp: str, nonce: str) -> dict:
        """
        解析企业微信推送的 XML，返回消息字段字典。
        支持安全模式（Encrypt 字段）和明文模式。
        """
        root = ET.fromstring(xml_body)

        encrypt_node = root.find("Encrypt")
        if encrypt_node is not None and encrypt_node.text:
            msg_encrypt = encrypt_node.text
            if not self.verify_signature(msg_signature, timestamp, nonce, msg_encrypt):
                raise ValueError("消息签名验证失败")
            plain_xml = self.decrypt(msg_encrypt)
            root = ET.fromstring(plain_xml)

        def text(tag: str) -> str:
            node = root.find(tag)
            return node.text if node is not None and node.text else ""

        return {
            "to_user":     text("ToUserName"),
            "from_user":   text("FromUserName"),
            "msg_type":    text("MsgType"),
            "content":     text("Content"),
            "msg_id":      text("MsgId"),
            "agent_id":    text("AgentID"),
            "create_time": text("CreateTime"),
            "event":       text("Event"),      # 客服事件: kf_msg_or_event
            "token":       text("Token"),      # 客服事件携带的 token
            "open_kfid":   text("OpenKfId"),   # 客服账号 ID
        }

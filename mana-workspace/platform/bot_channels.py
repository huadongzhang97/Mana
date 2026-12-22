"""Outbound-only text bot transports for a paired private conversation."""
import hashlib
import json
import re
import time
from urllib.parse import urlencode

from pydantic import BaseModel, Field, SecretStr
from typing import Literal

from mana.agent.http_support import open_http, read_json


class ChannelConfig(BaseModel, extra="forbid"):
    name: str = Field(min_length=1, max_length=80)
    provider: Literal["telegram","feishu","lark"]
    recipient: str = Field(min_length=1, max_length=128)
    sender: str = Field("", max_length=128)
    app_id: str = Field("", max_length=128)
    secret: SecretStr
    tools: bool = False

    def checked(self):
        value = self.model_dump(exclude={"secret"})
        secret = self.secret.get_secret_value().strip()
        if not self.name.strip() or not secret or len(secret)>512:
            raise ValueError("Enter the channel name and bot credential.")
        if self.provider=="telegram":
            if not re.fullmatch(r"[1-9][0-9]{0,19}", self.recipient) or not re.fullmatch(r"[0-9]+:[\w-]{15,}",secret,re.ASCII):
                raise ValueError("Enter a Telegram bot token and a positive private chat ID.")
            value.update(sender=self.recipient,app_id="")
        elif not (re.fullmatch(r"oc_[A-Za-z0-9_-]+",self.recipient) and re.fullmatch(r"ou_[A-Za-z0-9_-]+",self.sender)
                  and re.fullmatch(r"cli_[A-Za-z0-9_-]+", self.app_id)):
            raise ValueError("Enter a chat ID (oc_), sender open ID (ou_) and app ID (cli_).")
        return value, secret


def request_json(url, data=None, bearer=None):
    headers={"Content-Type":"application/json"}
    if bearer:
        headers["Authorization"]="Bearer "+bearer
    with open_http(url, "POST" if data is not None else "GET",
                   json.dumps(data).encode() if data is not None else None,headers,timeout=12) as response:
        if not 200<=response.status<300:
            raise ValueError(f"Bot provider returned HTTP {response.status}.")
        return read_json(response, 4*1024*1024)


class BotAPI:
    def __init__(self):
        self.tokens = {}

    def lark(self, channel, secret):
        base = ("https://open.feishu.cn" if channel["provider"]=="feishu" else "https://open.larksuite.com")+"/open-apis"
        cached = self.tokens.get(channel["id"])
        if not cached or cached[0] <= time.monotonic():
            result = request_json(base+"/auth/v3/tenant_access_token/internal",{"app_id":channel["app_id"],"app_secret":secret})
            if result.get("code") or not result.get("tenant_access_token"):
                raise ValueError("Bot authentication failed.")
            cached=(time.monotonic()+max(1,min(int(result.get("expire",600)),7200)-60),result["tenant_access_token"])
            self.tokens[channel["id"]]=cached
        return base,cached[1]

    def poll(self, c, secret, cursor):
        events=[]
        if c["provider"]=="telegram":
            result=request_json(f"https://api.telegram.org/bot{secret}/getUpdates",{
                "offset":cursor.get("offset",0),"limit":50,"timeout":0,"allowed_updates":["message"]})
            if not result.get("ok"):
                raise ValueError("Telegram could not fetch updates.")
            for update in result["result"]:
                cursor={"offset":int(update["update_id"])+1}
                msg=update.get("message") or {}
                chat=msg.get("chat",{})
                author=msg.get("from",{})
                if (chat.get("type")=="private" and str(chat.get("id"))==c["recipient"]
                    and str(author.get("id"))==c["sender"] and not author.get("is_bot")
                    and msg.get("date",0)>=int(c["created"]) and msg.get("text")):
                    events.append((str(update["update_id"]),msg["text"]))
        else:
            base,bearer=self.lark(c,secret)
            start=cursor.get("start",int(c["created"]))
            end=cursor.get("end",int(time.time())-2)
            if end<=start:
                return [],cursor
            args=dict(container_id_type="chat",container_id=c["recipient"],start_time=start,end_time=end,
                      page_size=50,sort_type="ByCreateTimeAsc")
            if cursor.get("page"):
                args["page_token"]=cursor["page"]
            result=request_json(base+"/im/v1/messages?"+urlencode(args),bearer=bearer)
            if result.get("code")!=0:
                self.tokens.pop(c["id"],None)
                raise ValueError("Cannot read bot conversation (provider code %s)."%result.get("code"))
            data=result["data"]
            for message in data.get("items",[]):
                author=message.get("sender",{})
                if (message.get("chat_id")==c["recipient"] and message.get("msg_type")=="text"
                    and author.get("sender_type")=="user" and author.get("id")==c["sender"] and not message.get("deleted")):
                    body=json.loads(message["body"]["content"])
                    if body.get("text"):
                        events.append((message["message_id"],body["text"]))
            if data.get("has_more"):
                cursor={"start":start,"end":end,"page":data["page_token"]}
            else:
                cursor={"start":max(int(c["created"]),end-1)}
        return events,cursor

    def send(self, c, secret, text, key):
        if c["provider"]=="telegram":
            result=request_json(f"https://api.telegram.org/bot{secret}/sendMessage",{"chat_id":c["recipient"],"text":text})
            if not result.get("ok"):
                raise ValueError("Telegram rejected the message.")
        else:
            base,bearer=self.lark(c,secret)
            body=dict(receive_id=c["recipient"],msg_type="text",content=json.dumps({"text":text},ensure_ascii=False),
                      uuid=hashlib.sha256(key.encode()).hexdigest()[:40])
            result=request_json(base+"/im/v1/messages?receive_id_type=chat_id",body,bearer)
            if result.get("code")!=0:
                self.tokens.pop(c["id"],None)
                raise ValueError("Cannot send bot message (provider code %s)."%result.get("code"))


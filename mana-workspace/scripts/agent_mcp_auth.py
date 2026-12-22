"""Operator-only CLI login/status/logout for a configured remote MCP server."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mana.agent.extensions_config import extensions_config
from mana.agent.oauth import OAuthManager

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profile',required=True);p.add_argument('--server',required=True)
    p.add_argument('action',choices=('login','status','logout'));a=p.parse_args()
    path=Path(a.profile).resolve()
    config=extensions_config(json.loads(path.read_text(encoding='utf-8-sig')).get('extensions'),path.parent)
    manager=OAuthManager(config['mcp_servers'])
    try:
        if a.action=='status':print(json.dumps(manager.status(a.server)));return
        if a.action=='logout':print(json.dumps(manager.disconnect(a.server)));return
        result=manager.begin(a.server)
        print('Open in a browser on this computer:\n'+result['authorization_url'],flush=True)
        while True:
            status=manager.status(a.server)
            if not status['pending']:break
            time.sleep(.5)
        print(json.dumps(status))
        if status['error'] or not status['connected']:raise SystemExit(1)
    finally:manager.close()
if __name__=='__main__':main()
